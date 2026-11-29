"""Training loss, item counts and seconds per noise band and bucket, summed on the device.

Each micro-batch's items are binned by their noise fraction, measured through the family's own
``add_noise`` (:func:`noise_bands.noise_fraction_of`), on the validation band grid
(:func:`noise_bands.band_index`). ``observe`` reads nothing from the device: it only adds to one
float64 tensor. ``flush`` and ``snapshot`` are the only reads.
"""
from __future__ import annotations

from typing import Any

import torch

from app.engine.core.pipeline.noise_bands import band_index, noise_fraction_of

OTHER = "other"
MSE = "mse"
STEP_LOSS = "step_loss"
MIXED = "mixed"


def _bucket_key(bucket) -> str:
    return "x".join(str(int(v)) for v in bucket)


class BandObserver:
    """Sums per bucket and band of item count, training loss and seconds, between two flushes."""

    def __init__(self, family, band_count: int, device: torch.device, max_buckets: int = 64):
        self.family = family
        self.band_count = int(band_count)
        self.device = torch.device(device)
        self.max_buckets = int(max_buckets)
        self._sums = torch.zeros(self.max_buckets + 1, self.band_count, 3, dtype=torch.float64, device=self.device)
        self._outside = torch.zeros((), dtype=torch.float64, device=self.device)
        self._outside_known = 0
        self._rows: dict[str, int] = {}
        self._kinds: set[str] = set()

    # ── Summing ──

    @staticmethod
    def bucket_of(batch_items) -> tuple[int, int, int]:
        """A micro-batch's bucket: its first item's target width, height and frame count."""
        first = batch_items[0] if batch_items else {}
        return (int(first.get("target_w") or 0), int(first.get("target_h") or 0),
                int(first.get("target_frames", 1) or 1))

    @property
    def _named_rows(self) -> int:
        return len(self._rows) - (OTHER in self._rows)

    def _row(self, bucket) -> int:
        key = _bucket_key(bucket)
        row = self._rows.get(key)
        if row is None:
            row = self._named_rows
            if row < self.max_buckets:
                self._rows[key] = row
            else:
                row = self.max_buckets
                self._rows.setdefault(OTHER, row)
        return row

    def _item_loss(self, pred, target, step_loss: torch.Tensor, items: int, loss_scale: int) -> torch.Tensor:
        if (
            isinstance(pred, torch.Tensor)
            and isinstance(target, torch.Tensor)
            and pred.shape == target.shape
            and pred.dim() >= 1
            and pred.shape[0] == items
        ):
            self._kinds.add(MSE)
            diff = pred.detach().float() - target.detach().float()
            diff.square_()
            return diff.reshape(items, -1).mean(dim=1).to(self.device, torch.float64)
        self._kinds.add(STEP_LOSS)
        return (step_loss.detach() * loss_scale).to(self.device, torch.float64).reshape(()).expand(items)

    @torch.no_grad()
    def observe(
        self,
        timesteps: torch.Tensor,
        like: torch.Tensor,
        pred: torch.Tensor | None,
        target: torch.Tensor | None,
        step_loss: torch.Tensor,
        bucket: tuple[int, ...],
        seconds: float,
        loss_scale: int = 1,
    ) -> None:
        """Adds one micro-batch: ``like.shape[0]`` items, each in the band of its noise fraction.

        ``step_loss * loss_scale`` stands in for each item's loss when ``pred`` and ``target`` give
        none per item (a step loss divided by the accumulation, scaled back)."""
        items = int(like.shape[0])
        values = timesteps.numel()
        if items < 1:
            return
        if values == 0 or values % items:
            self._outside_known += items
            return
        # Measured as validation measures (measure_fractions): float32 with autocast off, so a
        # fraction just under a band edge is not rounded onto it by the latents' own dtype. On the
        # device: no read.
        reference = like[:1].detach().float()
        with torch.autocast(device_type=reference.device.type, enabled=False):
            fractions = noise_fraction_of(self.family, timesteps.detach(), reference).to(self.device)
        fractions = fractions.reshape(items, -1).amax(dim=1).double()
        valid = (fractions >= 0) & (fractions <= 1)  # NaN is neither
        index = band_index(torch.where(valid, fractions, 0.0), self.band_count)
        loss = self._item_loss(pred, target, step_loss, items, loss_scale)
        counted = valid.double()
        added = torch.stack([counted, torch.where(valid, loss, 0.0), counted * (float(seconds) / items)], dim=1)
        self._sums[self._row(bucket)].index_add_(0, index, added)
        self._outside.add_((~valid).sum())

    # ── Reading ──

    def _loss_kind(self) -> str:
        if len(self._kinds) > 1:
            return MIXED
        return next(iter(self._kinds), MSE)

    def _read(self) -> dict[str, Any]:
        sums = self._sums.cpu().tolist()
        outside = int(self._outside.cpu().tolist()) + self._outside_known
        buckets = {}
        for key, row in self._rows.items():
            bands = sums[row]
            buckets[key] = {
                "count": [int(band[0]) for band in bands],
                "loss_sum": [band[1] for band in bands],
                "seconds": [band[2] for band in bands],
            }
        return {"bands": self.band_count, "buckets": buckets, "outside": outside, "loss_kind": self._loss_kind()}

    def flush(self) -> dict[str, Any]:
        """The sums since the last flush; then every sum is zero again."""
        out = self._read()
        self._sums.zero_()
        self._outside.zero_()
        self._outside_known = 0
        self._rows = {}
        self._kinds = set()
        return out

    def snapshot(self) -> dict[str, Any]:
        """The unflushed sums, JSON-safe and exact, for :meth:`restore`."""
        return {**self._read(), "kinds": sorted(self._kinds)}

    def restore(self, saved: dict[str, Any]) -> None:
        """Replaces the open sums with a :meth:`snapshot`'s."""
        if int(saved["bands"]) != self.band_count:
            raise ValueError(f"the saved sums have {saved['bands']} bands, this observer {self.band_count}")
        self.flush()
        for key, row in saved["buckets"].items():
            index = self.max_buckets if key == OTHER else self._named_rows
            if key != OTHER and index >= self.max_buckets:
                raise ValueError(f"the saved sums have more than {self.max_buckets} buckets")
            self._rows[key] = index
            columns = [row["count"], row["loss_sum"], row["seconds"]]
            self._sums[index] = torch.tensor(columns, dtype=torch.float64, device=self.device).T
        self._outside_known = int(saved["outside"])
        self._kinds = set(saved.get("kinds", []))
