"""Test helpers for the RADC controller: a band policy of the shared contract, a family on a
linear clock, and a counter of device-to-host reads."""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StubBandPolicy:
    """The band policy contract: one probability per band of the validation grid, clean to noisy."""

    version: int
    probabilities: tuple[float, ...]

    def validate(self, band_count: int, floor: float) -> None:
        values = tuple(self.probabilities)
        if len(values) != band_count:
            raise ValueError(f"{len(values)} probabilities for {band_count} bands")
        if not all(math.isfinite(p) for p in values):
            raise ValueError("a probability is not finite")
        if any(p < floor for p in values):
            raise ValueError(f"a probability is below the floor {floor}")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(f"the probabilities sum to {sum(values)}")

    def to_dict(self) -> dict:
        return {"version": self.version, "probabilities": list(self.probabilities)}

    @classmethod
    def from_dict(cls, saved: dict) -> "StubBandPolicy":
        return cls(int(saved["version"]), tuple(float(p) for p in saved["probabilities"]))


class LinearFamily:
    """A family whose noise fraction is ``t / scale``, or ``1 - t / scale`` on a reversed clock."""

    def __init__(self, scale: float, reversed: bool = False):
        self.scale = float(scale)
        self.reversed = reversed
        self.validation_timestep_domain = (0.0, self.scale)

    def add_noise(self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        share = timesteps.to(latents.dtype) / self.scale
        if self.reversed:
            share = 1.0 - share
        share = share.reshape(-1, *([1] * (latents.dim() - 1)))
        return (1.0 - share) * latents + share * noise

    def timestep_of(self, fraction: float) -> float:
        """The timestep of a noise fraction on this clock."""
        return self.scale * ((1.0 - fraction) if self.reversed else fraction)


def flush_of(means, counts=None, kind="mse", seconds=0.25, bucket="512x512x1") -> dict:
    """An observer flush whose band ``b`` has ``counts[b]`` items of mean training loss ``means[b]``."""
    counts = list(counts) if counts is not None else [10] * len(means)
    return {
        "bands": len(means), "outside": 0, "loss_kind": kind,
        "buckets": {bucket: {"count": counts, "loss_sum": [m * c for m, c in zip(means, counts)],
                             "seconds": [seconds] * len(means)}},
    }


def stream(loss, count=60, images=6, draws=2, bands=8, every=100, skip=(), flush=None, keys=None):
    """``(record, flush)`` for each pass ``n`` in ``range(count)`` not in ``skip``, at step ``n * every``.

    ``loss(n, image, draw, band)`` gives each held-out loss (None for a non-finite one);
    ``flush(n)`` the training sums handed over with pass ``n`` (default: a flat training loss);
    ``keys(n)`` the image keys of pass ``n`` (default: the same keys every pass).
    """
    centres = [(b + 0.5) / bands for b in range(bands)]
    out = []
    for n in range(count):
        if n in skip:
            continue
        names = keys(n) if keys is not None else [f"img{i}" for i in range(images)]
        record = {
            "step": n * every, "band_centres": list(centres), "image_keys": list(names), "noise_draws": draws,
            "seconds": 1.0 + 0.01 * n,
            "image_band_loss": [[[loss(n, i, d, b) for b in range(bands)] for d in range(draws)]
                                for i in range(images)],
        }
        out.append((record, flush(n) if flush is not None else flush_of([1.0] * bands)))
    return out


_READS = ("item", "cpu", "tolist", "numpy", "__float__", "__int__", "__bool__")


class _Reads:
    count = 0


@contextmanager
def count_host_reads():
    """Counts every call of a ``Tensor`` method that reads a value from the device to the host."""
    reads = _Reads()
    saved = {name: torch.Tensor.__dict__.get(name) for name in _READS}

    def counting(name):
        real = getattr(torch.Tensor, name)

        def wrapper(self, *args, **kwargs):
            reads.count += 1
            return real(self, *args, **kwargs)

        return wrapper

    wrappers = {name: counting(name) for name in _READS}
    for name, wrapper in wrappers.items():
        setattr(torch.Tensor, name, wrapper)
    try:
        yield reads
    finally:
        for name, original in saved.items():
            if original is None:
                delattr(torch.Tensor, name)
            else:
                setattr(torch.Tensor, name, original)
