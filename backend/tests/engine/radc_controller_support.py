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
