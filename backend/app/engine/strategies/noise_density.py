"""A piecewise-constant density over the noise fraction ``[0, 1]`` (0 clean, 1 pure noise).

K equal cells, each with its mass. A draw is the inverse CDF of a uniform, interpolated inside its
cell, so a draw restricted to any ``[lo, hi)`` is exact and its recorded density is the pdf
conditioned on that range. The masses and the CDF are float64; draws come back float32, with
autocast off. ``mass`` reads a CPU copy taken at construction, so it never syncs a device.
"""
from __future__ import annotations

import math

import torch

# A range whose mass is below this is refused: a draw there would carry a huge or undefined weight.
MIN_RANGE_MASS = 1e-6


class NoiseDensity:
    def __init__(self, cell_mass: torch.Tensor) -> None:
        # Checked on a Python list: a sampler builds densities while it draws, where no tensor may
        # be read on the host as a truth value.
        values = cell_mass.detach().to(device="cpu", dtype=torch.float64).flatten().tolist()
        if not values:
            raise ValueError("a noise density needs at least one cell")
        if not all(math.isfinite(v) and v >= 0.0 for v in values):
            raise ValueError("a noise density's cell masses must be finite and non-negative")
        total = math.fsum(values)
        if total <= 0.0:
            raise ValueError("a noise density needs some mass")
        self._mass = [v / total for v in values]
        self.cell_mass = torch.tensor(self._mass, dtype=torch.float64)
        self._cdf = [0.0]
        for value in self._mass:
            self._cdf.append(self._cdf[-1] + value)
        self._cdf[-1] = 1.0
        self._on_device: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def cells(self) -> int:
        return len(self._mass)

    def _cdf_at(self, x: float) -> float:
        x = min(max(x, 0.0), 1.0)
        k = min(int(math.floor(x * self.cells)), self.cells - 1)
        share = x * self.cells - k
        return self._cdf[k] + share * self._mass[k]

    def mass(self, lo: float, hi: float) -> float:
        """The mass on ``[lo, hi)``; a cell partly inside counts by its share."""
        if hi <= lo:
            return 0.0
        return max(self._cdf_at(hi) - self._cdf_at(lo), 0.0)

    def _tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._on_device.get(device)
        if tables is None:
            tables = (
                torch.tensor(self._cdf, dtype=torch.float64, device=device),
                self.cell_mass.to(device),
            )
            self._on_device[device] = tables
        return tables

    def sample(
        self, u: torch.Tensor, lo: float = 0.0, hi: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map uniforms ``u`` in ``[0, 1)`` to ``(fraction, density)`` drawn on ``[lo, hi)``."""
        range_mass = self.mass(lo, hi)
        if range_mass < MIN_RANGE_MASS:
            raise ValueError(f"the noise density has no mass in [{lo:g}, {hi:g}) (mass {range_mass:.3g})")
        f_lo = self._cdf_at(lo)
        with torch.autocast(device_type=u.device.type, enabled=False):
            cdf, cell_mass = self._tables(u.device)
            target = f_lo + u.to(torch.float64) * range_mass
            # The first cell whose upper CDF edge lies above the target: a cell without mass is never chosen.
            k = torch.searchsorted(cdf[1:], target, right=True).clamp_(max=self.cells - 1)
            within = ((target - cdf[k]) / cell_mass[k].clamp(min=1e-300)).clamp_(0.0, 1.0)
            fractions = ((k.to(torch.float64) + within) / self.cells).clamp_(lo, hi)
            density = cell_mass[k] * self.cells / range_mass
            return fractions.to(torch.float32), density.to(torch.float32)
