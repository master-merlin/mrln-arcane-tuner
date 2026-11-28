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
        return _inverse_cdf(self, u, lo, hi)


class MixedDensity:
    """``(1 - w) * a + w * b`` for two densities of the same cells, built from their tables
    without a new CDF: what a sampler that mixes two fixed densities by progress draws from."""

    def __init__(self, a: NoiseDensity, b: NoiseDensity, w: float) -> None:
        if a.cells != b.cells:
            raise ValueError(f"a mixed density needs two densities of the same cells, not {a.cells} and {b.cells}")
        self._a, self._b, self._w = a, b, float(w)
        self._on_device: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def cells(self) -> int:
        return self._a.cells

    @property
    def cell_mass(self) -> torch.Tensor:
        return (1.0 - self._w) * self._a.cell_mass + self._w * self._b.cell_mass

    def _cdf_at(self, x: float) -> float:
        return (1.0 - self._w) * self._a._cdf_at(x) + self._w * self._b._cdf_at(x)

    def mass(self, lo: float, hi: float) -> float:
        return max((1.0 - self._w) * self._a.mass(lo, hi) + self._w * self._b.mass(lo, hi), 0.0)

    def _tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._on_device.get(device)
        if tables is None:
            (cdf_a, mass_a), (cdf_b, mass_b) = self._a._tables(device), self._b._tables(device)
            w = self._w
            tables = ((1.0 - w) * cdf_a + w * cdf_b, (1.0 - w) * mass_a + w * mass_b)
            self._on_device[device] = tables
        return tables

    def sample(
        self, u: torch.Tensor, lo: float = 0.0, hi: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _inverse_cdf(self, u, lo, hi)


def range_masses(density, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """``density``'s mass on each ``[lo, hi)`` (float64, on their device): :meth:`mass`, one
    range per element, read off the device tables."""
    with torch.autocast(device_type=lo.device.type, enabled=False):
        cdf, cell_mass = density._tables(lo.device)
        cells = density.cells

        def cdf_at(x: torch.Tensor) -> torch.Tensor:
            x = x.to(torch.float64).clamp(0.0, 1.0)
            k = (x * cells).floor().clamp_(max=cells - 1).long()
            return cdf[k] + (x * cells - k) * cell_mass[k]

        return (cdf_at(hi) - cdf_at(lo)).clamp_(min=0.0)


def _inverse_cdf(density, u: torch.Tensor, lo: float, hi: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fraction, density)`` for uniforms ``u`` drawn on ``[lo, hi)`` from ``density``'s tables."""
    range_mass = density.mass(lo, hi)
    if range_mass < MIN_RANGE_MASS:
        raise ValueError(f"the noise density has no mass in [{lo:g}, {hi:g}) (mass {range_mass:.3g})")
    f_lo = density._cdf_at(lo)
    cells = density.cells
    with torch.autocast(device_type=u.device.type, enabled=False):
        cdf, cell_mass = density._tables(u.device)
        target = f_lo + u.to(torch.float64) * range_mass
        # The first cell whose upper CDF edge lies above the target: a cell without mass is never chosen.
        k = torch.searchsorted(cdf[1:].contiguous(), target, right=True).clamp_(max=cells - 1)
        within = ((target - cdf[k]) / cell_mass[k].clamp(min=1e-300)).clamp_(0.0, 1.0)
        fractions = ((k.to(torch.float64) + within) / cells).clamp_(lo, hi)
        pdf = cell_mass[k] * cells / range_mass
        return fractions.to(torch.float32), pdf.to(torch.float32)
