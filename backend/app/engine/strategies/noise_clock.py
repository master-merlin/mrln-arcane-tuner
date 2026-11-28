"""A family's clock: which timestep gives which noise fraction, measured through its add_noise.

The opt-in noise samplers draw a noise fraction (0 clean, 1 pure noise); the family's forward
takes a timestep on its own clock (0-1000, reversed, 0-1 clean fraction, whole DDPM steps). The
map between the two is measured once per prepared latent shape with
``noise_bands.noise_fraction_of``, never written by hand, and refused when it does not hold:

- a clock that is not monotone in noise fraction;
- a continuous clock whose round trip misses: the timestep returned for a fraction must measure
  within ``ROUND_TRIP_TOLERANCE`` of it, checked at the 1024 midpoints of the measured grid;
- a discrete clock is never refused for its step gaps: it returns the whole step whose measured
  fraction is nearest.

Lookups run on the device of their input with autocast off; nothing reads a device value back.
"""
from __future__ import annotations

import torch

from app.engine.core.pipeline.noise_bands import check_monotone, family_label, measure_fractions

ROUND_TRIP_TOLERANCE = 1e-3
CONTINUOUS_GRID_POINTS = 1025


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear ``fp(x)`` over non-decreasing ``xp``, clamped to its ends."""
    n = xp.numel()
    right = torch.searchsorted(xp, x, right=True).clamp_(1, n - 1)
    x0, x1 = xp[right - 1], xp[right]
    f0, f1 = fp[right - 1], fp[right]
    span = x1 - x0
    w = torch.where(span > 0, (x - x0) / torch.where(span > 0, span, torch.ones_like(span)), torch.zeros_like(x))
    return f0 + w.clamp(0.0, 1.0) * (f1 - f0)


class NoiseClock:
    """The measured map between noise fractions and one family's timesteps for one latent shape."""

    def __init__(self, name: str, domain: tuple[float, float], timesteps: torch.Tensor,
                 fractions: torch.Tensor, discrete: bool) -> None:
        # Kept in order of rising fraction (``_by_fraction``) and of rising timestep (``_by_time``).
        self.name = name
        self.domain = domain
        self.discrete = discrete
        order = torch.argsort(fractions, stable=True)
        self._f_sorted = fractions[order]
        self._t_by_fraction = timesteps.to(torch.float64)[order]
        t_order = torch.argsort(timesteps.to(torch.float64), stable=True)
        self._t_sorted = timesteps.to(torch.float64)[t_order]
        self._f_by_time = fractions[t_order]
        self.fraction_range: tuple[float, float] = (float(self._f_sorted[0]), float(self._f_sorted[-1]))
        # Each step's rounding cell, in order of rising timestep: the fractions nearer it than any
        # other step, which ``timesteps_for`` on a discrete clock sends to it.
        f = self._f_sorted.to(torch.float64)
        mids = (f[1:] + f[:-1]) / 2
        position = torch.empty_like(order)
        position[order] = torch.arange(order.numel())
        by_time = position[t_order]
        self._cell_lo_by_time = torch.cat([f[:1], mids])[by_time]
        self._cell_hi_by_time = torch.cat([mids, f[-1:]])[by_time]
        self._on_device: dict[torch.device, tuple[torch.Tensor, ...]] = {}

    @classmethod
    def measure(cls, trainer, like: torch.Tensor | None,
                domain: tuple[float, float] | None = None) -> NoiseClock:
        """The clock over ``domain``: by default the family's ``noise_clock_domain``, else its
        ``validation_timestep_domain``."""
        name = family_label(trainer)
        if domain is None:
            domain = getattr(trainer, "noise_clock_domain", None) or getattr(trainer, "validation_timestep_domain", None)
        if domain is None:
            raise ValueError(f"the {name} family declares no clock domain, so a noise sampler cannot map to it")
        low, high = float(domain[0]), float(domain[1])
        discrete = bool(getattr(trainer, "discrete_timesteps", False))
        if discrete:
            grid = torch.arange(int(round(low)), int(round(high)) + 1, dtype=torch.long)
        else:
            grid = torch.linspace(low, high, CONTINUOUS_GRID_POINTS, dtype=torch.float32)
        fractions = measure_fractions(trainer, grid, like)
        check_monotone(fractions, f"the {name} clock over {(low, high)}")
        clock = cls(name, (low, high), grid, fractions, discrete)
        if not discrete:
            clock._check_round_trip(trainer, like)
        return clock

    def _check_round_trip(self, trainer, like: torch.Tensor | None) -> None:
        asked = (self._f_sorted[1:] + self._f_sorted[:-1]) / 2
        timesteps = self.timesteps_for(asked.to(torch.float32))
        reached = measure_fractions(trainer, timesteps, like)
        miss = (reached - asked.to(torch.float32).to(torch.float64)).abs()
        worst = int(torch.argmax(miss))
        if float(miss[worst]) > ROUND_TRIP_TOLERANCE:
            raise ValueError(
                f"the {self.name} clock misses its round trip: noise fraction {float(asked[worst]):.5f} maps to "
                f"timestep {float(timesteps[worst]):.5f}, which measures {float(reached[worst]):.5f} "
                f"(more than {ROUND_TRIP_TOLERANCE:.0e} off)"
            )

    def _tables(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        tables = self._on_device.get(device)
        if tables is None:
            tables = tuple(
                t.to(device)
                for t in (self._f_sorted, self._t_by_fraction, self._t_sorted, self._f_by_time,
                          self._cell_lo_by_time, self._cell_hi_by_time)
            )
            self._on_device[device] = tables
        return tables

    def timesteps_for(self, fractions: torch.Tensor) -> torch.Tensor:
        """The family timestep for each noise fraction: float32, or the nearest whole step (long)."""
        with torch.autocast(device_type=fractions.device.type, enabled=False):
            f_sorted, t_by_fraction = self._tables(fractions.device)[:2]
            x = fractions.to(torch.float64)
            if not self.discrete:
                return _interp(x, f_sorted, t_by_fraction).to(torch.float32)
            n = f_sorted.numel()
            right = torch.searchsorted(f_sorted, x).clamp_(0, n - 1)
            left = (right - 1).clamp_(min=0)
            nearer_left = (x - f_sorted[left]).abs() <= (f_sorted[right] - x).abs()
            index = torch.where(nearer_left, left, right)
            return t_by_fraction[index].round().to(torch.long)

    def fractions_of(self, timesteps: torch.Tensor) -> torch.Tensor:
        """The measured noise fraction (float32) of each of ``timesteps``."""
        with torch.autocast(device_type=timesteps.device.type, enabled=False):
            t_sorted, f_by_time = self._tables(timesteps.device)[2:4]
            return _interp(timesteps.to(torch.float64), t_sorted, f_by_time).to(torch.float32)

    def cells_of(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(lo, hi)``, float64: the rounding cell of each whole step of a discrete clock, the
        noise fractions ``timesteps_for`` sends to it. A step trains with the mass of a density
        over its whole cell, which can be uneven in width and hold a band edge."""
        if not self.discrete:
            raise ValueError(f"the {self.name} clock is continuous: its timesteps have no rounding cells")
        with torch.autocast(device_type=timesteps.device.type, enabled=False):
            t_sorted, _, cell_lo, cell_hi = self._tables(timesteps.device)[2:]
            index = torch.searchsorted(t_sorted, timesteps.to(torch.float64)).clamp_(0, t_sorted.numel() - 1)
            return cell_lo[index], cell_hi[index]
