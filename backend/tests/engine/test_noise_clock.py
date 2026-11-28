"""A family's clock measured once through its own add_noise, mapping noise fractions to timesteps."""
from __future__ import annotations

import math

import pytest
import torch

from app.engine.strategies.noise_clock import NoiseClock


class _Lerp:
    """A flow-match family: x = (1 - s) * latents + s * noise, s = fraction_of(t)."""

    family_name = "stub"
    validation_timestep_domain: tuple[float, float] | None = (0.0, 1000.0)
    noise_clock_domain: tuple[float, float] | None = None
    discrete_timesteps = False

    def fraction_of(self, t: torch.Tensor) -> torch.Tensor:
        return t.float() / 1000.0

    def add_noise(self, latents, noise, timesteps):
        s = self.fraction_of(timesteps).to(latents.dtype).reshape(-1, *([1] * (latents.dim() - 1)))
        return (1 - s) * latents + s * noise


class _Reversed(_Lerp):
    def fraction_of(self, t):
        return 1.0 - t.float() / 1000.0


class _CleanFraction(_Lerp):
    validation_timestep_domain = (0.0, 1.0)

    def fraction_of(self, t):
        return 1.0 - t.float()


def _ddpm_alphas() -> torch.Tensor:
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    return torch.cumprod(1.0 - betas, dim=0)


class _Ddpm:
    family_name = "ddpm"
    validation_timestep_domain = (0.0, 999.0)
    noise_clock_domain = None
    discrete_timesteps = True

    def __init__(self):
        self.alphas = _ddpm_alphas()

    def add_noise(self, latents, noise, timesteps):
        assert timesteps.dtype == torch.long
        a = self.alphas[timesteps].to(latents.dtype).reshape(-1, *([1] * (latents.dim() - 1)))
        return a.sqrt() * latents + (1 - a).sqrt() * noise


def test_a_0_1000_clock_maps_half_to_500():
    clock = NoiseClock.measure(_Lerp(), None)
    assert clock.fraction_range == pytest.approx((0.0, 1.0))
    t = clock.timesteps_for(torch.tensor([0.5, 0.25]))
    assert t.dtype == torch.float32
    assert t.tolist() == pytest.approx([500.0, 250.0], abs=1e-2)
    assert clock.fractions_of(torch.tensor([500.0])).tolist() == pytest.approx([0.5], abs=1e-5)


def test_a_reversed_clock_maps_a_quarter_to_750():
    clock = NoiseClock.measure(_Reversed(), None)
    assert clock.timesteps_for(torch.tensor([0.25])).tolist() == pytest.approx([750.0], abs=1e-2)


def test_a_clean_fraction_0_1_clock_maps_a_quarter_to_0_75_never_750():
    clock = NoiseClock.measure(_CleanFraction(), None)
    t = clock.timesteps_for(torch.tensor([0.25]))
    assert t.tolist() == pytest.approx([0.75], abs=1e-4)
    assert float(t.max()) <= 1.0


def test_a_discrete_clock_returns_the_nearest_whole_long_step():
    clock = NoiseClock.measure(_Ddpm(), None)
    lo, hi = clock.fraction_range
    assert lo == pytest.approx(0.02915, abs=1e-4)
    assert hi == pytest.approx(0.998, abs=1e-3)
    t = clock.timesteps_for(torch.tensor([0.035, 0.036, 0.5]))
    assert t.dtype == torch.long
    assert t[:2].tolist() == [0, 1]
    alphas = _ddpm_alphas()
    assert math.sqrt(1 - alphas[int(t[2])]) == pytest.approx(0.5, abs=0.002)


def test_a_discrete_clock_is_not_refused_for_its_step_gaps():
    # The first gap, 0.02915 to 0.04128, is wider than any continuous tolerance.
    clock = NoiseClock.measure(_Ddpm(), None)
    assert clock.discrete


class _Wavy(_Lerp):
    """Exact on every grid point, 0.01 off between them."""

    validation_timestep_domain = (0.0, 1.0)

    def fraction_of(self, t):
        t = t.double()
        return (t + 0.01 * torch.sin(math.pi * 1024 * t).abs()).clamp(max=1.0).float()


def test_a_continuous_clock_off_by_more_than_1e_3_is_refused():
    with pytest.raises(ValueError, match="1e-03|0.001"):
        NoiseClock.measure(_Wavy(), None)


class _Folded(_Lerp):
    def fraction_of(self, t):
        x = t.float() / 1000.0
        return torch.where(x < 0.5, x, 1.0 - x) * 2


def test_a_clock_that_is_not_monotone_is_refused_naming_it():
    with pytest.raises(ValueError, match="stub.*not monotone"):
        NoiseClock.measure(_Folded(), None)


def test_a_family_without_a_domain_is_refused():
    family = _Lerp()
    family.validation_timestep_domain = None
    with pytest.raises(ValueError, match="declares no clock domain"):
        NoiseClock.measure(family, None)


def test_the_noise_clock_domain_wins_over_the_validation_domain():
    family = _Lerp()
    family.validation_timestep_domain = None
    family.noise_clock_domain = (0.0, 1000.0)
    clock = NoiseClock.measure(family, None)
    assert clock.timesteps_for(torch.tensor([0.5])).tolist() == pytest.approx([500.0], abs=1e-2)


class _PinsFirstFrame(_Lerp):
    def add_noise(self, latents, noise, timesteps):
        out = super().add_noise(latents, noise, timesteps)
        out[:, :, 0] = latents[:, :, 0]
        return out


def test_a_frame_pinned_to_clean_does_not_move_the_clock():
    like = torch.zeros(2, 4, 3, 2, 2)
    clock = NoiseClock.measure(_PinsFirstFrame(), like)
    assert clock.fraction_range == pytest.approx((0.0, 1.0))
    assert clock.timesteps_for(torch.tensor([0.5])).tolist() == pytest.approx([500.0], abs=1e-2)


def test_the_clock_is_measured_in_float32_under_autocast():
    like = torch.zeros(1, 4, 8, 8, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        clock = NoiseClock.measure(_Lerp(), like)
        t = clock.timesteps_for(torch.tensor([0.123456]))
    assert t.dtype == torch.float32
    # bf16 would round a fraction near 0.12 to a multiple of 2**-10: the round trip would miss.
    assert t.tolist() == pytest.approx([123.456], abs=1e-2)
