"""The piecewise-constant noise density the opt-in samplers draw a noise fraction from."""
from __future__ import annotations

import pytest
import torch

from app.engine.strategies.noise_density import NoiseDensity


def _density() -> NoiseDensity:
    return NoiseDensity(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64))


def test_draws_match_the_cell_masses():
    gen = torch.Generator().manual_seed(0)
    u = torch.rand(200_000, generator=gen)
    fractions, _ = _density().sample(u)
    cells = torch.clamp((fractions * 4).long(), max=3)
    shares = torch.bincount(cells, minlength=4).double() / fractions.numel()
    for share, expected in zip(shares.tolist(), [0.1, 0.2, 0.3, 0.4]):
        assert abs(share - expected) < 0.005


def test_a_draw_in_a_range_stays_in_it_and_its_density_integrates_to_one():
    density = _density()
    assert density.mass(0.3, 0.9) == pytest.approx(0.16 + 0.30 + 0.24)
    gen = torch.Generator().manual_seed(1)
    u = torch.rand(50_000, generator=gen)
    fractions, pdf = density.sample(u, 0.3, 0.9)
    assert float(fractions.min()) >= 0.3
    assert float(fractions.max()) < 0.9
    in_cell_3 = fractions >= 0.75
    in_cell_1 = (fractions >= 0.3) & (fractions < 0.5)
    assert torch.allclose(pdf[in_cell_3], torch.tensor(1.6 / 0.70), atol=1e-5)
    assert torch.allclose(pdf[in_cell_1], torch.tensor(0.8 / 0.70), atol=1e-5)
    # The pdf times the range's width, averaged under the pdf's own draw, is the share of each cell.
    mean_inverse = (1.0 / pdf.double()).mean().item()
    assert mean_inverse == pytest.approx(0.6, abs=0.01)


def test_a_range_without_mass_is_refused():
    density = NoiseDensity(torch.tensor([0.5, 0.0, 0.0, 0.5], dtype=torch.float64))
    with pytest.raises(ValueError, match="no mass"):
        density.sample(torch.rand(4), 0.3, 0.7)
    fractions, _ = density.sample(torch.rand(1000, generator=torch.Generator().manual_seed(2)))
    assert not ((fractions >= 0.25) & (fractions < 0.75)).any()


def test_sampling_under_autocast_is_float32_from_a_float64_cdf():
    density = NoiseDensity(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32))
    assert density.cell_mass.dtype == torch.float64
    u = torch.rand(64, generator=torch.Generator().manual_seed(3))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        fractions, pdf = density.sample(u)
    assert fractions.dtype == torch.float32
    assert pdf.dtype == torch.float32
    plain, _ = density.sample(u)
    assert torch.equal(fractions, plain)
