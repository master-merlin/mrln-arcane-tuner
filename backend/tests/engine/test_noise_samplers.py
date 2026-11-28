"""The opt-in noise samplers: two-phase curriculum and band table, their weights and their state."""
from __future__ import annotations

import pytest
import torch

from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.noise_samplers import (
    BandTableSampler,
    NoiseRange,
    TwoPhaseSampler,
    make_noise_sampler,
)
from app.engine.strategies.timestep_keys import NOISE_SAMPLER_SCHEMA_DEFAULTS

CPU = torch.device("cpu")
SKEWED = [0.02] * 7 + [0.86]


def _config(**overrides) -> dict:
    return {**NOISE_SAMPLER_SCHEMA_DEFAULTS, **overrides}


def _two_phase(**overrides) -> TwoPhaseSampler:
    sampler = make_noise_sampler(_config(noise_sampler="two_phase", **overrides), band_count=8, seed=0)
    assert isinstance(sampler, TwoPhaseSampler)
    return sampler


def _band(table=None, objective="fixed_target", seed=0, **overrides) -> BandTableSampler:
    sampler = make_noise_sampler(
        _config(noise_sampler="band_table", band_table=table, band_table_objective=objective, **overrides),
        band_count=8, seed=seed,
    )
    assert isinstance(sampler, BandTableSampler)
    return sampler


def _skewed_fixed_target() -> BandTableSampler:
    """Target uniform (no table), drawing under the policy SKEWED."""
    sampler = _band(None)
    sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
    sampler.begin_optimizer_step(1)
    return sampler


def test_off_builds_no_sampler():
    assert make_noise_sampler(_config(), band_count=8, seed=0) is None


# ── Two-phase ────────────────────────────────────────────────────────────────


def test_two_phase_starts_middle_biased():
    assert _two_phase().density(0.0).mass(0.25, 0.75) == pytest.approx(0.7281, abs=0.002)


def test_two_phase_is_uniform_after_the_transition():
    sampler = _two_phase()
    for progress in (0.6, 1.0):
        masses = sampler.density(progress).cell_mass
        assert masses.numel() == 1024
        assert torch.allclose(masses, torch.full((1024,), 1 / 1024, dtype=torch.float64))


def test_two_phase_halfway_is_the_even_mix():
    assert _two_phase().density(0.45).mass(0.25, 0.75) == pytest.approx(0.6140, abs=0.002)


def test_a_zero_transition_switches_at_the_warm_end():
    sampler = _two_phase(two_phase_warm_fraction=0.4, two_phase_transition_fraction=0.0)
    assert sampler.density(0.399).mass(0.25, 0.75) == pytest.approx(0.7281, abs=0.002)
    assert sampler.density(0.4).mass(0.25, 0.75) == pytest.approx(0.5, abs=1e-9)


def test_two_phase_draws_carry_no_weight_and_no_policy():
    draw = _two_phase().draw(16, CPU, progress=0.0)
    assert draw.weight is None
    assert draw.policy_version is None
    assert draw.sampler == "two_phase"
    assert draw.objective == "reweighted"


# ── Band table ───────────────────────────────────────────────────────────────


def test_a_band_draw_records_its_density():
    sampler = _band(SKEWED, objective="reweighted")
    draw = sampler.draw(20_000, CPU, progress=0.0)
    band = (draw.fractions * 8).long().clamp(max=7)
    assert torch.allclose(draw.density[band == 7], torch.tensor(6.88), atol=1e-4)
    assert torch.allclose(draw.density[band == 0], torch.tensor(0.16), atol=1e-4)
    assert draw.weight is None
    assert draw.policy_version == 0
    assert draw.objective == "reweighted"


def test_a_config_table_below_the_floor_is_refused():
    with pytest.raises(ValueError, match="floor"):
        _band([0.005] + [0.995 / 7] * 7)
    with pytest.raises(ValueError, match="8"):
        _band([0.25] * 4)


def test_fixed_target_keeps_the_objective_and_reweighted_moves_it():
    sampler = _skewed_fixed_target()
    draw = sampler.draw(200_000, CPU, progress=0.0)
    band = (draw.fractions * 8).long().clamp(max=7)
    assert torch.allclose(draw.weight[band < 7], torch.tensor(6.25), atol=1e-4)
    assert torch.allclose(draw.weight[band == 7], torch.tensor(0.14535), atol=1e-4)
    assert float((draw.weight * draw.fractions).mean()) == pytest.approx(0.5, abs=0.01)
    assert float(draw.fractions.mean()) == pytest.approx(0.8675, abs=0.01)


def _uniform_and_skewed():
    uniform = _band(None)
    return [uniform, _skewed_fixed_target()]


@pytest.mark.parametrize("which", [0, 1])
def test_fixed_target_holds_on_a_restricted_clock(which):
    sampler = _uniform_and_skewed()[which]
    where = NoiseRange(0.25, 1.0)
    draw = sampler.draw(200_000, CPU, progress=0.0, where=where)
    assert float(draw.fractions.min()) >= 0.25
    assert float(draw.weight.mean()) == pytest.approx(1.0, abs=0.01)
    assert float((draw.weight * draw.fractions).mean()) == pytest.approx(0.625, abs=0.01)


@pytest.mark.parametrize("which", [0, 1])
def test_fixed_target_holds_for_a_pinned_expert(which):
    sampler = _uniform_and_skewed()[which]
    draw = sampler.draw(200_000, CPU, progress=0.0, where=NoiseRange(0.8, 1.0))
    band = (draw.fractions * 8).long().clamp(max=7)
    if which == 1:
        assert torch.allclose(draw.weight[band == 6], torch.tensor(27.25), atol=1e-3)
        assert torch.allclose(draw.weight[band == 7], torch.tensor(0.63372), atol=1e-4)
        exact = (0.02 * 0.6 / 0.872) * 27.25 + (0.86 / 0.872) * (0.625 / (0.86 / 0.872))
        assert exact == pytest.approx(1.0)
    assert float(draw.weight.mean()) == pytest.approx(1.0, abs=0.01)
    assert float((draw.weight * draw.fractions).mean()) == pytest.approx(0.9, abs=0.01)
    top = sampler.draw(1000, CPU, progress=0.0, where=NoiseRange(0.875, 1.0))
    assert torch.equal(top.weight, torch.ones(1000))


def _routed_mean(sampler: BandTableSampler, steps: int, forced: float | None) -> float:
    gen = torch.Generator().manual_seed(5)
    density = sampler.density(0.0)
    p_high = density.mass(0.875, 1.0) / density.mass(0.0, 1.0)
    chance_high = p_high if forced is None else forced
    total = 0.0
    # Each step routes to one range with ``chance_high``, then draws one item in it.
    highs = int((torch.rand(steps, generator=gen) < chance_high).sum())
    lows = steps - highs
    for count, (lo, hi), chance in (
        (highs, (0.875, 1.0), chance_high), (lows, (0.0, 0.875), 1 - chance_high),
    ):
        if count == 0:
            continue
        draw = sampler.draw(count, CPU, progress=0.0, where=NoiseRange(lo, hi, chance, 0.0, 1.0))
        total += float((draw.weight * draw.fractions).sum())
    return total / steps


@pytest.mark.parametrize("which", [0, 1])
def test_fixed_target_holds_for_routed_experts(which):
    sampler = _uniform_and_skewed()[which]
    assert _routed_mean(sampler, 200_000, None) == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("which", [0, 1])
def test_fixed_target_holds_when_the_routing_chance_is_not_the_mass(which):
    sampler = _uniform_and_skewed()[which]
    assert _routed_mean(sampler, 200_000, 0.5) == pytest.approx(0.5, abs=0.01)


# ── State ────────────────────────────────────────────────────────────────────


def test_a_set_policy_waits_for_the_next_optimizer_step():
    sampler = _band(None)
    sampler.set_policy(BandPolicy(4, tuple(SKEWED)))
    assert sampler.active_policy.version == 0
    assert sampler.draw(4, CPU, progress=0.0).policy_version == 0
    sampler.begin_optimizer_step(1)
    assert sampler.active_policy.version == 4
    assert sampler.draw(4, CPU, progress=0.0).policy_version == 4


def test_a_policy_that_fails_validation_is_refused_at_once():
    sampler = _band(None)
    with pytest.raises(ValueError):
        sampler.set_policy(BandPolicy(1, (0.5, 0.5)))


@pytest.mark.parametrize("accumulation", [1, 4, 16])
def test_per_step_state_vs_per_batch_input_one_policy_per_accumulation_window(accumulation):
    sampler = _band(None)
    versions: list[list[int]] = []
    for step in range(4):
        window = []
        for micro in range(accumulation):
            if step == 1 and micro == min(2, accumulation - 1):
                sampler.set_policy(BandPolicy(7, tuple(SKEWED)))
            window.append(sampler.draw(2, CPU, progress=step / 4).policy_version)
        versions.append(window)
        sampler.begin_optimizer_step(step + 1)
    assert versions[0] == [0] * accumulation
    assert versions[1] == [0] * accumulation
    assert versions[2] == [7] * accumulation
    assert versions[3] == [7] * accumulation


@pytest.mark.parametrize("accumulation", [1, 4, 16])
def test_batching_changes_sampling_weight_band_frequency_holds_under_accumulation(accumulation):
    sampler = _band(SKEWED, objective="reweighted")
    counts = torch.zeros(8)
    for step in range(4000 // accumulation):
        for _ in range(accumulation):
            draw = sampler.draw(1, CPU, progress=0.0)
            counts += torch.bincount((draw.fractions * 8).long().clamp(max=7), minlength=8)
        sampler.begin_optimizer_step(step + 1)
    shares = (counts / counts.sum()).tolist()
    for share, expected in zip(shares, SKEWED):
        assert abs(share - expected) < 0.02


def test_same_seed_same_draws():
    a = _two_phase().draw(64, CPU, progress=0.1).fractions
    b = _two_phase().draw(64, CPU, progress=0.1).fractions
    assert torch.equal(a, b)
    c = make_noise_sampler(_config(noise_sampler="two_phase"), band_count=8, seed=1).draw(64, CPU, progress=0.1)
    assert not torch.equal(a, c.fractions)


def test_without_a_seed_the_sampler_takes_one_draw_from_the_global_generator():
    torch.manual_seed(11)
    a = make_noise_sampler(_config(noise_sampler="two_phase"), band_count=8, seed=None)
    after_a = torch.get_rng_state()
    torch.manual_seed(11)
    torch.randint(0, 2**62, (1,))
    assert torch.equal(after_a, torch.get_rng_state())
    torch.manual_seed(11)
    b = make_noise_sampler(_config(noise_sampler="two_phase"), band_count=8, seed=None)
    assert torch.equal(a.draw(8, CPU, progress=0.0).fractions, b.draw(8, CPU, progress=0.0).fractions)


def test_checkpoint_state_restores_the_stream_and_both_policies():
    unbroken = _band(None)
    resumed_from = _band(None)
    for sampler in (unbroken, resumed_from):
        sampler.set_policy(BandPolicy(2, tuple(SKEWED)))
        sampler.begin_optimizer_step(1)
        for _ in range(37):
            sampler.draw(1, CPU, progress=0.0)
        sampler.set_policy(BandPolicy(3, tuple([0.125] * 8)))
    state = resumed_from.state_dict()
    fresh = _band(None, seed=99)
    fresh.load_state_dict(state)
    assert fresh.active_policy == BandPolicy(2, tuple(SKEWED))
    expected = [unbroken.draw(1, CPU, progress=0.0).fractions for _ in range(50)]
    got = [fresh.draw(1, CPU, progress=0.0).fractions for _ in range(50)]
    assert all(torch.equal(a, b) for a, b in zip(expected, got))
    fresh.begin_optimizer_step(2)
    assert fresh.active_policy.version == 3


def test_a_state_from_other_settings_is_refused():
    state = _band(None).state_dict()
    with pytest.raises(ValueError, match="settings"):
        _band(SKEWED).load_state_dict(state)
    with pytest.raises(ValueError, match="settings"):
        _two_phase().load_state_dict(state)


def test_no_draw_reads_a_device_tensor_on_the_host(monkeypatch):
    two_phase = _two_phase()
    band = _skewed_fixed_target()

    def refuse(*_args, **_kwargs):
        raise AssertionError("a draw read a tensor on the host")

    monkeypatch.setattr(torch.Tensor, "item", refuse)
    monkeypatch.setattr(torch.Tensor, "cpu", refuse)
    monkeypatch.setattr(torch.Tensor, "__bool__", refuse)
    for progress in (0.0, 0.45, 0.9):
        two_phase.draw(8, CPU, progress=progress)
    band.draw(8, CPU, progress=0.0)
    band.draw(8, CPU, progress=0.0, where=NoiseRange(0.8, 1.0, 0.3, 0.0, 1.0))
    monkeypatch.undo()
