"""The families that declare a clock for the opt-in noise samplers, and the dual-expert routing.

Each family's own trainer is built as a job builds it (the shared ``setup()``, then the noise path),
without weights, on the CPU.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from app.engine.core.pipeline.noise_bands import band_centres, noise_fraction_of, timesteps_for_bands
from app.engine.models.families.wan22.expert_router import HIGH, LOW, ExpertRouter
from app.engine.models.registry import registry
from app.engine.strategies import noise_clock
from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.timestep_sampling import TimestepSampler
from tests.support.training_shell import job_trainer

SKEWED = [0.02] * 7 + [0.86]
WAN = "wan2.2-t2v-a14b"
BERNINI = "bernini-r-14b"


@pytest.fixture(scope="module", autouse=True)
def _registry():
    registry.initialize()


def _shell(definition_id: str, config: dict, *, steps: int = 1000, noise_path: bool = True):
    return job_trainer(definition_id, {"seed": 0, **config}, steps=steps, noise_path=noise_path)


def _video(batch: int = 1, cells: int = 4) -> torch.Tensor:
    return torch.zeros(batch, 16, 2, cells, cells)


def _step(trainer, step: int, latents: torch.Tensor):
    """Step ``step``'s draw, after the hook the loop runs before it (with ``step - 1``)."""
    trainer.global_step = step
    trainer.driver.on_optimizer_step(step - 1)
    return trainer.draw_training_timesteps(latents.shape[0], latents, latents)


# ── SDXL ─────────────────────────────────────────────────────────────────────


def test_sdxl_draws_whole_steps_its_scheduler_indexes():
    trainer = _shell("sdxl_base_1.0", {"noise_sampler": "two_phase"})
    latents = torch.zeros(64, 4, 8, 8)
    timesteps, draw = trainer.draw_training_timesteps(64, latents, latents)
    assert timesteps.dtype == torch.long
    assert int(timesteps.min()) >= 0 and int(timesteps.max()) <= 999
    trainer.add_noise(latents, torch.ones_like(latents), timesteps)
    weight = trainer.compute_loss_weight(timesteps)
    assert weight is not None and weight.shape == (64,)
    reached = noise_fraction_of(trainer, timesteps, latents)
    assert float((reached - draw.fractions).abs().max()) <= (0.04128 - 0.02915) / 2 + 1e-4


def test_sdxl_band_timesteps_are_whole_steps_at_each_band_centre():
    trainer = _shell("sdxl_base_1.0", {})
    like = torch.zeros(1, 4, 8, 8)
    timesteps = timesteps_for_bands(trainer, 8, like)
    assert timesteps.dtype == torch.long
    reached = noise_fraction_of(trainer, timesteps, like).double()
    assert torch.allclose(reached, band_centres(8), atol=0.01)


def test_sdxl_at_32_bands_is_refused_naming_the_unreachable_centre():
    trainer = _shell("sdxl_base_1.0", {})
    with pytest.raises(ValueError, match=r"0\.016 reaches 0\.029"):
        timesteps_for_bands(trainer, 32, torch.zeros(1, 4, 8, 8))


# ── HiDream-O1, MiniMax-H3-Image ─────────────────────────────────────────────


def test_hidream_draws_stay_in_its_sigma_range():
    trainer = _shell("hidream_o1_image", {"noise_sampler": "band_table"}, noise_path=False)
    timesteps, draw = trainer.draw_training_timesteps(20_000, None)
    assert float(timesteps.min()) >= 0.001 and float(timesteps.max()) <= 0.9999
    assert torch.allclose(timesteps, draw.fractions, atol=1e-3)


def test_h3_image_draws_one_timestep_for_the_whole_batch():
    trainer = _shell("minimax-h3-image-t2i", {"noise_sampler": "band_table", "distillation_handling": "none"})
    latents = torch.zeros(4, 16, 8, 8)
    before = trainer.noise_sampler.generator.get_state()
    timesteps, draw = trainer.draw_training_timesteps(4, latents, latents)
    assert timesteps.shape == (4,) and bool((timesteps == timesteps[0]).all())
    assert draw.fractions.shape == (4,)
    probe = torch.Generator()
    probe.set_state(before)
    torch.rand(1, generator=probe, dtype=torch.float64)
    assert torch.equal(probe.get_state(), trainer.noise_sampler.generator.get_state())


# ── The router on its own ────────────────────────────────────────────────────

_STATE_KEYS = {
    "seed", "p_high", "boundary_frac", "switch_interval", "active_expert", "pinned_expert",
    "rng_state", "block_decisions", "block_u", "last_shape",
}


class _HighShare:
    """A density over the noise fraction with ``p`` of its mass above 0.875, flat on each side."""

    def __init__(self, p: float):
        self.p = p

    def mass(self, lo: float, hi: float) -> float:
        def part(a, b, share):
            return max(min(hi, b) - max(lo, a), 0.0) / (b - a) * share

        return part(0.0, 0.875, 1 - self.p) + part(0.875, 1.0, self.p)


def test_a_router_without_a_noise_density_saves_the_state_it_saved_before():
    router = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"}, mc_samples=1000)
    router.choose_expert(1)
    router.expert_for_batch((1, 16, 2, 4, 4))
    assert set(router.state_dict()) == _STATE_KEYS
    assert router.decision_probability is None


def test_a_router_without_a_noise_density_still_estimates_in_its_constructor():
    calls = []

    def draw(n):
        calls.append(n)
        return torch.rand(n) * 1000.0

    router = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"}, seed=3, mc_samples=5000,
                          timestep_draw=draw)
    assert calls == [5000]
    again = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"}, seed=3, mc_samples=5000,
                         timestep_draw=lambda n: torch.rand(n) * 1000.0)
    assert router.p_high == again.p_high


def test_a_router_with_a_noise_density_draws_nothing_and_keeps_its_block_probabilities():
    def refuse(*_args, **_kwargs):
        raise AssertionError("the estimate drew")

    with patch.object(TimestepSampler, "sample_scaled", refuse):
        router = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"}, timestep_draw=refuse,
                              noise_density=lambda progress: _HighShare(0.3))
        assert router.p_high == pytest.approx(0.3)
        router.choose_expert(1)
        router.expert_for_batch((1, 4))
    assert router.decision_probability == pytest.approx(0.3)
    state = router.state_dict()
    assert state["block_p"] == {1: pytest.approx(0.3)}
    other = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"},
                         noise_density=lambda progress: _HighShare(0.5))
    other.load_state_dict(state)
    assert other.decision_probability == pytest.approx(0.3)


def test_the_router_routes_a_batch_on_its_clock_and_works_its_ranges_out_once():
    router = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"},
                          noise_density=lambda progress: _HighShare(0.125))
    clock = _StubClock()
    calls = []
    real = clock.fractions_of
    clock.fractions_of = lambda t: calls.append(t) or real(t)
    router.choose_expert(0)
    lo, hi, probability, run_lo, run_hi = router.range_for_batch(clock, (1, 16, 2, 4, 4))
    assert (run_lo, run_hi) == (0.2, 1.0)
    expert = router.active_expert
    assert (lo, hi) == ((0.875, 1.0) if expert == HIGH else (0.2, 0.875))
    p_high = 0.125 / 0.8  # a uniform density's mass above the boundary over its mass on [0.2, 1)
    assert router.decision_probability == pytest.approx(p_high)
    assert probability == pytest.approx(p_high if expert == HIGH else 1 - p_high)
    for step in range(1, 5):
        router.choose_expert(step)
        router.range_for_batch(clock, (1, 16, 2, 4, 4))
    assert len(calls) == 1
    pinned = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"}, pinned_expert="high",
                          noise_density=lambda progress: _HighShare(0.125))
    assert pinned.range_for_batch(clock, None) == (0.875, 1.0, 1.0, 0.875, 1.0)
    assert pinned.trained_experts == (HIGH,)


# ── Dual experts through their trainers ──────────────────────────────────────


@pytest.mark.parametrize("definition_id", [WAN, BERNINI])
def test_dual_expert_setup_with_a_lab_sampler_measures_no_clock(definition_id):
    def no_clock(*_args, **_kwargs):
        raise AssertionError("setup measured a clock")

    with patch.object(noise_clock.NoiseClock, "measure", no_clock):
        trainer = _shell(definition_id, {"noise_sampler": "band_table"}, noise_path=False)
    assert trainer.expert_router is not None
    assert trainer.expert_router.decision_probability is None


@pytest.mark.parametrize("definition_id", [WAN, BERNINI])
def test_each_expert_draws_only_in_its_own_range_without_redraw(definition_id):
    trainer = _shell(definition_id, {"noise_sampler": "two_phase"})

    def refuse(*_args, **_kwargs):
        raise AssertionError("a lab draw redrew")

    with patch.object(TimestepSampler, "draw_in_band", refuse):
        seen = set()
        for step in range(200):
            _, draw = _step(trainer, step, _video(2))
            expert = trainer.expert_router.active_expert
            seen.add(expert)
            if expert == HIGH:
                assert float(draw.fractions.min()) >= 0.875
            else:
                assert float(draw.fractions.max()) < 0.875
    assert seen == {HIGH, LOW}


@pytest.mark.parametrize("definition_id", [WAN, BERNINI])
def test_the_router_estimate_draws_nothing_and_leaves_the_samplers_stream_untouched(definition_id):
    trainer = _shell(definition_id, {"noise_sampler": "band_table"})
    before = trainer.noise_sampler.generator.get_state()

    def refuse(*_args, **_kwargs):
        raise AssertionError("the router drew")

    with patch.object(TimestepSampler, "sample_scaled", refuse), \
            patch.object(type(trainer), "_warped_draw", refuse, create=True):
        for block in range(50):
            trainer.expert_router.choose_expert(block)
            trainer.expert_router.estimate_p_high(0.5, (1, 16, 2, 4, 4))
    assert torch.equal(before, trainer.noise_sampler.generator.get_state())


class _StubClock:
    """Reachable range [0.2, 1.0) on a 0-1000 lerp clock."""

    fraction_range = (0.2, 1.0)
    discrete = False

    def timesteps_for(self, fractions):
        return fractions * 1000.0

    def fractions_of(self, timesteps):
        return timesteps.float() / 1000.0


class _SquaredClock:
    """Reachable range [0, 1) on a clock whose fraction is ``(t / 1000) ** 2``."""

    fraction_range = (0.0, 1.0)
    discrete = False

    def timesteps_for(self, fractions):
        return fractions.sqrt() * 1000.0

    def fractions_of(self, timesteps):
        return (timesteps.float() / 1000.0) ** 2


def test_per_step_state_vs_per_batch_input_the_deciding_batch_keeps_its_clock_for_the_step():
    router = ExpertRouter(0.875, timestep_cfg={"timestep_sampling": "uniform"},
                          noise_density=lambda progress: _HighShare(0.125))
    first, second = _StubClock(), _SquaredClock()
    router.choose_expert(0)
    deciding = router.range_for_batch(first, (1, 16, 2, 4, 4))
    later = router.range_for_batch(second, (1, 16, 2, 8, 8))
    expert = router.active_expert
    # One routing chance for the whole step: the one its decision compared its uniform with.
    assert later[2] == deciding[2]
    # Each micro-batch draws on its own side of the boundary timestep, on its own clock.
    boundary = 0.875 ** 2
    assert later[:2] == ((boundary, 1.0) if expert == HIGH else (0.0, boundary))
    assert later[3:] == (0.0, 1.0)
    # The step's next prediction reads the clock that decided it, not the last batch's.
    assert router.estimate_p_high(0.0) == pytest.approx(0.125 / 0.8)


def test_the_first_batch_redecides_the_block_with_the_measured_range():
    trainer = _shell(WAN, {"noise_sampler": "band_table", "band_table_objective": "fixed_target"})
    router = trainer.expert_router
    assert router.p_high == pytest.approx(0.125)
    trainer.noise_clock_for = lambda like: _StubClock()
    latents = _video(4)
    _, draw = trainer.draw_training_timesteps(4, latents, latents)
    p = router.decision_probability
    assert p == pytest.approx(0.125 / 0.8)
    assert torch.allclose(draw.weight, torch.ones(4))


def test_the_router_never_caches_a_lab_probability():
    trainer = _shell(WAN, {"noise_sampler": "band_table"})
    latents = _video()
    trainer.global_step = 0  # one progress for both steps
    trainer.driver.on_optimizer_step(-1)
    trainer.draw_training_timesteps(1, latents, latents)
    assert trainer.expert_router.decision_probability == pytest.approx(0.125)
    trainer.noise_sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
    trainer._latch_noise_policy(0)
    trainer.driver.on_optimizer_step(0)
    trainer.draw_training_timesteps(1, latents, latents)
    assert trainer.expert_router.decision_probability == pytest.approx(0.86)


def _high_share(trainer, steps: int, first: int = 0) -> float:
    highs = 0
    for step in range(first, first + steps):
        _step(trainer, step, _video())
        trainer._latch_noise_policy(step)
        highs += trainer.expert_router.active_expert == HIGH
    return highs / steps


def test_the_expert_step_share_follows_the_lab_density():
    trainer = _shell(WAN, {"noise_sampler": "band_table"}, steps=10**9)
    assert _high_share(trainer, 4000) == pytest.approx(0.125, abs=0.02)


def test_a_new_policy_moves_the_expert_share_from_the_next_step():
    trainer = _shell(WAN, {"noise_sampler": "band_table"}, steps=10**9)
    assert _high_share(trainer, 1000) == pytest.approx(0.125, abs=0.04)
    trainer.noise_sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
    assert _high_share(trainer, 1000, first=1000) == pytest.approx(0.86, abs=0.04)


@pytest.mark.parametrize("switch_interval", [1, 4])
def test_fixed_target_holds_through_the_real_router(switch_interval):
    trainer = _shell(WAN, {"noise_sampler": "band_table", "band_table_objective": "fixed_target",
                           "expert_switch_interval": switch_interval}, steps=10**9)
    trainer.noise_sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
    trainer._latch_noise_policy(-1)
    total = 0.0
    steps = 20_000
    for step in range(steps):
        _, draw = _step(trainer, step, _video())
        total += float((draw.weight * draw.fractions).sum())
    assert total / steps == pytest.approx(0.5, abs=0.02)


def test_fixed_target_on_a_pinned_expert_weighs_every_draw_one():
    trainer = _shell(WAN, {"noise_sampler": "band_table", "band_table_objective": "fixed_target",
                           "expert_mode": "high"})
    trainer.noise_sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
    trainer._latch_noise_policy(-1)
    for step in range(20):
        _, draw = _step(trainer, step, _video(4))
        assert float(draw.fractions.min()) >= 0.875
        assert torch.allclose(draw.weight, torch.ones(4))


def test_per_step_state_vs_per_batch_input_a_mixed_shape_window_keeps_one_expert_and_one_policy():
    trainer = _shell(WAN, {"noise_sampler": "band_table"}, steps=10**9)
    shapes = [_video(cells=4), _video(cells=8), _video(cells=4), _video(cells=6)]
    for step in range(40):
        trainer.global_step = step
        trainer.driver.on_optimizer_step(step - 1)
        experts, versions = set(), set()
        for micro, latents in enumerate(shapes):
            if micro == 1:
                trainer.noise_sampler.set_policy(BandPolicy(step + 1, tuple(SKEWED if step % 2 else [0.125] * 8)))
            _, draw = trainer.draw_training_timesteps(1, latents, latents)
            experts.add(trainer.expert_router.active_expert)
            versions.add(draw.policy_version)
        assert len(experts) == 1 and len(versions) == 1
        assert versions == {step}
        trainer._latch_noise_policy(step)


def test_a_table_with_no_mass_for_one_expert_is_refused():
    table = [1e-9] * 7 + [1 - 7e-9]
    trainer = _shell(WAN, {"noise_sampler": "band_table", "band_table": table, "band_table_floor": 1e-9})
    with pytest.raises(ValueError, match=r"low expert's noise range \[0\.0000, 0\.8750\)"):
        _step(trainer, 0, _video())
