"""Every registered definition trains with each opt-in noise sampler, or refuses by a pinned reason.

Each definition's own trainer is built as the noise map builds it (``noise_map.sampling_shell``:
the job's own constructors, the shared sampler setup, ``_init_noise_path``), without weights.
"""
from __future__ import annotations

import asyncio
import copy
import re
from pathlib import Path

import pytest
import torch

from app.engine.core import noise_map
from app.engine.core.pipeline.noise_bands import band_edges, noise_fraction_of
from app.engine.core.pipeline.pipeline_optimization import noise_sampler_components
from app.engine.models.registry import registry
from app.engine.strategies.noise_clock import ROUND_TRIP_TOLERANCE, NoiseClock

registry.initialize()
DEFINITIONS = sorted(registry.list_models())

SAMPLERS = {
    "two_phase": {"noise_sampler": "two_phase"},
    "band_table_reweighted": {"noise_sampler": "band_table", "band_table_objective": "reweighted"},
    "band_table_fixed_target": {"noise_sampler": "band_table", "band_table_objective": "fixed_target"},
}

_OWN_LOSS = "band_table_objective fixed_target: the {family} family computes its own step loss and does not apply the importance weight"
# (sampler, family) -> the reason its setup refuses it; every other pair trains.
REFUSED = {
    ("band_table_fixed_target", family): _OWN_LOSS.format(family=family)
    for family in ("hidream_o1", "ltx2", "minimax_h3")
}

STEPS = 200


def _config(definition, sampler: dict) -> dict:
    config = {**sampler, "seed": 0}
    if getattr(definition, "distillation", None) is not None:
        config["distillation_handling"] = "none"  # no training adapter to fetch
    return config


def _latents(definition, batch: int) -> torch.Tensor:
    caps = noise_map.capabilities(definition)
    return noise_map.latents_for(definition, 4, 4 if caps.get("is_audio_family") else 3, batch, caps)


DRAWS = 8000  # a band share's standard error stays below 0.004


def _draws(trainer, latents: torch.Tensor):
    """The loop's draws, ``DRAWS`` distinct ones: the driver's hook before each step, the latch after."""
    hook = getattr(trainer.driver, "on_optimizer_step", None)
    per_step = 1 if getattr(trainer, "one_timestep_per_batch", False) else latents.shape[0]
    timesteps, fractions = [], []
    for step in range(DRAWS // per_step):
        trainer.global_step = 0  # one progress: the expected shares are one density's
        if hook is not None:
            hook(step - 1)
        t, draw = trainer.draw_training_timesteps(latents.shape[0], latents, latents)
        timesteps.append(t[:per_step])
        fractions.append(draw.fractions[:per_step])
        trainer._latch_noise_policy(step)
    return torch.cat(timesteps), torch.cat(fractions)


def _check_round_trip(trainer, clock, timesteps, fractions, like):
    reached = noise_fraction_of(trainer, timesteps, like).double()
    asked = fractions.double()
    if not clock.discrete:
        assert float((reached - asked).abs().max()) <= ROUND_TRIP_TOLERANCE + 1e-6
        return
    low, high = (int(round(v)) for v in clock.domain)
    for step in (timesteps - 1, timesteps + 1):
        neighbour = noise_fraction_of(trainer, step.clamp(low, high), like).double()
        assert bool(((reached - asked).abs() <= (neighbour - asked).abs() + 1e-9).all())


@pytest.mark.parametrize("sampler", sorted(SAMPLERS))
@pytest.mark.parametrize("definition_id", DEFINITIONS)
def test_every_registered_definition_trains_with_each_sampler_or_refuses_by_name(definition_id, sampler):
    definition = registry.get_definition(definition_id)
    refusal = REFUSED.get((sampler, definition.family))
    if refusal is not None:
        with pytest.raises(ValueError) as caught:
            noise_map.sampling_shell(definition, _config(definition, SAMPLERS[sampler]), STEPS)
        assert refusal in str(caught.value)
        return
    trainer = noise_map.sampling_shell(definition, _config(definition, SAMPLERS[sampler]), STEPS)
    latents = _latents(definition, 16)
    timesteps, fractions = _draws(trainer, latents)
    clock = trainer.noise_clock_for(latents)

    low, high = clock.domain
    assert float(timesteps.min()) >= low - 1e-6 and float(timesteps.max()) <= high + 1e-6
    assert timesteps.dtype == (torch.long if clock.discrete else torch.float32)
    _check_round_trip(trainer, clock, timesteps, fractions, latents)

    lo, hi = clock.fraction_range
    density = trainer.noise_sampler.density(0.0)
    edges = band_edges(8).tolist()
    reachable = density.mass(lo, hi)
    expected = [density.mass(max(a, lo), min(b, hi)) / reachable for a, b in zip(edges, edges[1:])]
    band = (fractions.double() * 8).floor().clamp(0, 7).long()
    shares = (torch.bincount(band, minlength=8).double() / band.numel()).tolist()
    for share, want in zip(shares, expected):
        assert abs(share - want) <= 0.02

    batch, _ = trainer.draw_training_timesteps(latents.shape[0], latents, latents)
    noise = torch.randn_like(latents)
    trainer.add_noise(latents, noise, batch)
    trainer.compute_target(latents, noise, batch)


# ── No family holds sampler math ─────────────────────────────────────────────

_LAB_MODULES = re.compile(r"\b(?:noise_samplers|noise_density|noise_clock|band_policy)\b")
_LAB_NAMES = re.compile(r"\b(?:TwoPhaseSampler|BandTableSampler|NoiseSampler|NoiseDensity|NoiseClock|"
                        r"BandPolicy|make_noise_sampler)\b")


def lab_sampler_offenders(root: Path) -> list[str]:
    """Every module under ``root`` that imports a lab sampler module or names a lab sampler class."""
    offenders = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        imports = "\n".join(line for line in text.splitlines() if re.match(r"\s*(?:from|import)\s", line))
        if _LAB_MODULES.search(imports) or _LAB_NAMES.search(text):
            offenders.append(str(path))
    return offenders


def test_new_family_never_bypasses_a_shared_factory_no_family_module_names_a_lab_sampler():
    families = Path(__file__).resolve().parents[2] / "app" / "engine" / "models" / "families"
    assert families.is_dir()
    assert lab_sampler_offenders(families) == []


def test_the_family_scan_finds_a_module_that_names_a_lab_sampler(tmp_path):
    family = tmp_path / "some_family"
    family.mkdir()
    (family / "imports.py").write_text("from app.engine.strategies.noise_samplers import NoiseRange\n")
    (family / "names.py").write_text("SAMPLER = 'x'\nclass Mine(TwoPhaseSampler):\n    pass\n")
    (family / "clean.py").write_text("noise_sampler = None  # an attribute, no sampler math\n")
    assert lab_sampler_offenders(tmp_path) == [str(family / "imports.py"), str(family / "names.py")]


# ── Parity with the job ──────────────────────────────────────────────────────


def _job(definition, config: dict, steps: int):
    run_config = {**copy.deepcopy(noise_map._BASE_CONFIG), **config, "max_train_steps": steps}
    family = registry.get_family_class(definition.family)(definition, run_config)
    trainer = family.get_trainer_class()(definition=definition, run_config=run_config)
    trainer.device = torch.device("cpu")
    trainer.max_train_steps = steps
    asyncio.run(trainer.setup())
    try:
        scheduler = noise_map._init_scheduler(trainer)
    except Exception as exc:  # noqa: BLE001 -- as the shell keeps it
        scheduler = noise_map._FailedScheduler(exc)
    trainer._init_noise_path(scheduler)
    return trainer


@pytest.mark.parametrize("definition_id", DEFINITIONS)
def test_setup_parity_the_shell_builds_the_sampler_the_job_builds(definition_id):
    definition = registry.get_definition(definition_id)
    config = _config(definition, {"noise_sampler": "band_table", "validation_timestep_bands": 6})
    shell = noise_map.sampling_shell(definition, config, STEPS)
    job = _job(definition, config, STEPS)
    assert type(shell.noise_sampler) is type(job.noise_sampler)
    assert shell.noise_sampler.settings() == job.noise_sampler.settings()
    assert shell.noise_sampler.band_count == job.noise_sampler.band_count == 6
    like = _latents(definition, 1)
    assert NoiseClock.measure(shell, like).domain == NoiseClock.measure(job, like).domain


@pytest.mark.parametrize("definition_id", DEFINITIONS)
def test_off_is_bit_identical_for_every_registered_definition(definition_id):
    definition = registry.get_definition(definition_id)
    config = _config(definition, {})
    latents = _latents(definition, 2)
    runs = []
    for seam in (False, True):
        trainer = noise_map.sampling_shell(definition, config, 64)
        hook = getattr(trainer.driver, "on_optimizer_step", None)
        torch.default_generator.manual_seed(5)
        draws = []
        for step in range(64):
            trainer.global_step = step
            if hook is not None:
                hook(step - 1)
            if seam:
                t, draw = trainer.draw_training_timesteps(2, latents, latents)
                assert draw is None
            else:
                t = trainer.sample_timesteps(2, latents)
            draws.append(t)
        runs.append((torch.cat(draws), torch.get_rng_state()))
        assert trainer.noise_sampler is None
        assert noise_sampler_components(trainer) == {}
        assert trainer.noise_sampler_step_log() == {}
        router = getattr(trainer, "expert_router", None)
        if router is not None:
            assert "block_p" not in router.state_dict()
    assert torch.equal(runs[0][0], runs[1][0])
    assert torch.equal(runs[0][1], runs[1][1])


# ── The noise map ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", ["flux3-image-klein-base", "sdxl_base_1.0"])
def test_the_map_shows_two_phase_moving_from_the_middle_to_flat(model):
    report = noise_map.build_report([model], [noise_map.parse_sampler("two_phase")], [512],
                                    steps=2000, phases=4, draws_per_step=4)
    (row,) = report["rows"]
    assert row["status"] == "mapped", row["reason"]
    assert row["sampler_config"]["noise_sampler"] == "two_phase"
    first, last = row["phases"][0]["shares"], row["phases"][-1]["shares"]
    assert sum(first[2:6]) > 0.6
    for share in last:
        assert abs(share - 1 / 8) < 0.035


def test_a_timestep_mode_on_sdxl_is_still_not_mapped():
    report = noise_map.build_report(["sdxl_base_1.0"], [noise_map.parse_sampler("uniform")], [512],
                                    steps=10, phases=1, draws_per_step=2)
    (row,) = report["rows"]
    assert row["status"] == "not_mapped"
    assert row["reason"] == noise_map.NO_FLOW_SAMPLING


def test_the_lab_samplers_parse_with_their_numeric_settings():
    spec = noise_map.parse_sampler("two_phase:two_phase_warm_fraction=0.2,two_phase_end_uniform=0.5")
    assert spec.config == {"noise_sampler": "two_phase", "two_phase_warm_fraction": 0.2, "two_phase_end_uniform": 0.5}
    assert noise_map.parse_sampler("band_table:band_table_floor=0.02").config == {
        "noise_sampler": "band_table", "band_table_floor": 0.02,
    }
    with pytest.raises(ValueError, match="band_table"):
        noise_map.parse_sampler("band_table:band_table=0.5")
