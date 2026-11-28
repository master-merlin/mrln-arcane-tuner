"""The shared draw seam of the opt-in noise samplers in the training pipeline.

Off, the seam is the family's own ``sample_timesteps`` and nothing else; on, every draw is the
sampler's noise fraction on the family's measured clock, its weight reaches the shared loss, its
policy latches between optimizer steps, and its state rides the checkpoint.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.engine.components.checkpoints import CheckpointManager
from app.engine.core.pipeline import GenericTrainingPipeline
from app.engine.core.pipeline.pipeline_base import PipelineBaseMixin
from app.engine.core.pipeline.pipeline_loading import PipelineLoadingMixin
from app.engine.core.pipeline.pipeline_optimization import checkpoint_components
from app.engine.models.registry import registry
from app.engine.strategies import noise_clock
from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.noise_samplers import NoiseDraw, make_noise_sampler
from app.engine.strategies.timestep_keys import (
    NOISE_SAMPLER_KEYS,
    NOISE_SAMPLER_SCHEMA_DEFAULTS,
    noise_sampler_labels,
    noise_sampler_name,
)
from tests.support.training_shell import job_trainer

SKEWED = [0.02] * 7 + [0.86]


@pytest.fixture(scope="module", autouse=True)
def _registry():
    registry.initialize()


class _Stub(GenericTrainingPipeline):
    """A family on the shared 0-1000 clock (``add_noise`` the flow-match lerp), built without
    ``__init__``: only what the seam, the loss and the checkpoint components read."""

    family_name = "stub"

    def __init__(self, config: dict | None = None, *, seed: int | None = 0):
        self.config = {**NOISE_SAMPLER_SCHEMA_DEFAULTS, **(config or {})}
        self.device = torch.device("cpu")
        self.logger = MagicMock()
        self.global_step = 0
        self.max_train_steps = 12
        self.components = {}
        if seed is not None:
            self.config["seed"] = seed
        self._setup_noise_sampler()

    def _setup_family(self) -> None:
        pass

    def sample_timesteps(self, batch_size, latents=None):
        return torch.rand(batch_size) * 1000.0

    def add_noise(self, latents, noise, timesteps):
        s = (timesteps.float() / 1000.0).reshape(-1, *([1] * (latents.dim() - 1)))
        return (1 - s) * latents + s * noise

    def compute_loss_weight(self, timesteps):
        return None

    def _get_primary_model(self):
        return None


def _band(objective="fixed_target", table=None, **config):
    return _Stub({"noise_sampler": "band_table", "band_table_objective": objective, "band_table": table, **config})


# ── Off ──────────────────────────────────────────────────────────────────────


def test_off_is_the_same_call_and_the_same_random_stream():
    stub = _Stub()
    assert stub.noise_sampler is None
    latents = torch.zeros(4, 4, 8, 8)
    torch.manual_seed(3)
    expected = [stub.sample_timesteps(4, latents) for _ in range(64)]
    after_expected = torch.get_rng_state()
    calls = []
    real = stub.sample_timesteps
    stub.sample_timesteps = lambda n, lat=None: calls.append((n, lat)) or real(n, lat)
    torch.manual_seed(3)
    got = [stub.draw_training_timesteps(4, latents, latents) for _ in range(64)]
    assert all(draw is None for _, draw in got)
    assert all(torch.equal(a, b) for a, (b, _) in zip(expected, got))
    assert torch.equal(after_expected, torch.get_rng_state())
    assert calls == [(4, latents)] * 64


def test_off_builds_no_sampler_and_writes_no_state_file(tmp_path):
    stub = _Stub()
    assert stub.noise_sampler is None
    assert "noise_sampler_state" not in checkpoint_components(stub)
    batch: dict = {}
    stub.make_training_noise = torch.ones_like
    stub.prepare_latents_for_training = lambda x: x
    stub.prepare_noise_for_training = lambda x: x
    stub.forward_pass = lambda noisy, t, emb, b: noisy
    step = stub.forward_loss_step(torch.zeros(2, 4, 8, 8), None, batch, 1)
    assert step.draw is None
    assert "noise_draw" not in batch
    assert stub.noise_sampler_step_log() == {}
    manager = CheckpointManager(str(tmp_path))
    path = manager.save_checkpoint(step=1, components=checkpoint_components(stub), config=stub.config)
    assert not os.path.exists(os.path.join(path, "noise_sampler_state.pt"))


# ── On ───────────────────────────────────────────────────────────────────────


def test_on_never_calls_the_familys_own_draw():
    stub = _Stub({"noise_sampler": "two_phase"})

    def refuse(*_args, **_kwargs):
        raise AssertionError("the family's own draw ran")

    stub.sample_timesteps = refuse
    latents = torch.zeros(4, 4, 8, 8)
    timesteps, draw = stub.draw_training_timesteps(4, latents, latents)
    assert isinstance(draw, NoiseDraw)
    assert torch.allclose(timesteps / 1000.0, draw.fractions, atol=1e-4)


def _setup_shell(definition_id: str, config: dict):
    return job_trainer(definition_id, config, steps=10, noise_path=False)


def test_setup_refuses_only_what_the_config_decides_and_builds_no_clock():
    def no_clock(*_args, **_kwargs):
        raise AssertionError("setup measured a clock")

    with patch.object(noise_clock.NoiseClock, "measure", no_clock):
        trainer = _setup_shell("sdxl_base_1.0", {"noise_sampler": "band_table", "band_table_objective": "fixed_target"})
        assert trainer.noise_sampler is not None
        assert getattr(trainer, "scheduler", None) is None
        with pytest.raises(ValueError, match="computes its own step loss and does not apply the importance weight"):
            _setup_shell("hidream_o1_image", {"noise_sampler": "band_table", "band_table_objective": "fixed_target"})
        with pytest.raises(ValueError, match="floor"):
            _setup_shell("sdxl_base_1.0", {"noise_sampler": "band_table", "band_table": [0.005] + [0.995 / 7] * 7})


def test_the_clock_is_measured_after_the_noise_path_once_per_latent_shape():
    stub = _Stub({"noise_sampler": "two_phase"})
    real = noise_clock.NoiseClock.measure
    calls = []

    def counted(trainer, like):
        calls.append(None if like is None else tuple(like.shape))
        return real(trainer, like)

    with patch.object(noise_clock.NoiseClock, "measure", staticmethod(counted)):
        small, large = torch.zeros(2, 4, 8, 8), torch.zeros(2, 4, 16, 16)
        stub.draw_training_timesteps(2, small, small)
        stub.draw_training_timesteps(2, small, small)
        assert len(calls) == 1
        PipelineLoadingMixin._init_noise_path(stub, None)
        stub.draw_training_timesteps(2, large, large)
        assert len(calls) == 2


class _SizeShifted(_Stub):
    """A clock that depends on the latent's width, as a resolution shift inside add_noise would."""

    family_name = "size_shifted"

    def add_noise(self, latents, noise, timesteps):
        x = timesteps.float() / 1000.0
        shift = latents.shape[-1] / 8.0
        s = (shift * x / (1 + (shift - 1) * x)).reshape(-1, *([1] * (latents.dim() - 1)))
        return (1 - s) * latents + s * noise


@pytest.mark.parametrize(("family", "measured"), [(_Stub, 1), (_SizeShifted, 2)])
def test_an_aspect_bucket_reuses_the_clock_only_when_its_fractions_are_the_same(family, measured):
    stub = family({"noise_sampler": "two_phase"})
    real = noise_clock.NoiseClock.measure
    calls = []

    def counted(trainer, like):
        calls.append(tuple(like.shape))
        return real(trainer, like)

    with patch.object(noise_clock.NoiseClock, "measure", staticmethod(counted)):
        small, wide = torch.zeros(2, 4, 8, 8), torch.zeros(2, 4, 8, 16)
        clock = stub.noise_clock_for(small)
        assert (stub.noise_clock_for(wide) is clock) is (measured == 1)
        assert stub.noise_clock_for(wide) is stub.noise_clock_for(wide)
    assert len(calls) == measured


class _Folded(_Stub):
    family_name = "folded"

    def add_noise(self, latents, noise, timesteps):
        x = timesteps.float() / 1000.0
        s = (torch.where(x < 0.5, x, 1.0 - x) * 2).reshape(-1, *([1] * (latents.dim() - 1)))
        return (1 - s) * latents + s * noise


def test_a_clock_refusal_raises_at_the_first_draw_naming_family_and_shape():
    stub = _Folded({"noise_sampler": "two_phase"})
    latents = torch.zeros(2, 4, 8, 8)
    with pytest.raises(ValueError, match=r"folded family at latent shape \[2, 4, 8, 8\].*not monotone"):
        stub.draw_training_timesteps(2, latents, latents)


# ── The loss ─────────────────────────────────────────────────────────────────


def _draw_with(weight):
    return NoiseDraw(torch.zeros(2), torch.ones(2), weight, "band_table", "fixed_target", 0)


def test_the_weight_reaches_the_base_loss_per_item():
    stub = _band()
    pred = torch.zeros(2, 3)
    target = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    weight = torch.tensor([6.25, 0.14535])
    loss = PipelineBaseMixin._compute_step_loss(stub, pred, target, torch.zeros(2), {"noise_draw": _draw_with(weight)}, 2)
    expected = (torch.tensor([1.0, 4.0]) * weight).mean() / 2
    assert torch.allclose(loss, expected)
    stub.compute_loss_weight = lambda timesteps: torch.tensor([2.0, 3.0])
    loss = PipelineBaseMixin._compute_step_loss(stub, pred, target, torch.zeros(2), {"noise_draw": _draw_with(weight)}, 1)
    assert torch.allclose(loss, (torch.tensor([2.0, 12.0]) * weight).mean())


def test_reweighted_applies_no_weight():
    stub = _band("reweighted")
    latents = torch.zeros(2, 4, 8, 8)
    _, draw = stub.draw_training_timesteps(2, latents, latents)
    assert draw.weight is None
    pred, target = torch.zeros(2, 3), torch.tensor([[1.0] * 3, [2.0] * 3])
    loss = PipelineBaseMixin._compute_step_loss(stub, pred, target, torch.zeros(2), {"noise_draw": draw}, 1)
    assert torch.allclose(loss, torch.nn.functional.mse_loss(pred, target))


# ── The training loop ────────────────────────────────────────────────────────


class _LoopStub(_Stub):
    """Runs the real ``train()`` with every side effect stubbed (as tests/engine/test_nan_window_skip.py)."""

    def __init__(self, tmp_path, config, *, steps=2, grad_accum=1):
        super().__init__({**config, "max_train_steps": steps, "gradient_accumulation_steps": grad_accum,
                          "train_batch_size": 1, "cache_latents": False, "save_every_n_steps": 0,
                          "sample_before_training": False, "noise_offset": 0.0})
        self.inventory = [{"id": 0}]
        self.autocast_dtype = torch.float32
        self.use_amp = False
        self.scaler = MagicMock()
        self.scaler.is_enabled.return_value = False
        self._model = torch.nn.Linear(4, 4)
        self.optimizer = torch.optim.SGD(self._model.parameters(), lr=0.0)
        self.lr_scheduler = None
        self.ema_handler = None
        self.sampler = None
        self._log_writer = None
        self._aug_h_flip = self._aug_v_flip = False
        self.checkpoint_manager = MagicMock()
        self.checkpoint_manager.output_dir = str(tmp_path)
        self.logger_component = MagicMock()
        self.logger_component.last_step_time = time.time()
        self.latent_manager = MagicMock()
        self.latent_manager.encode_and_cache_batch.return_value = torch.zeros(1, 4)
        self.driver = MagicMock()
        self.hook_versions: list[int | None] = []
        self.driver.on_optimizer_step.side_effect = lambda step: self.hook_versions.append(
            self.noise_sampler.active_policy.version
        )

    def _get_primary_model(self):
        return self._model

    def _iter_training_batches(self, batch_size):
        while True:
            yield [{"id": 0}]

    def _get_batch(self, batch_items, decode_pixels=True):
        return {"images": torch.zeros(1, 3, 8, 8), "ids": [0], "paths": ["x.png"], "captions": ["a"]}

    def _load_control_latents(self, batch):
        pass

    def _attach_conditioning(self, batch, latents):
        pass

    def encode_text(self, captions, dtype, batch=None):
        return None

    def prepare_latents_for_training(self, latents):
        return latents

    def prepare_noise_for_training(self, noise):
        return noise

    def forward_pass(self, noisy_input, timesteps, text_emb, batch):
        return self._model(noisy_input)

    def get_te_cache(self):
        return None

    def _maybe_validate(self, step, max_steps):
        pass


def _train(trainer):
    with patch("app.core.db.DatabaseEngine.get_instance", side_effect=RuntimeError("no db in test")):
        asyncio.run(trainer.train())


def test_the_policy_latches_before_the_driver_hook(tmp_path):
    trainer = _LoopStub(tmp_path, {"noise_sampler": "band_table"}, steps=2)
    trainer.noise_sampler.set_policy(BandPolicy(5, tuple(SKEWED)))
    _train(trainer)
    assert trainer.hook_versions == [5, 5]


def test_the_labels_reach_the_step_log(tmp_path):
    trainer = _LoopStub(tmp_path, {"noise_sampler": "band_table", "band_table_objective": "fixed_target"}, steps=2)
    trainer.noise_sampler.set_policy(BandPolicy(5, tuple(SKEWED)))
    _train(trainer)
    extras = [call.kwargs["extra"] for call in trainer.logger_component.log_step.call_args_list]
    assert extras[0]["noise_sampler"] == "band_table"
    assert extras[0]["noise_sampler_objective"] == "fixed_target"
    assert extras[0]["noise_policy_version"] == 0
    assert extras[1]["noise_policy_version"] == 5
    assert all(type(e["noise_policy_version"]) is int for e in extras)


# ── Checkpoint state ─────────────────────────────────────────────────────────


def _run_steps(stub, steps, grad_accum, out):
    latents = torch.zeros(1, 4, 8, 8)
    for step in steps:
        stub.global_step = step
        for _ in range(grad_accum):
            out.append(stub.draw_training_timesteps(1, latents, latents)[0])
        if step == 2:
            stub.noise_sampler.set_policy(BandPolicy(1, tuple(SKEWED)))
        stub._latch_noise_policy(step)


def test_checkpoint_state_a_resumed_run_draws_what_the_unbroken_run_draws(tmp_path):
    config = {"noise_sampler": "band_table", "band_table_objective": "fixed_target"}
    unbroken: list = []
    _run_steps(_band(**config), range(12), 4, unbroken)

    first = _band(**config)
    resumed: list = []
    _run_steps(first, range(6), 4, resumed)
    first.noise_sampler.set_policy(BandPolicy(9, tuple([0.125] * 8)))
    torch.save(checkpoint_components(first)["noise_sampler_state"].state_dict(),
               tmp_path / "noise_sampler_state.pt")
    second = _Stub({**config, "noise_sampler": "band_table"}, seed=123)
    second._resume_noise_sampler(str(tmp_path))
    assert second.noise_sampler.active_policy.version == 1
    assert second.noise_sampler.pending_policy.version == 9
    second.noise_sampler.set_policy(first.noise_sampler.active_policy)  # the unbroken run set none
    _run_steps(second, range(6, 12), 4, resumed)
    assert all(torch.equal(a, b) for a, b in zip(unbroken, resumed))
    assert len(resumed) == len(unbroken) == 48


def test_a_state_from_other_sampler_settings_is_ignored_with_a_warning(tmp_path):
    saved = _band(table=SKEWED)
    torch.save(saved.noise_sampler.state_dict(), tmp_path / "noise_sampler_state.pt")
    other = _band()
    before = other.noise_sampler.generator.get_state()
    other._resume_noise_sampler(str(tmp_path))
    names = [c.args[0] for c in other.logger.warning.call_args_list]
    assert names == ["noise_sampler_state_mismatch_on_resume"]
    assert torch.equal(before, other.noise_sampler.generator.get_state())
    missing = _band()
    missing._resume_noise_sampler(str(tmp_path / "nowhere"))
    assert [c.args[0] for c in missing.logger.warning.call_args_list] == ["noise_sampler_state_missing_on_resume"]
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "noise_sampler_state.pt").write_bytes(b"not a torch file")
    bad = _band()
    bad._resume_noise_sampler(str(tmp_path / "bad"))
    assert [c.args[0] for c in bad.logger.warning.call_args_list] == ["noise_sampler_state_unreadable_on_resume"]


@pytest.mark.parametrize("where", ["nowhere", "bad", "other"])
def test_a_noise_sampler_state_that_cannot_be_restored_is_said_in_the_job_log(tmp_path, where):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "noise_sampler_state.pt").write_bytes(b"not a torch file")
    (tmp_path / "other").mkdir()
    torch.save(_band(table=SKEWED).noise_sampler.state_dict(), tmp_path / "other" / "noise_sampler_state.pt")
    stub = _band()
    stub._log_writer = MagicMock()
    stub._resume_noise_sampler(str(tmp_path / where))
    (message,) = [c.args[0] for c in stub._log_writer.log.call_args_list]
    assert "noise sampler" in message and "starts afresh" in message


# ── SophiaH's Hessian passes ─────────────────────────────────────────────────


class _HessianStub(_Stub):
    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.weight.grad = torch.zeros(1)
        self.optimizer = MagicMock(hessian_period=1, hessian_num_samples=2, hessian_distribution="gaussian",
                                   param_groups=[{"params": [self.weight]}])
        self.scaler = MagicMock()
        self.scaler.is_enabled.return_value = False
        self.autocast_dtype = torch.float32
        self.use_amp = False
        self.seen: list[torch.Tensor] = []
        self.make_training_noise = torch.ones_like
        self.prepare_latents_for_training = lambda x: x
        self.prepare_noise_for_training = lambda x: x

    def forward_pass(self, noisy, timesteps, emb, batch):
        self.seen.append(timesteps.clone())
        return noisy * self.weight


def test_sophia_h_hessian_passes_see_the_windows_own_draw_and_leave_the_stream():
    latents = torch.zeros(2, 4, 8, 8)
    unbroken = _HessianStub({"noise_sampler": "two_phase"})
    unbroken.forward_loss_step(latents, None, {}, 1)
    unbroken.forward_loss_step(latents, None, {}, 1)

    stub = _HessianStub({"noise_sampler": "two_phase"})
    stub.forward_loss_step(latents, None, {}, 1)
    window = stub.seen[0]
    after_window = stub.noise_sampler.generator.get_state()
    assert stub._hessian_for_step(0, latents, None, {}, 1) is not None
    passes = stub.seen[1:]
    assert len(passes) == 4  # two samples, a pair each
    assert all(torch.equal(t, window) for t in passes)
    assert torch.equal(stub.noise_sampler.generator.get_state(), after_window)
    stub.forward_loss_step(latents, None, {}, 1)
    assert torch.equal(stub.seen[-1], unbroken.seen[-1])
    assert torch.equal(stub.noise_sampler.generator.get_state(), unbroken.noise_sampler.generator.get_state())


# ── A whole-step clock ───────────────────────────────────────────────────────


_STEP_FRACTIONS = [0.0, 0.04, 0.23, 0.27, 0.6, 1.0]
# Each step's rounding cell, the fractions nearer it than any other step: uneven widths, and every
# inner one but the last holds a band edge (0.1, 0.2, 0.3 and 0.4, 0.5 to 0.7).
_STEP_CELLS = [(0.0, 0.02), (0.02, 0.135), (0.135, 0.25), (0.25, 0.435), (0.435, 0.8), (0.8, 1.0)]


class _Steps(_Stub):
    """A whole-step clock, steps 0 to 5, at the unevenly spaced fractions of ``_STEP_FRACTIONS``."""

    family_name = "steps"
    validation_timestep_domain = (0.0, 5.0)
    discrete_timesteps = True

    def add_noise(self, latents, noise, timesteps):
        s = torch.tensor(_STEP_FRACTIONS, dtype=torch.float64)[timesteps.long()]
        s = s.float().reshape(-1, *([1] * (latents.dim() - 1)))
        return (1 - s) * latents + s * noise


def _cell_mass(band_masses, lo, hi):
    """The mass of ten equal bands on ``[lo, hi)``, a band partly inside counting by its share."""
    return sum(m * max(0.0, min(hi, (b + 1) / 10) - max(lo, b / 10)) * 10 for b, m in enumerate(band_masses))


def test_a_discrete_step_weighs_its_whole_rounding_cell():
    target = [0.05, 0.15] + [0.1] * 8
    stub = _Steps({"noise_sampler": "band_table", "band_table_objective": "fixed_target", "band_table": target,
                   "validation_timestep_bands": 10})
    stub.noise_sampler.set_policy(BandPolicy(1, (0.3, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1)))
    stub._latch_noise_policy(0)
    sampler = stub.noise_sampler
    q = sampler._target.cell_mass.tolist()
    p = sampler.density(0.0).cell_mass.tolist()
    real = sampler.draw

    def at(fraction):
        def draw(n, device, *, progress, where):
            honest = real(n, device, progress=progress, where=where)
            return NoiseDraw(torch.full((n,), fraction), honest.density, honest.weight, honest.sampler,
                             honest.objective, honest.policy_version)
        return draw

    latents = torch.zeros(1, 4, 8, 8)
    for step, (fraction, (lo, hi)) in enumerate(zip(_STEP_FRACTIONS, _STEP_CELLS, strict=True)):
        sampler.draw = at(fraction)
        timesteps, draw = stub.draw_training_timesteps(1, latents, latents)
        assert int(timesteps[0]) == step
        # Drawn with the policy's mass over the whole cell; meant with the target's over it.
        expected = _cell_mass(q, lo, hi) / _cell_mass(p, lo, hi)
        assert float(draw.weight[0]) == pytest.approx(expected, rel=1e-5), step
    # The band at the step's own fraction alone gives another weight: step 1 sits in band 0.
    assert _cell_mass(q, 0.02, 0.135) / _cell_mass(p, 0.02, 0.135) != pytest.approx(q[0] / p[0])


def test_two_experts_are_not_routed_on_a_discrete_clock():
    stub = _Steps({"noise_sampler": "two_phase"})
    stub.expert_router = MagicMock()
    latents = torch.zeros(1, 4, 8, 8)
    with pytest.raises(ValueError, match="cannot route the .+ two experts on a clock of whole steps"):
        stub.draw_training_timesteps(1, latents, latents)
    stub.expert_router.range_for_batch.assert_not_called()


# ── training_state.json ──────────────────────────────────────────────────────


def _state_bytes(tmp_path, name, config) -> tuple[bytes, int]:
    manager = CheckpointManager(str(tmp_path / name))
    with patch("app.engine.components.checkpoints.time.time", return_value=1234.5):
        path = manager.save_checkpoint(step=3, components={}, config=config, elapsed_time=7.0)
    with open(os.path.join(path, "checkpoint_manifest.json"), encoding="utf-8") as f:
        size = json.load(f)["files"]["training_state.json"]
    with open(os.path.join(path, "training_state.json"), "rb") as f:
        return f.read(), size


def test_off_training_state_json_is_byte_identical_to_a_config_without_the_keys(tmp_path):
    a = {"lora_name": "x", "learning_rate": 1e-4, "seed": 1}
    b = {**a, **NOISE_SAMPLER_SCHEMA_DEFAULTS, "noise_sampler": "off"}
    c = {**b, "two_phase_warm_fraction": 0.5, "band_table": [0.125] * 8}
    files = [_state_bytes(tmp_path, name, config) for name, config in (("a", a), ("b", b), ("c", c))]
    assert files[0] == files[1] == files[2]
    assert b"noise_sampler" not in files[0][0]


def test_on_training_state_json_keeps_every_sampler_key(tmp_path):
    config = {"lora_name": "x", **NOISE_SAMPLER_SCHEMA_DEFAULTS, "noise_sampler": "two_phase"}
    data, _ = _state_bytes(tmp_path, "on", config)
    written = json.loads(data)["config"]
    for key in NOISE_SAMPLER_KEYS:
        assert key in written and written[key] == config[key], key


def test_a_resume_from_an_off_checkpoint_reads_the_sampler_as_off(tmp_path):
    config = {"lora_name": "x", **NOISE_SAMPLER_SCHEMA_DEFAULTS, "noise_sampler": "off", "band_table": SKEWED}
    manager = CheckpointManager(str(tmp_path))
    path = manager.save_checkpoint(step=3, components={}, config=config)
    state = CheckpointManager(str(tmp_path)).load_checkpoint(path)
    assert noise_sampler_name(state.config) == "off"
    assert make_noise_sampler(state.config, band_count=8, seed=0) is None
    assert noise_sampler_labels(state.config) == {}


def test_the_labels_name_the_sampler_and_its_objective():
    assert noise_sampler_labels({"noise_sampler": "off"}) == {}
    assert noise_sampler_labels({"noise_sampler": "two_phase"}) == {
        "ss_noise_sampler": "two_phase", "ss_noise_sampler_objective": "reweighted",
    }
    assert noise_sampler_labels({"noise_sampler": "band_table", "band_table_objective": "fixed_target"}) == {
        "ss_noise_sampler": "band_table", "ss_noise_sampler_objective": "fixed_target",
    }


# ── Who applies the importance weight ────────────────────────────────────────


class _OwnLossThatHandsOn(_Stub):
    """Overrides the step loss and calls the shared one, but declares nothing."""

    def _compute_step_loss(self, pred, target, timesteps, batch, grad_accum):
        return super()._compute_step_loss(pred, target, timesteps, batch, grad_accum)


class _DeclaredOwnLoss(_OwnLossThatHandsOn):
    applies_noise_weight = True


def test_an_override_of_the_step_loss_that_declares_nothing_is_refused_fixed_target():
    with pytest.raises(ValueError, match="does not apply the importance weight"):
        _OwnLossThatHandsOn({"noise_sampler": "band_table", "band_table_objective": "fixed_target"})
    assert _OwnLossThatHandsOn({"noise_sampler": "band_table"}).noise_sampler is not None  # reweighted
    assert _DeclaredOwnLoss({"noise_sampler": "band_table", "band_table_objective": "fixed_target"}).noise_sampler


@pytest.mark.parametrize(("module", "applies"), [
    ("kandinsky5", True), ("wan22_ti2v_5b", True), ("hidream_o1", False), ("ltx2", False), ("minimax_h3", False),
])
def test_each_family_that_overrides_the_step_loss_declares_whether_it_applies_the_weight(module, applies):
    import importlib
    import inspect

    from app.engine.core.pipeline.pipeline_base import applies_noise_weight

    trainer_module = importlib.import_module(f"app.engine.models.families.{module}.trainer")
    (cls,) = [c for _, c in inspect.getmembers(trainer_module, inspect.isclass)
              if c.__module__ == trainer_module.__name__ and "_compute_step_loss" in c.__dict__]
    assert "applies_noise_weight" in cls.__dict__
    assert applies_noise_weight(cls) is applies


def test_the_shared_loss_applies_the_weight_without_a_declaration():
    from app.engine.core.pipeline.pipeline_base import applies_noise_weight

    assert applies_noise_weight(_Stub) is True


def test_checkpoint_state_the_sampler_is_saved_beside_a_family_that_overrides_its_components():
    trainer = _setup_shell("hidream_o1_image", {"noise_sampler": "two_phase"})
    trainer._get_primary_model = lambda: None
    assert "noise_sampler_state" not in trainer._build_trainable_components()
    saved = checkpoint_components(trainer)
    assert saved["noise_sampler_state"] is trainer.noise_sampler
    assert set(saved) == {"unet", "noise_sampler_state"}


def test_hidream_draws_its_fallback_sigma_through_the_shared_seam():
    trainer = _setup_shell("hidream_o1_image", {"noise_sampler": "two_phase"})

    class Drawn(Exception):
        pass

    def seam(batch_size, latents, prepared_latents=None):
        raise Drawn(batch_size)

    def own(*_args, **_kwargs):
        raise AssertionError("the family's own draw ran outside the seam")

    trainer.draw_training_timesteps = seam
    trainer.sample_timesteps = own
    trainer.driver.get_primary_model = lambda: None
    with pytest.raises(Drawn):
        trainer.forward_pass(None, None, None, {"images": torch.zeros(2, 3, 32, 32), "captions": ["a", "b"]})


def test_sdxl_shows_the_noise_sampler_fields_and_still_hides_the_flow_fields():
    from app.engine.core.archetypes import FLOW_TIMESTEP_FIELDS, build_field_visibility, resolve_capabilities

    caps = resolve_capabilities(registry.get_definition("sdxl_base_1.0"))["capabilities"]
    visibility = build_field_visibility(caps)
    assert not set(NOISE_SAMPLER_KEYS) & set(FLOW_TIMESTEP_FIELDS)
    for key in NOISE_SAMPLER_KEYS:
        assert visibility.get(key, {"supported": True})["supported"] is True, key
    assert FLOW_TIMESTEP_FIELDS
    for key in FLOW_TIMESTEP_FIELDS:
        assert visibility[key]["supported"] is False, key
