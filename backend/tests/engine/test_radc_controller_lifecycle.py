"""The RADC controller in the real training loop: opt-in, observed per micro-batch that ran
backward, decided after each validation pass, its table set between optimizer steps, and a
decision that cannot be stored is a warning, never a stop."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.engine.components.checkpoints import next_step_of
from app.engine.components.radc_controller import log as decision_log
from app.engine.components.radc_controller.estimate import STALE
from app.engine.core.pipeline import validation_pass
from app.engine.core.pipeline.pipeline_train import PipelineTrainMixin
from tests.engine.radc_controller_support import count_host_reads, record_at
from tests.engine.test_noise_sampler_pipeline import _LoopStub, _Stub, _train

ON = {"noise_sampler": "band_table", "validation_enabled": True, "validation_every_n_steps": 1,
      "validation_noise_draws": 2, "radc_controller_enabled": True}


def improving(n, image, draw, band):
    return 1.0 - 0.01 * (band + 1) * n


class _RadcLoop(_LoopStub):
    """The loop stub with the real validation hook, a held-out pass of ``loss``, and the
    controller built as setup builds it."""

    validation_timestep_domain = (0.0, 1000.0)

    def __init__(self, tmp_path, config, *, steps=8, grad_accum=1, loss=improving, resume_from=None):
        super().__init__(tmp_path, config, steps=steps, grad_accum=grad_accum)
        self._validation_split = object()
        self._log_writer = MagicMock()
        self.loss = loss
        if resume_from is not None:
            # What the resume leaves before the controller is built: the checkpoint's step, the
            # first step it names, and the sampler's state.
            self.config["resume_from_checkpoint"] = str(resume_from)
            meta = json.loads((Path(resume_from) / "training_state.json").read_text(encoding="utf-8"))
            self.global_step = meta["global_step"]
            self._resume_next_step = next_step_of(meta, Path(resume_from).name)
            self._resume_noise_sampler(str(resume_from))
        self._configure_radc_controller()

    def _maybe_validate(self, step, max_steps):
        return PipelineTrainMixin._maybe_validate(self, step, max_steps)

    def _enter_validation_split(self):
        pass  # the split is a stand-in: there is no file to write


def _fake_pass(trainer, split, step):
    every = int(trainer.config["validation_every_n_steps"])
    return record_at(step, lambda image, draw, band: trainer.loss(step // every, image, draw, band))


def _run(trainer):
    with patch.object(validation_pass, "run_validation_pass", _fake_pass):
        _train(trainer)


def _decisions(tmp_path):
    lines, skipped = decision_log.read_decisions(str(tmp_path))
    assert skipped == 0
    return [line for line in lines if "action" in line]


def _warnings(trainer):
    return [c.args[0] for c in trainer._log_writer.warning.call_args_list]


def test_a_failed_decision_log_warns_and_the_policy_is_still_set(tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(decision_log, "open", refuse, raising=False)
    trainer = _RadcLoop(tmp_path, ON, steps=8)
    set_versions = []
    real_set = trainer.noise_sampler.set_policy
    trainer.noise_sampler.set_policy = lambda policy: set_versions.append(policy.version) or real_set(policy)
    _run(trainer)
    failed = [w for w in _warnings(trainer) if "was not stored" in w]
    assert len(failed) == 8
    assert all("OSError" in w and "disk full" in w for w in failed)
    assert not os.path.exists(tmp_path / decision_log.LOG_NAME)
    assert set_versions and set_versions[-1] == trainer.radc_controller.policy.version
    assert trainer.noise_sampler.latest_policy == trainer.radc_controller.policy


def test_each_pass_stores_one_decision_and_logs_one_line(tmp_path):
    trainer = _RadcLoop(tmp_path, ON, steps=6)
    _run(trainer)
    decisions = _decisions(tmp_path)
    assert [d["step"] for d in decisions] == list(range(6))
    lines = [c.args[0] for c in trainer._log_writer.log.call_args_list if str(c.args[0]).startswith("RADC controller:")]
    assert len(lines) == 6
    assert "apply" in [d["action"] for d in decisions]


def test_a_gap_in_validation_holds_in_the_loop(tmp_path):
    trainer = _RadcLoop(tmp_path, ON, steps=6)
    real = validation_pass.is_due
    with patch.object(validation_pass, "is_due", lambda step, every, max_steps: step not in (1, 2)
                      and real(step, every, max_steps)):
        _run(trainer)
    decisions = _decisions(tmp_path)
    assert [d["step"] for d in decisions] == [0, 3, 4, 5]
    assert decisions[2]["action"] == "hold" and decisions[2]["reasons"] == [STALE]


def test_the_policy_changes_only_between_optimizer_steps(tmp_path):
    trainer = _RadcLoop(tmp_path, ON, steps=8, grad_accum=4)
    sampler = trainer.noise_sampler
    seen = []
    real_draw = sampler.draw

    def recording(n, device, *, progress, where):
        seen.append((trainer.global_step, sampler.active_policy.version))
        return real_draw(n, device, progress=progress, where=where)

    sampler.draw = recording
    _run(trainer)
    by_step: dict[int, set[int]] = {}
    for step, version in seen:
        by_step.setdefault(step, set()).add(version)
    assert len(seen) == 8 * 4
    assert all(len(versions) == 1 for versions in by_step.values()), by_step
    assert len({v for versions in by_step.values() for v in versions}) > 1, "no table changed: vacuous"


def apply_then_worse(n, image, draw, band):
    """Every band improves to 1.0 at pass 2 (the controller applies a trial there), then every
    band is far worse at pass 3 (it reverts there)."""
    return 1.0 + (2 - n) * 0.02 * (band + 1) if n <= 2 else 1.4


def record_draw_versions(trainer):
    """``(step, active version)`` of every draw the sampler makes."""
    sampler, seen = trainer.noise_sampler, []
    real_draw = sampler.draw

    def recording(n, device, *, progress, where):
        seen.append((trainer.global_step, sampler.active_policy.version))
        return real_draw(n, device, progress=progress, where=where)

    sampler.draw = recording
    return seen


def test_the_step_after_a_pass_draws_under_that_pass_s_decision(tmp_path):
    trainer = _RadcLoop(tmp_path, ON, steps=6, loss=apply_then_worse)
    seen = record_draw_versions(trainer)
    _run(trainer)
    decisions = _decisions(tmp_path)
    assert [d["action"] for d in decisions[2:4]] == ["apply", "revert"], decisions
    accepted = trainer.radc_controller.get_state()["accepted"][-1]["probabilities"]
    assert trainer.noise_sampler.active_policy.probabilities == tuple(accepted)
    by_step = dict(seen)
    for decision in decisions:
        if decision["step"] + 1 in by_step:
            assert by_step[decision["step"] + 1] == decision["version"], (decision, seen)


def test_the_loop_adds_no_device_read_per_micro_batch(tmp_path):
    trainer = _RadcLoop(tmp_path, ON, steps=3, grad_accum=4)
    reads = []
    real = trainer.radc_observer.observe

    def counted(*args, **kwargs):
        with count_host_reads() as counter:
            real(*args, **kwargs)
        reads.append(counter.count)

    trainer.radc_observer.observe = counted
    _run(trainer)
    assert reads == [0] * 12


def test_a_nan_micro_batch_is_not_observed(tmp_path):
    trainer = _RadcLoop(tmp_path, {**ON, "validation_every_n_steps": 100}, steps=3, grad_accum=4)
    calls = {"n": 0}
    real_forward = trainer.forward_pass

    def sometimes_nan(noisy_input, timesteps, text_emb, batch):
        calls["n"] += 1
        out = real_forward(noisy_input, timesteps, text_emb, batch)
        return out * float("nan") if calls["n"] in (2, 7) else out

    trainer.forward_pass = sometimes_nan
    observed = []
    real_observe = trainer.radc_observer.observe
    trainer.radc_observer.observe = lambda *a, **k: observed.append(1) or real_observe(*a, **k)
    flushes = []
    real_after = trainer._radc_after_validation

    def after(record):
        flushes.append(trainer.radc_observer.snapshot())
        real_after(record)

    trainer._radc_after_validation = after
    _run(trainer)
    assert len(observed) == 12 - 2
    counted = sum(sum(row["count"]) for f in flushes for row in f["buckets"].values())
    assert counted == 12 - 2


def test_controller_off_changes_nothing(tmp_path):
    def run(config, out):
        torch.manual_seed(5)
        trainer = _RadcLoop(out, config, steps=4)
        draws = []
        real = trainer.draw_training_timesteps
        trainer.draw_training_timesteps = lambda *a, **k: draws.append(real(*a, **k)) or draws[-1]
        _run(trainer)
        return trainer, [t for t, _ in draws], torch.get_rng_state(), trainer.noise_sampler.generator.get_state()

    (tmp_path / "without").mkdir()
    (tmp_path / "off").mkdir()
    base = {k: v for k, v in ON.items() if k != "radc_controller_enabled"}
    without, draws_a, rng_a, gen_a = run(base, tmp_path / "without")
    off, draws_b, rng_b, gen_b = run({**base, "radc_controller_enabled": False}, tmp_path / "off")
    assert off.radc_observer is None and off.radc_controller is None
    assert off._radc_checkpoint_state() is None
    assert not os.path.exists(tmp_path / "off" / decision_log.LOG_NAME)
    assert all(torch.equal(a, b) for a, b in zip(draws_a, draws_b, strict=True))
    assert torch.equal(rng_a, rng_b) and torch.equal(gen_a, gen_b)


def test_enabled_without_validation_is_refused():
    with pytest.raises(ValueError, match="radc_controller_enabled needs validation_enabled"):
        _Stub({**ON, "validation_enabled": False})._configure_radc_controller()
    with pytest.raises(ValueError, match="radc_controller_enabled needs noise_sampler band_table"):
        _Stub({**ON, "noise_sampler": "two_phase"})._configure_radc_controller()
    with pytest.raises(ValueError, match="radc_controller_enabled needs noise_sampler band_table"):
        _Stub({**ON, "noise_sampler": "off"})._configure_radc_controller()


@pytest.mark.parametrize("draws", [None, 1])
def test_enabled_with_one_noise_draw_is_refused(draws):
    config = {**ON, "validation_noise_draws": draws}
    if draws is None:
        del config["validation_noise_draws"]  # the schema's default, 1
    with pytest.raises(ValueError, match="radc_controller_enabled needs validation_noise_draws of 2 or more"):
        _Stub(config)._configure_radc_controller()


def test_the_setting_is_offered_wherever_the_band_table_is():
    from app.engine.core.archetypes import FLOW_TIMESTEP_FIELDS, build_field_visibility, resolve_capabilities
    from app.engine.models.registry import registry

    registry.initialize()
    assert "radc_controller_enabled" not in FLOW_TIMESTEP_FIELDS
    assert "radc_start" in FLOW_TIMESTEP_FIELDS  # the timestep curriculum's own fields stay gated
    caps = resolve_capabilities(registry.get_definition("sdxl_base_1.0"))["capabilities"]
    visibility = build_field_visibility(caps)
    assert visibility.get("radc_controller_enabled", {"supported": True})["supported"] is True
    assert visibility.get("band_table", {"supported": True})["supported"] is True


def test_the_sampler_floor_is_the_controllers_floor_in_setup():
    stub = _Stub({**ON, "validation_timestep_bands": 16})
    stub._configure_radc_controller()
    assert stub.radc_controller.limits.floor(16) == pytest.approx(0.01)
    assert stub.radc_controller.base == tuple([1.0 / 16] * 16)
