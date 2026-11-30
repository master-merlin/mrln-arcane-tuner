"""A resume brings back the scaler's and the EMA's state exactly, and a bf16 run steps on after it.

Every save and load goes through the real ``CheckpointManager``; the bf16 run resumes through the
trainer's real ``_resume_if_needed``. All of it runs on the CPU.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from app.engine.components import signal_manager
from app.engine.components.checkpoints import CheckpointManager
from app.engine.components.radc_controller.log import read_decisions
from app.engine.core.pipeline import pipeline_train
from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.ema import EMAHandler
from tests.engine import test_radc_controller_lifecycle as lifecycle
from tests.engine.radc_controller_support import flush_of, record_at
from tests.engine.families.wan22.test_wan22_router_resume import (
    CPU,
    HIGH,
    WAN22,
    expert_params,
    make_training_trainer,
    resume,
    save_training,
    weights,
)


def _tiny_lora(fill: float = 0.5) -> Any:
    torch.manual_seed(0)
    model = get_peft_model(nn.Sequential(nn.Linear(4, 4)), LoraConfig(r=2, lora_alpha=2, target_modules=["0"]))
    with torch.no_grad():
        model.base_model.model[0].lora_B["default"].weight.fill_(fill)
    return model


def _trainable(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]


# ── The GradScaler ──


def test_a_grad_scalers_state_comes_back_exactly(tmp_path):
    """An enabled scaler that backed off once and then grew its tracker: the load gives back
    that scale and that tracker, not a fresh scaler's."""
    model = _tiny_lora()
    params = [p for _, p in _trainable(model)]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**10, growth_interval=1000)
    assert scaler.is_enabled()
    for step in range(4):
        scaler.scale(model(torch.ones(2, 4)).pow(2).mean()).backward()
        if step == 0:
            params[0].grad.fill_(float("inf"))  # an overflow: the step is skipped and the scale backs off
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    saved = scaler.state_dict()
    assert saved["scale"] == 2.0**9 and saved["_growth_tracker"] == 3
    default = torch.amp.GradScaler("cpu").state_dict()
    assert saved["scale"] != default["scale"] and saved["_growth_tracker"] != default["_growth_tracker"]

    manager = CheckpointManager(str(tmp_path / "run"))
    folder = manager.save_checkpoint(
        step=4, components={"unet": model}, optimizer=optimizer, scaler=scaler, config={"lora_name": "t"}
    )
    fresh = torch.amp.GradScaler("cpu")
    state = manager.load_checkpoint(folder, scaler=fresh)

    assert "scaler" in state.components_loaded
    assert fresh.state_dict() == saved


# ── A bf16 run ──


def _bf16(t: Any) -> None:
    t.driver.transformer_high.to(torch.bfloat16)


def _bf16_step(t: Any, step: int) -> None:
    t.global_step = step
    model = t.driver.get_primary_model()
    model(torch.ones(2, 4, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    t.optimizer.step()
    t.lr_scheduler.step()
    t.optimizer.zero_grad(set_to_none=True)
    t.driver.on_optimizer_step(step)


def test_a_bf16_run_resumes_and_steps(tmp_path):
    config = {"mixed_precision": "bf16"}
    first = make_training_trainer(
        WAN22, config, out=tmp_path / "run", device=CPU, expert_mode=HIGH, before_optimizer=_bf16
    )
    assert expert_params(first, HIGH) and all(p.dtype == torch.bfloat16 for p in expert_params(first, HIGH))
    first.max_train_steps = 100
    for step in range(3):
        _bf16_step(first, step)
    folder = save_training(first, 2)

    resumed = make_training_trainer(
        WAN22, config, out=tmp_path / "run", device=CPU, expert_mode=HIGH, before_optimizer=_bf16
    )
    assert resume(resumed, folder) == 3
    before = weights(resumed, HIGH)

    _bf16_step(resumed, 3)

    for now, then in zip(weights(resumed, HIGH), before):
        assert not torch.equal(now, then), "the step after the resume moved this bf16 weight"


# ── EMA ──


def _ema_source(kind: str, model: nn.Module) -> Any:
    """The handler's two bindings: a model, or the dual-expert trainers' prefixed name map."""
    if kind == "module":
        return model
    return {f"high.{name}": p for name, p in _trainable(model)}


def _ema_round_trip(tmp_path: Path, kind: str) -> tuple[EMAHandler, dict[str, torch.Tensor], EMAHandler, Any]:
    model = _tiny_lora()
    ema = EMAHandler(_ema_source(kind, model), decay=0.9)
    optimizer = torch.optim.AdamW([p for _, p in _trainable(model)], lr=1e-1)
    for _ in range(3):
        model(torch.ones(2, 4)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.step()
    saved = {name: shadow.clone() for name, shadow in ema.shadow.items()}
    live = dict(ema._named_parameters())
    assert saved and all(not torch.equal(saved[name], live[name].detach()) for name in saved), "shadows lag"

    manager = CheckpointManager(str(tmp_path / "run"))
    folder = manager.save_checkpoint(step=3, components={"unet": model}, ema_handler=ema, config={"lora_name": "t"})

    fresh = EMAHandler(_ema_source(kind, _tiny_lora()), decay=0.9)
    assert any(not torch.equal(fresh.shadow[name], saved[name]) for name in saved), "the load has work to do"
    state = manager.load_checkpoint(folder, ema_handler=fresh)
    return ema, saved, fresh, state


@pytest.mark.parametrize("kind", ["module", "named-params"])
def test_the_ema_shadow_comes_back_exactly(tmp_path, kind):
    _ema, saved, fresh, state = _ema_round_trip(tmp_path, kind)

    assert "ema" in state.components_loaded
    assert fresh.shadow.keys() == saved.keys()
    assert all(torch.equal(fresh.shadow[name], saved[name]) for name in saved)


@pytest.mark.parametrize("kind", ["module", "named-params"])
def test_the_ema_decay_comes_back(tmp_path, kind):
    """The step count does not: it paces a DEBUG log only, and the file holds shadows alone."""
    ema, _saved, fresh, _state = _ema_round_trip(tmp_path, kind)

    assert fresh.decay == ema.decay


def test_the_saved_ema_state_names_only_parameters():
    """Every reader of ``ema_shadow.pt`` takes each key for a parameter name."""
    model = _tiny_lora()
    ema = EMAHandler(model, decay=0.9)

    assert ema.state_dict().keys() == {name for name, _ in _trainable(model)}


@pytest.mark.parametrize("kind", ["module", "named-params"])
def test_a_resume_that_restores_every_shadow_warns_of_no_mismatch(tmp_path, kind, monkeypatch):
    """The shadow holds the trainable params only, so frozen base weights are not "missing"."""
    import app.engine.strategies.ema as ema_module

    warned: list[tuple[str, dict]] = []

    class _Logger:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, event, **kw):
            warned.append((event, kw))

    real = ema_module.logger
    monkeypatch.setattr(ema_module, "logger", _Logger())
    _ema_round_trip(tmp_path, kind)

    assert [event for event, _ in warned if event == "ema_shadow_key_mismatch"] == []


def test_a_resume_missing_a_trainable_shadow_still_warns(tmp_path, monkeypatch):
    import app.engine.strategies.ema as ema_module

    warned: list[str] = []

    class _Logger:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, event, **kw):
            warned.append(event)

    real = ema_module.logger
    monkeypatch.setattr(ema_module, "logger", _Logger())
    fresh = EMAHandler(_tiny_lora(), decay=0.9)
    one = next(iter(fresh.shadow))
    fresh.load_state_dict({one: fresh.shadow[one].clone()})

    assert warned == ["ema_shadow_key_mismatch"]


# ── The RADC controller ──


class _Clock:
    """A clock that advances 0.5 per read: every micro-batch's wall seconds are the same in every run."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.5
        return self.now


def _controlled(trainer):
    """The same clock, noise and weights in every run (the stub's learning rate is 0, so the
    weights a real resume loads are these)."""
    trainer._radc_clock = _Clock()
    trainer.make_training_noise = torch.ones_like
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=False)
    with torch.no_grad():
        model = trainer._get_primary_model()
        model.weight.copy_(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16)
        model.bias.fill_(0.1)
    return trainer


def _run_with_stop(trainer, stop_at):
    class _Signals:
        def handle_signals(self):
            return "soft_stop" if stop_at is not None and trainer.global_step == stop_at else None

    with patch.object(signal_manager, "TrainingSignalManager", return_value=_Signals()):
        lifecycle._run(trainer)


def _decision_lines(out):
    return [line for line in read_decisions(str(out))[0] if "action" in line]


def _without_segment(lines):
    """Each record without its segment: two starts' records compare equal by content."""
    return [{k: v for k, v in line.items() if k != "segment"} for line in lines]


RADC = {"validation_every_n_steps": 3}


def test_a_resumed_controller_decides_as_the_run_that_never_stopped(tmp_path):
    config = {**lifecycle.ON, **RADC}
    for name in ("unbroken", "first", "resumed"):
        (tmp_path / name).mkdir()
    unbroken = _controlled(lifecycle._RadcLoop(tmp_path / "unbroken", config, steps=20))
    _run_with_stop(unbroken, None)

    first = _controlled(lifecycle._RadcLoop(tmp_path / "first", config, steps=20))
    first.checkpoint_manager = CheckpointManager(str(tmp_path / "first"))
    # Steps 0 to 7 ran; the table applied at the pass of step 6 is an open trial, and step 7's
    # sums are an open interval.
    _run_with_stop(first, 8)
    stopped = first.radc_observer.snapshot()
    assert sum(sum(row["count"]) for row in stopped["buckets"].values()) == 1
    assert first.radc_controller.get_state()["trial"] is not None, "no open trial to continue: vacuous"
    folder = tmp_path / "first" / "checkpoint-000007"

    resumed = _controlled(lifecycle._RadcLoop(tmp_path / "resumed", config, steps=20, resume_from=folder,
                                              global_step=7))
    assert resumed.radc_observer.snapshot() == stopped
    assert resumed.radc_controller.get_state() == first.radc_controller.get_state()
    _run_with_stop(resumed, None)

    after = _without_segment([d for d in _decision_lines(tmp_path / "unbroken") if d["step"] > 7])
    tail = _without_segment(_decision_lines(tmp_path / "resumed"))
    assert len(tail) == len(after) == 5
    assert tail == after
    assert resumed.radc_controller.get_state() == unbroken.radc_controller.get_state()
    events = [line for line in read_decisions(str(tmp_path / "resumed"))[0] if "event" in line]
    assert events == [{"schema": 1, "event": "resume", "step": 7, "segment": resumed._segment}]


@pytest.mark.parametrize("stop_at, action", [(3, "apply"), (4, "revert")])
def test_a_resume_after_a_decision_draws_its_first_step_under_it(tmp_path, stop_at, action):
    """A stop right after the pass that applied (or reverted) a table: the resumed run's first
    step draws under that decision's table, as the unbroken run's does."""
    (tmp_path / "first").mkdir()
    (tmp_path / "resumed").mkdir()
    first = _controlled(lifecycle._RadcLoop(tmp_path / "first", lifecycle.ON, steps=6,
                                            loss=lifecycle.apply_then_worse))
    first.checkpoint_manager = CheckpointManager(str(tmp_path / "first"))
    _run_with_stop(first, stop_at)
    decision = _decision_lines(tmp_path / "first")[-1]
    assert (decision["step"], decision["action"]) == (stop_at - 1, action)
    folder = tmp_path / "first" / f"checkpoint-{stop_at - 1:06d}"
    resumed = _controlled(lifecycle._RadcLoop(tmp_path / "resumed", lifecycle.ON, steps=6,
                                              loss=lifecycle.apply_then_worse, resume_from=folder,
                                              global_step=stop_at - 1))
    seen = lifecycle.record_draw_versions(resumed)
    _run_with_stop(resumed, None)
    assert decision["version"] == first.radc_controller.policy.version
    assert seen[0] == (stop_at, decision["version"])


def _saved_controller(tmp_path):
    """A controller that applied a table (version 1), with its observer's open sums."""
    trainer = lifecycle._RadcLoop(tmp_path, lifecycle.ON, steps=1)
    controller, observer = trainer.radc_controller, trainer.radc_observer
    for n in range(3):
        controller.on_validation(record_at(n, lambda i, d, b, n=n: lifecycle.improving(n, i, d, b)),
                                 flush_of([1.0] * 8), n)
    assert controller.policy.version == 1
    return controller, observer


def _checkpoint(tmp_path, *, controller=None, sampler_policy=None):
    """A checkpoint folder with the controller's section and/or the sampler's state file."""
    folder = tmp_path / "checkpoint-000002"
    folder.mkdir()
    state: dict = {"global_step": 2, "config": {}}
    if controller is not None:
        state["radc_controller"] = {"controller": controller.get_state(),
                                    "observer": {"bands": 8, "buckets": {}, "outside": 0, "loss_kind": "mse"}}
    (folder / "training_state.json").write_text(json.dumps(state), encoding="utf-8")
    if sampler_policy is not None:
        donor = lifecycle._RadcLoop(tmp_path, {**lifecycle.ON, "radc_controller_enabled": False}, steps=1)
        donor.noise_sampler.set_policy(BandPolicy(*sampler_policy))
        donor.noise_sampler.begin_optimizer_step(3)
        torch.save(donor.noise_sampler.state_dict(), folder / "noise_sampler_state.pt")
    return folder


def _resume(tmp_path, folder, **config):
    (tmp_path / "out").mkdir(exist_ok=True)
    return lifecycle._RadcLoop(tmp_path / "out", {**lifecycle.ON, **config}, steps=4, resume_from=folder,
                               global_step=2)


def test_a_resume_whose_controller_and_sampler_disagree_stops_naming_both_versions(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    other = tuple([0.3] + [0.1] * 7)
    folder = _checkpoint(tmp_path,controller=controller, sampler_policy=(5, other))
    with pytest.raises(ValueError, match=r"RADC controller is at band table v1 and its noise sampler at band table v5"):
        _resume(tmp_path,folder)
    (tmp_path / "b").mkdir()
    same_version = _checkpoint(tmp_path / "b",controller=controller, sampler_policy=(1, other))
    with pytest.raises(ValueError, match=r"v1 and its noise sampler at band table v1"):
        _resume(tmp_path / "b",same_version)


def test_a_resume_whose_controller_and_sampler_agree_continues_both(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path,controller=controller,
                         sampler_policy=(1, controller.policy.probabilities))
    resumed = _resume(tmp_path,folder)
    assert resumed.radc_controller.get_state() == controller.get_state()
    assert resumed.noise_sampler.active_policy == controller.policy


def test_a_resume_with_only_the_controller_state_sets_its_table_on_the_sampler(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path,controller=controller)
    resumed = _resume(tmp_path,folder)
    assert resumed.radc_controller.policy == controller.policy
    assert resumed.noise_sampler.active_policy == controller.policy
    assert resumed.noise_sampler.pending_policy is None


def test_the_restored_policy_is_on_the_sampler_before_the_first_step(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path,controller=controller)
    resumed = _resume(tmp_path,folder)
    seen = []
    real_draw = resumed.noise_sampler.draw

    def recording(n, device, *, progress, where):
        seen.append(resumed.noise_sampler.active_policy.version)
        return real_draw(n, device, progress=progress, where=where)

    resumed.noise_sampler.draw = recording
    with patch.object(lifecycle.validation_pass, "run_validation_pass", lifecycle._fake_pass):
        lifecycle._train(resumed)
    assert seen and seen[0] == controller.policy.version


def test_a_resume_with_only_the_sampler_state_starts_from_its_table(tmp_path):
    table = tuple([0.2] + [0.8 / 7] * 7)
    folder = _checkpoint(tmp_path,sampler_policy=(6, table))
    resumed = _resume(tmp_path,folder)
    controller = resumed.radc_controller
    assert controller.policy.version == 6 and controller.policy.probabilities == table
    assert controller.get_state()["accepted"] == [{"version": 6, "probabilities": list(table)}]
    assert resumed.noise_sampler.active_policy == controller.policy
    messages = [c.args[0] for c in resumed._log_writer.log.call_args_list]
    assert any("a fresh controller starts from the noise sampler's table v6" in m for m in messages)


def test_a_checkpoint_without_controller_state_starts_fresh_and_says_so(tmp_path):
    folder = _checkpoint(tmp_path)
    resumed = _resume(tmp_path,folder)
    assert resumed.radc_controller.policy.version == 0
    messages = [c.args[0] for c in resumed._log_writer.log.call_args_list]
    assert any("has no RADC controller state" in m and "a fresh controller starts" in m for m in messages)
    assert not [c for c in resumed._log_writer.warning.call_args_list]


def test_a_checkpoint_of_another_controller_schema_starts_fresh_with_a_warning(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path,controller=controller)
    path = folder / "training_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["radc_controller"]["controller"]["schema"] = 2
    path.write_text(json.dumps(state), encoding="utf-8")
    resumed = _resume(tmp_path,folder)
    assert resumed.radc_controller.policy.version == 0
    warnings = [c.args[0] for c in resumed._log_writer.warning.call_args_list]
    assert len(warnings) == 1 and "schema" in warnings[0] and "a fresh controller starts" in warnings[0]


@pytest.mark.parametrize("saved_key, saved_value", [("every", 5), ("seed", 7)])
def test_a_resume_with_another_interval_or_seed_starts_fresh_with_a_warning(tmp_path, saved_key, saved_value):
    controller, _ = _saved_controller(tmp_path / "saved")
    assert (controller.every, controller.seed) == (1, 0)  # the run's: every 1 step, seed 0
    folder = _checkpoint(tmp_path, controller=controller)
    path = folder / "training_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["radc_controller"]["controller"][saved_key] = saved_value
    path.write_text(json.dumps(state), encoding="utf-8")
    resumed = _resume(tmp_path, folder)
    assert resumed.radc_controller.policy.version == 0
    assert (resumed.radc_controller.every, resumed.radc_controller.seed) == (1, 0)
    warnings = [c.args[0] for c in resumed._log_writer.warning.call_args_list]
    assert len(warnings) == 1 and "other validation settings" in warnings[0]
    assert "a fresh controller starts" in warnings[0]


def test_a_resume_under_another_validation_interval_starts_fresh(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path, controller=controller)
    resumed = _resume(tmp_path, folder, validation_every_n_steps=2)
    assert resumed.radc_controller.policy.version == 0 and resumed.radc_controller.every == 2


def _corrupt_observer(folder):
    path = folder / "training_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["radc_controller"]["observer"] = {"bands": 8, "buckets": {"64x64x1": {"count": [1, 2]}}, "outside": 0}
    path.write_text(json.dumps(state), encoding="utf-8")


def test_a_corrupt_observer_section_starts_fresh_with_empty_sums_and_a_warning(tmp_path):
    controller, _ = _saved_controller(tmp_path / "saved")
    folder = _checkpoint(tmp_path, controller=controller)
    _corrupt_observer(folder)
    resumed = _resume(tmp_path, folder)
    assert resumed.radc_controller.policy.version == 0
    assert resumed.radc_observer.snapshot()["buckets"] == {}
    assert resumed.radc_observer.snapshot()["outside"] == 0
    warnings = [c.args[0] for c in resumed._log_writer.warning.call_args_list]
    assert len(warnings) == 1 and "a fresh controller starts" in warnings[0]


def test_controller_off_leaves_no_key_in_the_training_state(tmp_path):
    trainer = lifecycle._RadcLoop(tmp_path, {**lifecycle.ON, "radc_controller_enabled": False}, steps=1)
    manager = CheckpointManager(str(tmp_path / "run"))
    path = manager.save_checkpoint(step=1, components={}, config={"lora_name": "t"},
                                   radc_controller_state=trainer._radc_checkpoint_state())
    state = json.loads((Path(path) / "training_state.json").read_text(encoding="utf-8"))
    assert "radc_controller" not in state


def _save_calls(source: str) -> list[str]:
    """The argument text of every ``save_checkpoint(`` call in ``source``."""
    calls = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "save_checkpoint":
            calls.append(ast.get_source_segment(source, node))
    return calls


def _calls_without_the_state(source: str) -> list[str]:
    return [call for call in _save_calls(source) if "radc_controller_state=self._radc_checkpoint_state()" not in call]


def test_every_checkpoint_save_carries_the_controller_state():
    source = inspect.getsource(pipeline_train)
    assert len(_save_calls(source)) == 3  # soft stop, periodic, final
    assert _calls_without_the_state(source) == []
    # The positive control: a call without the argument is reported.
    bare = "def f(self):\n    self.checkpoint_manager.save_checkpoint(step=1, components={})\n"
    assert len(_calls_without_the_state(bare)) == 1


def _calls_without_a_next_step(source: str) -> list[str]:
    return [call for call in _save_calls(source) if "next_step=" not in call]


def test_every_checkpoint_save_names_its_next_step():
    source = inspect.getsource(pipeline_train)
    assert len(_save_calls(source)) == 3  # soft stop, periodic, final
    assert _calls_without_a_next_step(source) == []
    # The positive control: a call without the argument is reported.
    bare = "def f(self):\n    self.checkpoint_manager.save_checkpoint(step=1, components={})\n"
    assert len(_calls_without_a_next_step(bare)) == 1
