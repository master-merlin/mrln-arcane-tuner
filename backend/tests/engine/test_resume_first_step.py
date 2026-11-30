"""Every resume route starts the loop at the step its checkpoint names, and trains each step once.

Drives the real ``PipelineTrainMixin.train()`` on a bare CPU trainer (the pattern of
``test_soft_stop_resume_step.py``), with a real ``CheckpointManager`` and a tiny LoRA model. A
resume goes through the real ``_resume_if_needed``: it loads the checkpoint's own state, and
nothing sets the first step by hand.

A first session's trace is cut at the save of the checkpoint the resume starts from: that is
the work the checkpoint holds. What the session trained after that save is discarded work, and
the resumed run trains it again. Traces are compared as lists, so a step trained twice shows.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from app.engine.components.checkpoints import CheckpointManager, select_resumable_checkpoint
from app.engine.core.pipeline.pipeline_optimization import PipelineOptimizationMixin
from app.engine.core.pipeline.pipeline_train import PipelineTrainMixin
from app.engine.factories.optimizer import LRSchedulerFactory

MAX_STEPS = 8
SAVE_EVERY = 3


class _Killed(BaseException):
    """The process dies mid-step: nothing in the loop catches it."""


def _tiny_lora() -> Any:
    torch.manual_seed(0)
    model = get_peft_model(nn.Sequential(nn.Linear(4, 4)), LoraConfig(r=2, lora_alpha=2, target_modules=["0"]))
    with torch.no_grad():
        model.base_model.model[0].lora_B["default"].weight.fill_(0.5)
    return model


class _Signals:
    def __init__(self, trainer: "_Trainer", stop_at: int | None) -> None:
        self.trainer = trainer
        self.stop_at = stop_at

    def handle_signals(self):
        if self.stop_at is not None and self.trainer.global_step == self.stop_at:
            return "soft_stop"
        return None


class _RebuildAt:
    """An adaptive controller that asks for a rebuild after one step, and has no state to save."""

    def __init__(self, step: int) -> None:
        self.step = step

    def on_optimizer_step(self, step: int):
        return "rebuild_request" if step == self.step else None

    def notify_rebuild_checkpoint(self, name: str) -> None:
        pass

    def get_state(self):
        return None


class _Sampler:
    """Samples when the displayed step (``step + 1``) is a multiple of ``every``, as the real one does."""

    def __init__(self, every: int = 0) -> None:
        self.every = every
        self.calls: list[int] = []

    def should_sample(self, step: int) -> bool:
        return self.every > 0 and (step + 1) % self.every == 0

    def generate_samples(self, step: int, final: bool = False) -> None:
        self.calls.append(step)


class _Trainer(PipelineTrainMixin, PipelineOptimizationMixin):
    def __init__(
        self,
        out: Path,
        *,
        trained: list[int],
        max_steps: int = MAX_STEPS,
        save_every: int = SAVE_EVERY,
        stop_at: int | None = None,
        kill_at: int | None = None,
        rebuild_at: int | None = None,
        sampler: Any = None,
        logger_component: Any = None,
        lr_scheduler: str = "constant",
        validation_every: int | None = None,
    ) -> None:
        self.logger = MagicMock()
        self.config = {
            "max_train_steps": max_steps,
            "train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "cache_latents": False,
            "save_every_n_steps": save_every,
            "sample_before_training": sampler is not None,
            "noise_offset": 0.0,
            "lora_name": "t",
            "lr_scheduler": lr_scheduler,
            "lr_warmup_steps": 0,
        }
        self.inventory = [{"id": 0}]
        self.device = torch.device("cpu")
        self.autocast_dtype = torch.float32
        self.use_amp = False
        self.scaler = torch.amp.GradScaler("cpu", enabled=False)
        self._model = _tiny_lora()
        self.optimizer = torch.optim.SGD([p for p in self._model.parameters() if p.requires_grad], lr=1e-3)
        self.lr_scheduler = LRSchedulerFactory.create(lr_scheduler, self.optimizer, 0, max_steps)
        self.ema_handler = None
        self.global_step = 0
        self.sampler = sampler
        self._log_writer = None
        self._aug_h_flip = False
        self._aug_v_flip = False
        self.checkpoint_manager = CheckpointManager(str(out))
        if logger_component is None:
            logger_component = MagicMock()
            logger_component.last_step_time = time.time()
            logger_component.get_total_elapsed.return_value = 0.0
            logger_component._save_times = [0.0]
            logger_component.avg_save_time = 0.0
        self.logger_component = logger_component
        self.latent_manager = MagicMock()
        self.latent_manager.encode_and_cache_batch.side_effect = lambda *a, **k: torch.ones(1, 4)
        if rebuild_at is not None:
            self.adaptive_controller = _RebuildAt(rebuild_at)
        # Steps whose held-out pass ran (the real ``_maybe_validate`` decides; the pass is recorded).
        self._validated: list[int] = []
        if validation_every is not None:
            self.config["validation_every_n_steps"] = validation_every
            self._validation_split = object()
        self._trained = trained
        self._stop_at = stop_at
        self._kill_at = kill_at
        # The trace's length at each save, by the folder the save wrote.
        self.held: dict[str, int] = {}
        # The label of every save that is not the final one, in order.
        self.labels: list[int] = []
        real_save = self.checkpoint_manager.save_checkpoint

        def save(*args, **kwargs):
            folder = real_save(*args, **kwargs)
            self.held[Path(folder).name] = len(self._trained)
            if kwargs.get("is_final"):
                self.held[f"checkpoint-{kwargs['step']:06d}"] = len(self._trained)
            else:
                self.labels.append(kwargs["step"])
            return folder

        self.checkpoint_manager.save_checkpoint = save

    def _get_primary_model(self):
        return self._model

    def _get_text_encoders(self):
        return {}

    def _build_trainable_components(self):
        return {"unet": self._model}

    def _adaptive_step_extras(self):
        return {}

    def _enter_validation_split(self):
        pass  # the split is a stand-in: there is no file to write

    def _iter_training_batches(self, batch_size):
        while True:
            yield [{"id": 0}]

    def _get_batch(self, batch_items, decode_pixels=True):
        return {"images": torch.ones(1, 3, 8, 8), "ids": [0], "paths": ["a.png"], "captions": ["a"]}

    def _load_control_latents(self, batch):
        pass

    def _attach_conditioning(self, batch, latents):
        pass

    def encode_text(self, captions, dtype, batch=None):
        return torch.zeros(1, 4)

    def prepare_latents_for_training(self, latents):
        return latents

    def prepare_noise_for_training(self, noise):
        return noise

    def sample_timesteps(self, batch_size, latents):
        return torch.zeros(batch_size)

    def add_noise(self, latents, noise, timesteps):
        return latents

    def forward_pass(self, noisy_input, timesteps, text_emb, batch):
        if self._kill_at is not None and self.global_step == self._kill_at:
            raise _Killed()
        self._trained.append(self.global_step)
        return self._model(noisy_input)

    def compute_target(self, latents, noise, timesteps):
        return torch.zeros_like(latents)

    def _compute_step_loss(self, pred, target, timesteps, batch, grad_accum):
        return (pred - target).pow(2).mean()

    def on_epoch_end(self, epoch_num):
        pass

    def get_te_cache(self):
        return None

    def _build_cache_manifest(self):
        return None


def _recorded_pass(trainer, split, step):
    trainer._validated.append(step)
    return {}


def _train(t: _Trainer) -> None:
    from app.engine.components import signal_manager
    from app.engine.core.pipeline import validation_pass

    with (
        patch("app.core.db.DatabaseEngine.get_instance", side_effect=RuntimeError("no db in test")),
        patch.object(signal_manager, "TrainingSignalManager", return_value=_Signals(t, t._stop_at)),
        patch.object(validation_pass, "run_validation_pass", _recorded_pass),
    ):
        asyncio.run(t.train())


def _resumed(out: Path, folder: str, *, trained: list[int], **kwargs) -> _Trainer:
    """A new process on the same run folder, resumed by the real ``_resume_if_needed``."""
    t = _Trainer(out, trained=trained, **kwargs)
    t.config["resume_from_checkpoint"] = str(out / folder)
    t._resume_if_needed()
    return t


def _first_session(out: Path, route: str, **kwargs) -> tuple[_Trainer, list[int], str]:
    """Run the route's first session; return it, its whole trace and the folder a resume takes."""
    trained: list[int] = []
    if route == "periodic":
        first = _Trainer(out, trained=trained, **kwargs)
        _train(first)
        return first, trained, "checkpoint-000003"
    if route == "crash auto-resume":
        first = _Trainer(out, trained=trained, kill_at=5, **kwargs)
        with pytest.raises(_Killed):
            _train(first)
        picked, _skipped = select_resumable_checkpoint(out)
        assert picked is not None
        return first, trained, picked[0]
    if route == "soft stop":
        first = _Trainer(out, trained=trained, stop_at=5, **kwargs)
        _train(first)
        return first, trained, "checkpoint-000004"
    if route == "rebuild relaunch":
        first = _Trainer(out, trained=trained, rebuild_at=4, **kwargs)
        _train(first)
        return first, trained, "checkpoint-000004"
    if route == "finished, then extended":
        first = _Trainer(out, trained=trained, **kwargs)
        _train(first)
        return first, trained, "final"
    raise AssertionError(route)


ROUTES = ["periodic", "crash auto-resume", "soft stop", "rebuild relaunch", "finished, then extended"]


def _resume_route(out: Path, route: str, **kwargs) -> tuple[list[int], list[int], _Trainer, _Trainer]:
    """``(prefix, resumed)``: the work the checkpoint holds, and what the resume trains."""
    first, whole, folder = _first_session(out, route, **kwargs)
    prefix = whole[: first.held[folder]]
    resumed_trace: list[int] = []
    extend = {"max_steps": 12} if route == "finished, then extended" else {}
    second = _resumed(out, folder, trained=resumed_trace, **{**kwargs, **extend})
    _train(second)
    return prefix, resumed_trace, first, second


EXPECTED = {
    "periodic": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "crash auto-resume": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "soft stop": ([0, 1, 2, 3, 4], [5, 6, 7]),
    "rebuild relaunch": ([0, 1, 2, 3, 4], [5, 6, 7]),
    "finished, then extended": (list(range(8)), [8, 9, 10, 11]),
}


@pytest.mark.parametrize("route", ROUTES)
def test_every_resume_route_trains_each_step_once(tmp_path, route):
    prefix, resumed, _first, _second = _resume_route(tmp_path / "run", route)

    assert (prefix, resumed) == EXPECTED[route]
    total = 12 if route == "finished, then extended" else MAX_STEPS
    assert prefix + resumed == list(range(total))


def test_a_crash_resume_replays_the_work_its_checkpoint_does_not_hold(tmp_path):
    out = tmp_path / "run"
    first, whole, folder = _first_session(out, "crash auto-resume")
    assert folder == "checkpoint-000003"
    assert whole == [0, 1, 2, 3, 4]
    assert whole[first.held[folder]:] == [4]

    resumed: list[int] = []
    _train(_resumed(out, folder, trained=resumed))
    assert resumed[0] == 4


def test_a_soft_stop_after_the_first_step_repeats_no_step(tmp_path):
    out = tmp_path / "run"
    trained: list[int] = []
    first_sampler = _Sampler()
    first = _Trainer(out, trained=trained, stop_at=1, sampler=first_sampler)
    _train(first)
    loaded = first.checkpoint_manager.load_checkpoint(str(out / "checkpoint-000000"))
    assert (loaded.global_step, loaded.next_step) == (0, 1)

    resumed: list[int] = []
    second_sampler = _Sampler()
    _train(_resumed(out, "checkpoint-000000", trained=resumed, sampler=second_sampler))

    assert trained + resumed == list(range(MAX_STEPS))
    assert first_sampler.calls.count(-1) == 1
    assert second_sampler.calls.count(-1) == 0


def test_a_fresh_start_samples_its_baseline_once(tmp_path):
    sampler = _Sampler()
    _train(_Trainer(tmp_path / "run", trained=[], sampler=sampler))

    assert sampler.calls.count(-1) == 1


def test_a_finished_run_resumed_with_fewer_steps_keeps_its_next_step(tmp_path):
    out = tmp_path / "run"
    _train(_Trainer(out, trained=[]))

    shorter: list[int] = []
    _train(_resumed(out, "final", trained=shorter, max_steps=6))
    assert shorter == []
    manager = CheckpointManager(str(out))
    for name in ("final", "checkpoint-000006"):
        assert manager.load_checkpoint(str(out / name)).next_step == 8, name

    longer: list[int] = []
    _train(_resumed(out, "final", trained=longer, max_steps=12))
    assert longer == [8, 9, 10, 11]


def _logger(max_steps: int):
    from app.engine.components.training_logger import TrainingLogger

    return TrainingLogger(max_steps=max_steps)


def _logged(logger) -> list[int]:
    return [entry["step"] for entry in logger._loss_history]


def test_the_first_logged_step_after_a_resume_follows_the_checkpoints_last(tmp_path):
    out = tmp_path / "run"
    first_log = _logger(MAX_STEPS)
    logged_at_save: dict[str, list[int]] = {}
    first = _Trainer(out, trained=[], logger_component=first_log)
    real_save = first.checkpoint_manager.save_checkpoint

    def save(*args, **kwargs):
        folder = real_save(*args, **kwargs)
        logged_at_save[Path(folder).name] = _logged(first_log)
        return folder

    first.checkpoint_manager.save_checkpoint = save
    _train(first)
    assert logged_at_save["checkpoint-000003"] == [1, 2, 3, 4]

    second_log = _logger(MAX_STEPS)
    _train(_resumed(out, "checkpoint-000003", trained=[], logger_component=second_log))
    assert _logged(second_log) == [5, 6, 7, 8]


def test_a_60_step_run_resumed_from_its_step_30_checkpoint_logs_32_to_60(tmp_path):
    out = tmp_path / "run"
    first_log = _logger(60)
    logged_at_save: dict[str, list[int]] = {}
    first = _Trainer(out, trained=[], max_steps=60, save_every=30, stop_at=37, logger_component=first_log)
    real_save = first.checkpoint_manager.save_checkpoint

    def save(*args, **kwargs):
        folder = real_save(*args, **kwargs)
        logged_at_save[Path(folder).name] = _logged(first_log)
        return folder

    first.checkpoint_manager.save_checkpoint = save
    _train(first)

    second_log = _logger(60)
    _train(_resumed(out, "checkpoint-000030", trained=[], max_steps=60, save_every=30,
                    logger_component=second_log))
    resumed = _logged(second_log)
    assert len(resumed) == 29
    assert (resumed[0], resumed[-1]) == (32, 60)
    assert logged_at_save["checkpoint-000030"] + resumed == list(range(1, 61))


# ── Per-step state reads the same first step ──


def _extended_final(out: Path, **kwargs) -> None:
    """A finished run of 8 steps: its ``final`` holds steps 0..7."""
    _train(_Trainer(out, trained=[], **kwargs))


@pytest.mark.parametrize("route, folder, max_steps", [
    ("periodic", "checkpoint-000003", MAX_STEPS),
    ("finished, then extended", "final", 12),
])
def test_the_resumed_schedule_spans_the_steps_left(tmp_path, route, folder, max_steps):
    out = tmp_path / "run"
    _extended_final(out, lr_scheduler="cosine")
    second = _Trainer(out, trained=[], max_steps=max_steps, lr_scheduler="cosine")
    second.config["resume_from_checkpoint"] = str(out / folder)
    real_create = LRSchedulerFactory.create
    spans: list[int] = []

    def create(scheduler_type, optimizer, num_warmup_steps, num_training_steps, **kw):
        spans.append(num_training_steps)
        return real_create(scheduler_type, optimizer, num_warmup_steps, num_training_steps, **kw)

    with patch.object(LRSchedulerFactory, "create", side_effect=create):
        second._resume_if_needed()
    scheduler = second.lr_scheduler
    before = scheduler.last_epoch  # counts the scheduler's steps
    _train(second)

    assert spans == [4]
    assert scheduler.last_epoch - before == 4


@pytest.mark.parametrize("folder, max_steps, offset", [
    ("checkpoint-000003", MAX_STEPS, 4),
    ("final", 12, 8),
])
def test_the_first_resumed_step_is_one_session_step(tmp_path, folder, max_steps, offset):
    out = tmp_path / "run"
    _extended_final(out)

    second = _resumed(out, folder, trained=[], max_steps=max_steps)

    assert second.logger_component.step_offset == offset


def _second_formulas(source: str) -> list[str]:
    """Every conditional expression that works a first step out of ``global_step`` itself."""
    found = []
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.IfExp) and "global_step" in ast.unparse(node.body) and \
                "global_step" in ast.unparse(node.test):
            found.append(ast.unparse(node))
    return found


def test_no_second_start_step_formula():
    from app.engine.core.pipeline import pipeline_optimization

    assert _second_formulas(inspect.getsource(pipeline_optimization)) == []
    # The positive control: the formula a reader copied is found.
    bad = "start_step = self.global_step + 1 if self.global_step > 0 else 0\n"
    assert len(_second_formulas(bad)) == 1


# ── A resumed run equals the unbroken run ──


def _observed(t: _Trainer, upto: int | None = None) -> dict[str, list]:
    """What a session leaves per step, of the steps before ``upto`` (all when None)."""
    def kept(step: int) -> bool:
        return upto is None or step < upto

    return {
        "logged": [(e["step"], e["lr"]) for e in t.logger_component._loss_history if kept(e["step"] - 1)],
        "validated": [s for s in t._validated if kept(s)],
        "sampled": [s for s in t.sampler.calls if kept(s)],
        "labels": [s for s in t.labels if kept(s)],
    }


def _matching_kwargs(max_steps: int) -> dict:
    return {
        "max_steps": max_steps,
        "validation_every": 3,
        "sampler": _Sampler(every=2),
        "logger_component": _logger(max_steps),
    }


def _lora(t: _Trainer) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in t._model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("route", ROUTES)
def test_a_resumed_run_matches_the_unbroken_run(tmp_path, route):
    extended = route == "finished, then extended"
    total = 12 if extended else MAX_STEPS
    unbroken = _Trainer(tmp_path / "unbroken", trained=[], **_matching_kwargs(total))
    _train(unbroken)

    out = tmp_path / "run"
    first, _whole, folder = _first_session(out, route, **_matching_kwargs(MAX_STEPS))
    first_step = len(EXPECTED[route][0])  # the first step the checkpoint holds no work of
    second = _resumed(out, folder, trained=[], **_matching_kwargs(total))
    _train(second)

    held = _observed(first, upto=first_step)
    if extended:
        # The first run's own end: its pass at its last step, which a longer run doesn't make.
        held["validated"] = [s for s in held["validated"] if s != MAX_STEPS - 1]
    resumed = _observed(second)
    joined = {key: held[key] + resumed[key] for key in held}
    own = {"soft stop": [4], "rebuild relaunch": [4]}.get(route, [])
    joined["labels"] = [s for s in joined["labels"] if s not in own]

    assert joined == _observed(unbroken)
    assert joined["validated"] == ([0, 3, 6, 9, 11] if extended else [0, 3, 6, 7])
    assert joined["sampled"].count(-1) == 1
    assert joined["labels"] == ([3, 6, 9] if extended else [3, 6])
    expected, got = _lora(unbroken), _lora(second)
    assert expected.keys() == got.keys()
    assert all(torch.equal(expected[name], got[name]) for name in expected)
