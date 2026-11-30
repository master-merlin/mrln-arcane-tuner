"""Every resume route starts the loop at the step its checkpoint names, and trains each step once.

Drives the real ``PipelineTrainMixin.train()`` on a bare CPU trainer (``tests/support/stub_loop.py``),
with a real ``CheckpointManager`` and a tiny LoRA model. A resume goes through the real
``_resume_if_needed``: it loads the checkpoint's own state, and nothing sets the first step by hand.

A first session's trace is cut at the save of the checkpoint the resume starts from: that is
the work the checkpoint holds. What the session trained after that save is discarded work, and
the resumed run trains it again. Traces are compared as lists, so a step trained twice shows.

A first session several tests share is trained once per module (``sessions``); a test that
resumes from it works on its own copy of the run folder.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.engine.components import checkpoints
from app.engine.components.checkpoints import CheckpointManager, select_resumable_checkpoint
from app.engine.components.training_logger import TrainingLogger
from app.engine.core.pipeline.pipeline_optimization import PipelineOptimizationMixin
from app.engine.factories.optimizer import LRSchedulerFactory
from tests.support.stub_loop import StopAt, StubLoop, tiny_lora

MAX_STEPS = 8
SAVE_EVERY = 3


@pytest.fixture(autouse=True)
def _no_fsync(monkeypatch):
    """A save's flush to the disk: not what these tests check, and the slowest part of a save."""
    monkeypatch.setattr(checkpoints, "_fsync_tree", lambda root: None)


class _Killed(BaseException):
    """The process dies mid-step: nothing in the loop catches it."""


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


def _logged(logger: TrainingLogger) -> list[int]:
    return [entry["step"] for entry in logger._loss_history]


class _Trainer(StubLoop, PipelineOptimizationMixin):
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
        warmup: int = 0,
        validation_every: int | None = None,
        nan_at: int | None = None,
    ) -> None:
        self._nan_at = nan_at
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
            "lr_warmup_steps": warmup,
        }
        self.inventory = [{"id": 0}]
        self.device = torch.device("cpu")
        self.autocast_dtype = torch.float32
        self.use_amp = False
        self.scaler = torch.amp.GradScaler("cpu", enabled=False)
        self._model = tiny_lora()
        self.optimizer = torch.optim.SGD([p for p in self._model.parameters() if p.requires_grad], lr=1e-3)
        self.lr_scheduler = LRSchedulerFactory.create(lr_scheduler, self.optimizer, warmup, max_steps)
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
        # The learning rate each trained step used, beside ``trained``.
        self.lrs: list[float] = []
        self._stop_at = stop_at
        self._kill_at = kill_at
        # The trace's length at each save, by the folder the save wrote.
        self.held: dict[str, int] = {}
        # The steps a real logger had logged at each save, by the folder the save wrote.
        self.logged_at_save: dict[str, list[int]] = {}
        # The label of every save that is not the final one, in order.
        self.labels: list[int] = []
        real_save = self.checkpoint_manager.save_checkpoint

        def save(*args, **kwargs):
            folder = real_save(*args, **kwargs)
            name = Path(folder).name
            self.held[name] = len(self._trained)
            if isinstance(self.logger_component, TrainingLogger):
                self.logged_at_save[name] = _logged(self.logger_component)
            if kwargs.get("is_final"):
                self.held[f"checkpoint-{kwargs['step']:06d}"] = len(self._trained)
            else:
                self.labels.append(kwargs["step"])
            return folder

        self.checkpoint_manager.save_checkpoint = save

    def _get_text_encoders(self):
        return {}

    def _adaptive_step_extras(self):
        return {}

    def _enter_validation_split(self):
        pass  # the split is a stand-in: there is no file to write

    def forward_pass(self, noisy_input, timesteps, text_emb, batch):
        if self._kill_at is not None and self.global_step == self._kill_at:
            raise _Killed()
        self.lrs.append(self.optimizer.param_groups[0]["lr"])
        return super().forward_pass(noisy_input, timesteps, text_emb, batch)

    def _compute_step_loss(self, pred, target, timesteps, batch, grad_accum):
        loss = super()._compute_step_loss(pred, target, timesteps, batch, grad_accum)
        if self.global_step == self._nan_at:
            return loss * float("nan")  # the window has no valid backward pass: no step is taken
        return loss


def _recorded_pass(trainer, split, step):
    trainer._validated.append(step)
    return {}


def _train(t: _Trainer) -> None:
    from app.engine.components import signal_manager
    from app.engine.core.pipeline import validation_pass

    with (
        patch("app.core.db.DatabaseEngine.get_instance", side_effect=RuntimeError("no db in test")),
        patch.object(signal_manager, "TrainingSignalManager", return_value=StopAt(t, t._stop_at)),
        patch.object(validation_pass, "run_validation_pass", _recorded_pass),
    ):
        if t._kill_at is None:
            asyncio.run(t.train())
        else:
            with pytest.raises(_Killed):
                asyncio.run(t.train())


def _resumed(out: Path, folder: str, *, trained: list[int], **kwargs) -> _Trainer:
    """A new process on the same run folder, resumed by the real ``_resume_if_needed``."""
    t = _Trainer(out, trained=trained, **kwargs)
    t.config["resume_from_checkpoint"] = str(out / folder)
    t._resume_if_needed()
    return t


def _logger(max_steps: int) -> TrainingLogger:
    return TrainingLogger(max_steps=max_steps)


def _matching_kwargs(max_steps: int) -> dict:
    return {
        "max_steps": max_steps,
        "validation_every": 3,
        "sampler": _Sampler(every=2),
        "logger_component": _logger(max_steps),
    }


def _observed(t: _Trainer) -> dict[str, list]:
    """What a session leaves per step."""
    return {
        "logged": [(e["step"], e["lr"]) for e in t.logger_component._loss_history],
        "validated": list(t._validated),
        "sampled": list(t.sampler.calls),
        "labels": list(t.labels),
    }


def _before(observed: dict[str, list], upto: int) -> dict[str, list]:
    """``observed`` of the steps before ``upto`` (a logged entry's step is its index plus one)."""
    return {
        key: [v for v in values if (v[0] - 1 if key == "logged" else v) < upto]
        for key, values in observed.items()
    }


def _lora(t: _Trainer) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in t._model.named_parameters() if p.requires_grad}


# ── First sessions, trained once per module ──


@dataclass(frozen=True)
class _Session:
    """A finished first session: plain values, and a run folder no test writes into."""

    path: Path
    whole: tuple[int, ...]  # every step it trained
    held: dict[str, int]  # the trace's length at each save, by folder
    observed: dict[str, list] | None  # with the matching kwargs only
    lora: dict[str, torch.Tensor]
    lrs: tuple[float, ...]  # the learning rate of every step it trained

    def copy(self, tmp_path: Path) -> Path:
        """A copy of the run folder, for a test that resumes into it."""
        out = tmp_path / "run"
        shutil.copytree(self.path, out)
        return out


# route: (the first session's kwargs, the folder a resume takes; None: the one auto-resume picks)
ROUTE_RUNS: dict[str, tuple[dict, str | None]] = {
    "periodic": ({}, "checkpoint-000003"),
    "crash auto-resume": ({"kill_at": 5}, None),
    "soft stop": ({"stop_at": 5}, "checkpoint-000004"),
    "rebuild relaunch": ({"rebuild_at": 4}, "checkpoint-000004"),
    # A rebuild at a step whose sample is due, and that is a periodic save too.
    "rebuild relaunch, sample due": ({"rebuild_at": 3}, "checkpoint-000003"),
    "finished, then extended": ({}, "final"),
}
ROUTES = list(ROUTE_RUNS)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """``sessions(matching=False, max_steps=8, **kwargs)``: that first session, trained once."""
    cache: dict[tuple, _Session] = {}

    def get(*, matching: bool = False, max_steps: int = MAX_STEPS, **kwargs) -> _Session:
        key = (matching, max_steps, tuple(sorted(kwargs.items())))
        if key not in cache:
            out = tmp_path_factory.mktemp("session")
            trained: list[int] = []
            extra = _matching_kwargs(max_steps) if matching else {"max_steps": max_steps}
            t = _Trainer(out, trained=trained, **extra, **kwargs)
            _train(t)
            cache[key] = _Session(
                out, tuple(trained), dict(t.held), _observed(t) if matching else None, _lora(t),
                tuple(t.lrs),
            )
        return cache[key]

    return get


def _route_folder(route: str, out: Path) -> str:
    folder = ROUTE_RUNS[route][1]
    if folder is None:
        picked, _skipped = select_resumable_checkpoint(out)
        assert picked is not None
        folder = picked[0]
    return folder


def _total(route: str) -> int:
    return 12 if route == "finished, then extended" else MAX_STEPS


def _resume_route(session: _Session, tmp_path: Path, route: str) -> tuple[list[int], list[int]]:
    """``(prefix, resumed)``: the work the checkpoint holds, and what the resume trains."""
    out = session.copy(tmp_path)
    folder = _route_folder(route, out)
    resumed: list[int] = []
    _train(_resumed(out, folder, trained=resumed, max_steps=_total(route)))
    return list(session.whole[: session.held[folder]]), resumed


EXPECTED = {
    "periodic": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "crash auto-resume": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "soft stop": ([0, 1, 2, 3, 4], [5, 6, 7]),
    "rebuild relaunch": ([0, 1, 2, 3, 4], [5, 6, 7]),
    "rebuild relaunch, sample due": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "finished, then extended": (list(range(8)), [8, 9, 10, 11]),
}


@pytest.mark.parametrize("route", ROUTES)
def test_every_resume_route_trains_each_step_once(tmp_path, sessions, route):
    session = sessions(**ROUTE_RUNS[route][0])
    prefix, resumed = _resume_route(session, tmp_path, route)

    assert (prefix, resumed) == EXPECTED[route]
    assert prefix + resumed == list(range(_total(route)))
    if route == "crash auto-resume":
        # Step 4 trained before the crash, but no checkpoint holds it: the resume trains it again.
        assert session.whole == (0, 1, 2, 3, 4)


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


def test_a_finished_run_resumed_with_fewer_steps_keeps_its_next_step(tmp_path, sessions):
    out = sessions().copy(tmp_path)

    shorter: list[int] = []
    _train(_resumed(out, "final", trained=shorter, max_steps=6))
    assert shorter == []
    manager = CheckpointManager(str(out))
    for name in ("final", "checkpoint-000006"):
        assert manager.load_checkpoint(str(out / name)).next_step == 8, name

    longer: list[int] = []
    _train(_resumed(out, "final", trained=longer, max_steps=12))
    assert longer == [8, 9, 10, 11]


def test_adaptive_targeting_resumes_at_the_last_trained_step_past_a_lowered_end(tmp_path, sessions):
    """A run of 8, resumed with 6 (the final is labelled 6), then with 12: the event of step 7 stays,
    and the next window is measured from step 7."""
    from app.engine.components.adaptive_targeting import HISTORY_FILENAME, AdaptiveTargetingController
    from app.engine.models.adaptive import AdaptiveTargetingConfig

    out = sessions().copy(tmp_path)
    _train(_resumed(out, "final", trained=[], max_steps=6))
    longer = _resumed(out, "final", trained=[], max_steps=12)
    assert (longer.global_step, longer._start_step()) == (6, 8)
    # The controller's saved state, as a run with adaptive targeting on would have saved it.
    state_path = out / "final" / "training_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["adaptive_targeting"] = {"event_index": 2, "next_event": 8}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    events = [{"step": 4, "kind": "freeze"}, {"step": 7, "kind": "freeze"}]
    (out / HISTORY_FILENAME).write_text(json.dumps({"events": events, "modules": []}), encoding="utf-8")

    config = AdaptiveTargetingConfig(warmup_pct=0.1, interval_steps=10, min_active_pct=0.13, probe_steps=5)
    controller = AdaptiveTargetingController(
        model=longer._model, config=config, total_steps=12, log_writer=MagicMock(), output_dir=str(out)
    )
    longer._restore_adaptive_state(controller)

    assert [e["step"] for e in controller._events] == [4, 7]
    assert controller._next_event == 7 + 10


def test_the_first_logged_step_after_a_resume_follows_the_checkpoints_last(tmp_path):
    out = tmp_path / "run"
    first = _Trainer(out, trained=[], logger_component=_logger(MAX_STEPS))
    _train(first)
    assert first.logged_at_save["checkpoint-000003"] == [1, 2, 3, 4]

    second_log = _logger(MAX_STEPS)
    _train(_resumed(out, "checkpoint-000003", trained=[], logger_component=second_log))
    assert _logged(second_log) == [5, 6, 7, 8]


def test_a_60_step_run_resumed_from_its_step_30_checkpoint_logs_32_to_60(tmp_path):
    out = tmp_path / "run"
    first = _Trainer(out, trained=[], max_steps=60, save_every=30, stop_at=37, logger_component=_logger(60))
    _train(first)

    second_log = _logger(60)
    _train(_resumed(out, "checkpoint-000030", trained=[], max_steps=60, save_every=30,
                    logger_component=second_log))
    resumed = _logged(second_log)
    assert len(resumed) == 29
    assert (resumed[0], resumed[-1]) == (32, 60)
    assert first.logged_at_save["checkpoint-000030"] + resumed == list(range(1, 61))


# ── Per-step state reads the same first step ──


@pytest.mark.parametrize("folder, max_steps", [("checkpoint-000003", MAX_STEPS), ("final", 12)])
def test_the_resumed_schedule_continues_the_full_length_schedule(tmp_path, sessions, folder, max_steps):
    """A resume trains each step at the learning rate an unbroken run of its length uses there:
    a finished run extended to 12 continues on the 12-step curve, not on a new one over 4 steps."""
    out = sessions(lr_scheduler="cosine", warmup=2).copy(tmp_path)
    second = _resumed(out, folder, trained=[], max_steps=max_steps, lr_scheduler="cosine", warmup=2)
    _train(second)

    unbroken = sessions(lr_scheduler="cosine", warmup=2, max_steps=max_steps)
    assert second.lrs == list(unbroken.lrs[max_steps - 4:])


# (warmup, the first session's kwargs, the folder the resume takes)
SCHEDULE_RESUMES = {
    "soft stop after the first step, mid-warmup": (2, {"stop_at": 1}, "checkpoint-000000"),
    "periodic checkpoint mid-warmup": (5, {}, "checkpoint-000003"),
    "periodic checkpoint mid-decay": (2, {}, "checkpoint-000006"),
}


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
@pytest.mark.parametrize("case", list(SCHEDULE_RESUMES))
def test_a_resumed_schedule_continues_the_unbroken_runs_learning_rate(tmp_path, sessions, schedule, case):
    warmup, first_kwargs, folder = SCHEDULE_RESUMES[case]
    kwargs = {"lr_scheduler": schedule, "warmup": warmup}
    unbroken = sessions(**kwargs)
    first = sessions(**kwargs, **first_kwargs)
    out = first.copy(tmp_path)

    second = _resumed(out, folder, trained=[], **kwargs)
    _train(second)

    assert (unbroken.lrs[0], unbroken.lrs[warmup]) == (0.0, 1e-3)  # warms up, then decays
    assert unbroken.lrs[-1] < unbroken.lrs[warmup]
    assert list(first.lrs[: first.held[folder]]) + second.lrs == list(unbroken.lrs)
    got = _lora(second)
    assert all(torch.equal(unbroken.lora[name], got[name]) for name in got)


def test_a_resume_after_a_skipped_window_continues_the_schedules_own_position(tmp_path, sessions):
    """Step 1's window is all NaN: the loop moves on, the schedule doesn't. The checkpoint at
    step 3 holds a schedule three steps in, not four, and the resume continues from there."""
    kwargs = {"lr_scheduler": "linear", "warmup": 2, "nan_at": 1}
    unbroken = sessions(**kwargs)
    out = unbroken.copy(tmp_path)

    second = _resumed(out, "checkpoint-000003", trained=[], **kwargs)
    _train(second)

    # The schedule's step 3 (5/6 of the peak), where the step count's 4 would give 4/6.
    assert second.lrs[0] == pytest.approx(1e-3 * 5 / 6)
    assert second.lrs == list(unbroken.lrs[4:])
    got = _lora(second)
    assert all(torch.equal(unbroken.lora[name], got[name]) for name in got)


@pytest.mark.parametrize("folder, max_steps, offset", [
    ("checkpoint-000003", MAX_STEPS, 4),
    ("final", 12, 8),
])
def test_the_first_resumed_step_is_one_session_step(tmp_path, sessions, folder, max_steps, offset):
    out = sessions().copy(tmp_path)

    second = _resumed(out, folder, trained=[], max_steps=max_steps)

    assert second.logger_component.step_offset == offset


# ── A resumed run equals the unbroken run ──


@pytest.mark.parametrize("route", ROUTES)
def test_a_resumed_run_matches_the_unbroken_run(tmp_path, sessions, route):
    extended = route == "finished, then extended"
    total = _total(route)
    unbroken = sessions(matching=True, max_steps=total)

    first = sessions(matching=True, **ROUTE_RUNS[route][0])
    out = first.copy(tmp_path)
    folder = _route_folder(route, out)
    first_step = len(EXPECTED[route][0])  # the first step the checkpoint holds no work of
    second = _resumed(out, folder, trained=[], **_matching_kwargs(total))
    _train(second)

    held = _before(first.observed, first_step)
    if extended:
        # The first run's own end: its pass at its last step, which a longer run doesn't make.
        held["validated"] = [s for s in held["validated"] if s != MAX_STEPS - 1]
    resumed = _observed(second)
    joined = {key: held[key] + resumed[key] for key in held}
    own = {"soft stop": [4], "rebuild relaunch": [4]}.get(route, [])
    joined["labels"] = [s for s in joined["labels"] if s not in own]

    assert joined == unbroken.observed
    assert joined["validated"] == ([0, 3, 6, 9, 11] if extended else [0, 3, 6, 7])
    assert joined["sampled"].count(-1) == 1
    assert joined["labels"] == ([3, 6, 9] if extended else [3, 6])
    got = _lora(second)
    assert unbroken.lora.keys() == got.keys()
    assert all(torch.equal(unbroken.lora[name], got[name]) for name in got)
