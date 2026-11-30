"""Every start of a training trims the run's histories to the branch it resumes, through the real train().

The trainer is the controller's loop stub (CPU, learning rate 0) with a real checkpoint manager on
one output folder, the real validation pass and its writer; only each image's losses are made up.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.engine.components import run_history, signal_manager
from app.engine.components.checkpoints import CheckpointManager
from app.engine.components.radc_controller.log import read_decisions
from app.engine.core.pipeline import validation_pass
from tests.engine import test_radc_controller_lifecycle as lifecycle
from tests.engine.test_resume_restores_state import _controlled, _without_segment

EVERY = 3
CONFIG = {**lifecycle.ON, "validation_every_n_steps": EVERY}
VALIDATION = "validation_metrics.jsonl"
CONTROLLER = "radc_controller.jsonl"


class _Run(lifecycle._RadcLoop):
    """One start in ``out``: keeps a checkpoint after each step in ``keep``, as a periodic save does."""

    def __init__(self, out, *, steps=20, keep=(), resume_from=None):
        super().__init__(out, dict(CONFIG), steps=steps, resume_from=resume_from)
        _controlled(self)
        self.checkpoint_manager = CheckpointManager(str(out))
        self._validation_split = SimpleNamespace(representatives=[{"key": f"img{i}"} for i in range(6)])
        self.keep = set(keep)

    def _begin_next_step(self, step):
        super()._begin_next_step(step)
        if step in self.keep:
            self._save_resumable_checkpoint(step)


def _losses(trainer, representative, bands, split_seed, draws):
    n, image = trainer.global_step // EVERY, int(representative["key"][3:])
    return [[lifecycle.improving(n, image, d, b) for b in range(bands)] for d in range(draws)]


def _start(trainer, stop_at=None):
    class _Signals:
        def handle_signals(self):
            return "soft_stop" if stop_at is not None and trainer.global_step == stop_at else None

    with (
        patch.object(validation_pass, "_image_band_losses", _losses),
        patch.object(signal_manager, "TrainingSignalManager", return_value=_Signals()),
    ):
        lifecycle._train(trainer)
    return trainer


def _resume_from(out, folder, **kwargs):
    """A resume as ``_resume_if_needed`` leaves it: the checkpoint's step, and the first step its
    own saved state names."""
    return _Run(out, resume_from=out / folder, **kwargs)


def _resume(out, step, **kwargs):
    return _resume_from(out, f"checkpoint-{step:06d}", **kwargs)


def _lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _set_aside(out, name):
    stem = name[: -len(".jsonl")]
    lines = []
    for path in sorted(out.glob(f"{stem}.superseded-*.jsonl")):
        lines.extend(_lines(path))
    return lines


def _warnings(trainer):
    return [c.args[0] for c in trainer._log_writer.warning.call_args_list]


def test_resuming_an_older_branchs_checkpoint_leaves_no_line_of_the_newer_branch(tmp_path):
    first = _start(_Run(tmp_path, keep=(7, 15)))
    second = _start(_resume(tmp_path, 7), stop_at=10)
    third = _start(_resume(tmp_path, 15))
    s1, s2, s3 = first._segment, second._segment, third._segment

    records = _lines(tmp_path / VALIDATION)
    assert [r["step"] for r in records] == [0, 3, 6, 18, 19]
    assert [r["segment"] for r in records] == [s1, s1, s1, s3, s3]

    controller = _lines(tmp_path / CONTROLLER)
    assert not [line for line in controller if line.get("segment") == s2]
    events = [line for line in controller if "event" in line]
    assert events == [{"schema": 1, "event": "resume", "step": 15, "segment": s3}]

    aside = _set_aside(tmp_path, VALIDATION)
    assert sorted((r["segment"] == s1, r["step"]) for r in aside) == sorted(
        [(True, s) for s in (9, 12, 15, 18, 19)] + [(False, 9)]
    )
    assert {r["segment"] for r in aside if r["segment"] != s1} == {s2}
    assert any(line.get("segment") == s2 for line in _set_aside(tmp_path, CONTROLLER))


def test_a_resume_from_an_earlier_checkpoint_leaves_one_record_per_step(tmp_path):
    first = _start(_Run(tmp_path, keep=(7,)))
    second = _start(_resume(tmp_path, 7))
    records = _lines(tmp_path / VALIDATION)
    assert [r["step"] for r in records] == [0, 3, 6, 9, 12, 15, 18, 19]
    lineage = [[first._segment, 0], [second._segment, 8]]
    assert [r["lineage"] for r in records if r["segment"] == second._segment] == [lineage] * 5


def test_a_soft_stop_resume_keeps_the_pass_of_its_own_step(tmp_path):
    _start(_Run(tmp_path, steps=10), stop_at=7)
    assert (tmp_path / "checkpoint-000006").is_dir()
    _start(_resume(tmp_path, 6, steps=10))
    assert [r["step"] for r in _lines(tmp_path / VALIDATION)] == [0, 3, 6, 9]


def _old_records(path, steps):
    path.write_text(
        "".join(json.dumps({"version": 2, "step": s, "old": i}) + "\n" for i, s in enumerate(steps)), encoding="utf-8"
    )


def test_a_start_without_a_checkpoint_sets_an_old_history_aside(tmp_path):
    _old_records(tmp_path / VALIDATION, [0, 3])
    run = _start(_Run(tmp_path, steps=5))
    records = _lines(tmp_path / VALIDATION)
    assert [r["step"] for r in records] == [0, 3, 4]
    assert all(r["segment"] == run._segment for r in records)
    assert [r["old"] for r in _set_aside(tmp_path, VALIDATION)] == [0, 1]


def _bare_checkpoint(out, step, state):
    folder = out / f"checkpoint-{step:06d}"
    folder.mkdir()
    (folder / "training_state.json").write_text(
        json.dumps({"global_step": step, "config": {}, **state}), encoding="utf-8"
    )
    return folder


def test_a_resume_of_a_checkpoint_without_a_lineage_keeps_old_lines_by_step_and_warns(tmp_path):
    _old_records(tmp_path / VALIDATION, [0, 3, 6, 9, 12, 6, 9])
    _bare_checkpoint(tmp_path, 7, {})
    run = _start(_resume(tmp_path, 7, steps=10))
    records = _lines(tmp_path / VALIDATION)
    assert [r.get("old") for r in records] == [0, 1, 5, None]
    assert [r["step"] for r in records] == [0, 3, 6, 9]
    assert records[-1]["segment"] == run._segment
    unchecked = [w for w in _warnings(run) if "ancestry" in w]
    assert len(unchecked) == 1
    assert "3 lines" in unchecked[0] and str(tmp_path / VALIDATION) in unchecked[0]


FIRST = "a" * 32  # the segment of an earlier start, in hand-written histories


def _tagged_histories(out, steps):
    """Both histories as an earlier start ``FIRST`` left them: a record and a decision per step."""
    (out / VALIDATION).write_text(
        "".join(json.dumps({"version": 2, "step": s, "segment": FIRST}) + "\n" for s in steps), encoding="utf-8"
    )
    (out / CONTROLLER).write_text(
        "".join(json.dumps({"schema": 1, "step": s, "action": "hold", "segment": FIRST}) + "\n" for s in steps),
        encoding="utf-8",
    )


def test_a_resume_whose_lineage_cannot_be_read_warns_and_sets_the_tagged_lines_aside(tmp_path):
    _tagged_histories(tmp_path, [0, 3, 6, 9])
    state_path = _bare_checkpoint(tmp_path, 7, {"lineage": 5}) / "training_state.json"
    run = _start(_resume(tmp_path, 7, steps=10))
    assert any(str(state_path) in w for w in _warnings(run))
    for name in (VALIDATION, CONTROLLER):
        assert not [line for line in _lines(tmp_path / name) if line.get("segment") == FIRST]


def test_a_refused_start_trims_nothing(tmp_path):
    # Steps past the checkpoint's: a start that reached the trim would set them aside.
    _tagged_histories(tmp_path, [0, 3, 6, 9, 12])
    _bare_checkpoint(tmp_path, 7, {"lineage": [[FIRST, 0]]})
    before = {name: (tmp_path / name).read_bytes() for name in (VALIDATION, CONTROLLER)}
    refused = _resume(tmp_path, 7)

    def refuse():
        raise ValueError("records another split")

    refused._enter_validation_split = refuse
    with pytest.raises(ValueError, match="another split"):
        _start(refused)
    assert {name: (tmp_path / name).read_bytes() for name in (VALIDATION, CONTROLLER)} == before


def test_a_trim_that_fails_warns_and_the_run_goes_on(tmp_path, monkeypatch):
    _old_records(tmp_path / VALIDATION, [0, 3])
    real_replace = os.replace

    def replace(src, dst):
        if os.path.basename(dst) == VALIDATION:
            raise PermissionError("denied")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    run = _start(_Run(tmp_path, steps=5))
    failed = [w for w in _warnings(run) if str(tmp_path / VALIDATION) in w]
    assert failed and "PermissionError" in failed[0]
    records = _lines(tmp_path / VALIDATION)
    assert [r.get("old") for r in records[:2]] == [0, 1]
    assert [r["segment"] for r in records[2:]] == [run._segment] * 3


def test_a_resumed_controller_log_matches_the_run_that_never_stopped_in_one_folder(tmp_path):
    (tmp_path / "unbroken").mkdir()
    (tmp_path / "run").mkdir()
    _start(_Run(tmp_path / "unbroken"))
    _start(_Run(tmp_path / "run", keep=(7,)))
    _start(_resume(tmp_path / "run", 7))

    def decisions(out):
        return _without_segment([line for line in read_decisions(str(out))[0] if "action" in line])

    assert decisions(tmp_path / "run") == decisions(tmp_path / "unbroken")
    lines = read_decisions(str(tmp_path / "run"))[0]
    events = [i for i, line in enumerate(lines) if "event" in line]
    assert len(events) == 1 and lines[events[0]]["step"] == 7
    last_kept = max(i for i, line in enumerate(lines) if "action" in line and line["step"] <= 7)
    assert events[0] > last_kept


def _checkpoint_by(route, out):
    """The folder each resume route starts from: a periodic save (resume, crash auto-resume),
    a soft stop's, and the save before an adaptive rebuild's relaunch."""
    if route == "soft stop":
        _start(_Run(out, steps=10), stop_at=7)
        return 6
    _start(_Run(out, steps=10, keep=(4,)))
    return 4


@pytest.mark.parametrize("route", [None, "resume", "soft stop", "rebuild relaunch"])
def test_every_start_passes_the_trim_before_its_first_pass(tmp_path, monkeypatch, route):
    run = _Run(tmp_path, steps=10) if route is None else _resume(tmp_path, _checkpoint_by(route, tmp_path), steps=10)
    order = []
    real_trim, real_pass = run_history.trim_history, validation_pass.run_validation_pass

    def trim(*args, **kwargs):
        order.append("trim")
        return real_trim(*args, **kwargs)

    def measured(*args, **kwargs):
        order.append("pass")
        return real_pass(*args, **kwargs)

    monkeypatch.setattr(run_history, "trim_history", trim)
    monkeypatch.setattr(validation_pass, "run_validation_pass", measured)
    _start(run)
    assert "trim" in order and "pass" in order
    assert order.index("trim") < order.index("pass")


def test_a_resume_from_a_final_checkpoint_records_the_old_end_as_its_first_step(tmp_path):
    first = _start(_Run(tmp_path, steps=10))
    second = _start(_resume_from(tmp_path, "final", steps=16))

    records = _lines(tmp_path / VALIDATION)
    assert [r["step"] for r in records] == [0, 3, 6, 9, 12, 15]
    assert [r["segment"] for r in records] == [first._segment] * 4 + [second._segment] * 2
    lineage = [[first._segment, 0], [second._segment, 10]]
    assert [r["lineage"] for r in records if r["segment"] == second._segment] == [lineage] * 2


def test_a_soft_stop_after_the_first_step_keeps_the_pass_of_step_0(tmp_path):
    first = _start(_Run(tmp_path, steps=10), stop_at=1)
    assert (tmp_path / "checkpoint-000000").is_dir()
    second = _start(_resume_from(tmp_path, "checkpoint-000000", steps=10))

    records = _lines(tmp_path / VALIDATION)
    assert [r["step"] for r in records] == [0, 3, 6, 9]
    assert records[0]["segment"] == first._segment
    assert [r["lineage"] for r in records[1:]] == [[[first._segment, 0], [second._segment, 1]]] * 3
    assert _set_aside(tmp_path, VALIDATION) == []


def test_a_resume_event_of_a_final_checkpoint_survives_the_next_trim(tmp_path):
    _start(_Run(tmp_path, steps=10))
    second = _start(_resume_from(tmp_path, "final", steps=16, keep=(13,)))
    _start(_resume_from(tmp_path, "checkpoint-000013", steps=16))

    events = [line for line in _lines(tmp_path / CONTROLLER) if "event" in line]
    assert {"schema": 1, "event": "resume", "step": 9, "segment": second._segment} in events


def _resume_events(out):
    return [line for line in _lines(out / CONTROLLER) if line.get("event") == "resume"]


def test_a_resume_event_stays_beside_a_decision_at_the_first_step(tmp_path):
    """A run of 9 passes at step 9 on its extension; the resume event is the last trained step's."""
    _start(_Run(tmp_path, steps=9))
    second = _start(_resume_from(tmp_path, "final", steps=12, keep=(10,)))
    decisions = [line["step"] for line in _lines(tmp_path / CONTROLLER) if line.get("segment") == second._segment
                 and "event" not in line]
    assert 9 in decisions, "no decision at the first step: vacuous"
    _start(_resume_from(tmp_path, "checkpoint-000010", steps=12))

    assert {"schema": 1, "event": "resume", "step": 8, "segment": second._segment} in _resume_events(tmp_path)


def test_a_resume_past_a_lowered_end_keeps_its_resume_event(tmp_path):
    """A run of 8, resumed with 6 (nothing trains), then with 12: each resume event is at step 7."""
    _start(_Run(tmp_path, steps=8))
    shorter = _start(_resume_from(tmp_path, "final", steps=6))
    longer = _start(_resume_from(tmp_path, "final", steps=12, keep=(9,)))
    _start(_resume_from(tmp_path, "checkpoint-000009", steps=12))

    events = _resume_events(tmp_path)
    assert {"schema": 1, "event": "resume", "step": 7, "segment": shorter._segment} in events
    assert {"schema": 1, "event": "resume", "step": 7, "segment": longer._segment} in events
