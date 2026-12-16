"""adapt-event routing + rebuild restart orchestration (spec §6).

The trainer talks to the backend by appending JSON lines to ``job_log.jsonl``;
``LogTailer`` reads them and ``JobManager._dispatch_log_entry`` routes them.
These tests pin the ``adapt`` branch and the rebuild handoff it feeds:

**The trainer's rebuild exit is an ordinary ``exit(0)``** — the pending
``rebuild_request`` is the ONLY thing that tells a rebuild apart from a
genuine completion, so both directions need proof (a rebuild must relaunch,
an ordinary completion must NOT be swallowed).

Fixture style mirrors ``test_job_manager.py``: a real ``JobManager`` with a
mock event loop and the DB/queue side effects patched out.
"""

import asyncio
import copy
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

import pytest
from unittest.mock import MagicMock, patch

from app.core.job import JobStatus
from app.core.job_manager import JobManager
from tests.support.failing_resolve import resolve_failing_at


def _make_config(**overrides) -> dict:
    """Minimal training config (same shape as test_job_manager.py's helper)."""
    defaults = {
        "output_dir": "outputs",
        "lora_name": "test_lora",
        "definition_id": "flux/dev",
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture
def jm_job():
    """``(manager, job, broadcasts)`` for a RUNNING job.

    Broadcasts are captured rather than awaited (the dispatcher hands them to
    the loop from the tailer thread), and the DB / queue side effects are
    patched out so the assertions are about the orchestration only.

    ``_stop_tailer`` is deliberately NOT stubbed: it is the seam that releases
    the log file before the restart rotates it, and stubbing it hides exactly
    the failure ``test_rebuild_restart_rotates_the_log_and_relaunches_once``
    exists to catch. With no tailer registered it is a no-op anyway.
    """
    mgr = JobManager()
    broadcasts: list[tuple[str, dict]] = []
    with patch("app.core.job_manager.event_manager") as mock_em, \
            patch("app.core.job_manager.asyncio.run_coroutine_threadsafe"), \
            patch.object(mgr, "_persist_status"), \
            patch.object(mgr, "_persist_config"), \
            patch.object(mgr, "schedule_advance_queue"):
        mock_em.broadcast.side_effect = (
            lambda topic, payload: broadcasts.append((topic, payload))
        )
        mgr.set_loop(MagicMock(spec=asyncio.AbstractEventLoop))
        job = mgr.create_job("flux/dev", _make_config())
        job.status = JobStatus.RUNNING
        yield mgr, job, broadcasts


def _adapt(data: dict, t: float = 1.0) -> dict:
    return {"type": "adapt", "t": t, "data": data}


def _exit(code: int, error: str | None = None, t: float = 2.0) -> dict:
    payload: dict = {"code": code}
    if error is not None:
        payload["error"] = error
    return {"type": "exit", "t": t, "data": payload}


_NARROW = {
    "step": 100, "event_index": 0, "kind": "narrow", "active_count": 5,
    "total_count": 8, "hot_count": 3, "frozen_this_event": 3,
    "reactivated_this_event": 0, "active_param_pct": 62.5,
    "earliest_active_block": 2, "top_modules": [],
}

_REBUILD = {
    "step": 100, "event_index": 1, "kind": "rebuild_request", "active_count": 1,
    "total_count": 8, "hot_count": 1, "frozen_this_event": 0,
    "reactivated_this_event": 0, "active_param_pct": 12.5,
    "earliest_active_block": 0, "top_modules": [],
    "checkpoint_dir": "checkpoint-000100",
    "keep_patterns": [r"^blocks\.0\.to_q$"],
    "rebuild_count": 1,
}


# ── adapt dispatch ───────────────────────────────────────────────────────


def test_adapt_event_appends_log_and_broadcasts(jm_job):
    """The frozen wire format the Jobs screen parses: a ``job_log`` message
    whose body is ``{"adapt": <event>}``, mirrored into ``job.logs`` so a
    reconnect re-hydrates the events it missed."""
    mgr, job, broadcasts = jm_job
    mgr._dispatch_log_entry(job.id, _adapt(_NARROW))

    expected = json.dumps({"adapt": _NARROW})
    assert job.logs == [expected]
    assert ("job_log", {
        "job_id": job.id, "message": expected, "timestamp": 1.0,
    }) in broadcasts


def test_adapt_log_buffer_is_bounded(jm_job):
    """An unbounded buffer is a real leak on a long run — the adapt branch
    caps ``job.logs`` exactly like the neighbouring ``log`` branch."""
    mgr, job, _ = jm_job
    job.logs = [f"line-{i}" for i in range(1000)]
    mgr._dispatch_log_entry(job.id, _adapt(_NARROW))
    assert len(job.logs) == 1000
    assert job.logs[0] == "line-1"   # oldest dropped, not the newest


def test_non_rebuild_adapt_event_records_no_pending(jm_job):
    """Only ``rebuild_request`` arms the interception — a narrow/probe event
    must never make the next clean exit relaunch the job."""
    mgr, job, _ = jm_job
    mgr._dispatch_log_entry(job.id, _adapt(_NARROW))
    assert job.id not in mgr._pending_rebuilds


def test_malformed_adapt_payload_is_surfaced_not_dropped(jm_job, caplog):
    """A non-dict payload can only mean the trainer's event contract changed —
    and one of these events carries the rebuild handoff. Warn; never swallow."""
    mgr, job, broadcasts = jm_job
    with caplog.at_level(logging.WARNING, logger="app.core.job_manager"):
        mgr._dispatch_log_entry(job.id, _adapt("not-a-dict"))
    assert job.logs == []
    assert not broadcasts
    assert "adapt_entry_malformed" in caplog.text


# ── rebuild handoff ──────────────────────────────────────────────────────


def test_rebuild_request_sets_pending_and_exit_zero_restarts(jm_job):
    mgr, job, _ = jm_job
    calls: list[tuple] = []
    with patch.object(mgr, "_restart_for_rebuild",
                      side_effect=lambda jid, d: calls.append((jid, d))):
        mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
        assert mgr._pending_rebuilds[job.id] == _REBUILD
        mgr._dispatch_log_entry(job.id, _exit(0))

    assert calls == [(job.id, _REBUILD)]
    assert job.status != JobStatus.COMPLETED     # a rebuild is not a finished run
    assert job.id not in mgr._pending_rebuilds   # consumed, never left behind


def test_exit_without_pending_completes_normally(jm_job):
    """Negative proof: the rebuild interception must not swallow ordinary
    completions."""
    mgr, job, _ = jm_job
    with patch.object(mgr, "_restart_for_rebuild") as restart:
        mgr._dispatch_log_entry(job.id, _exit(0))
    restart.assert_not_called()
    assert job.status == JobStatus.COMPLETED


def test_exit_nonzero_with_pending_fails_normally(jm_job):
    """A crash AFTER the rebuild announcement is an ordinary failure — and the
    pending entry must not survive to hijack a later run of the same job."""
    mgr, job, _ = jm_job
    with patch.object(mgr, "_restart_for_rebuild") as restart:
        mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
        mgr._dispatch_log_entry(job.id, _exit(1, "boom"))
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED
    assert job.error == "boom"
    assert job.id not in mgr._pending_rebuilds


def test_user_stop_wins_over_pending_rebuild(jm_job):
    """A deliberate user stop beats a rebuild the trainer announced first —
    otherwise Stop would silently relaunch the run.

    Only the RELAUNCH is this task's to suppress; how the pre-existing exit
    handler labels a stopped job's clean exit is left exactly as it was.
    """
    mgr, job, _ = jm_job
    with patch.object(mgr, "_restart_for_rebuild") as restart:
        mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
        job.status = JobStatus.STOPPED          # stop_job ran before the exit line
        mgr._dispatch_log_entry(job.id, _exit(0))
    restart.assert_not_called()
    assert job.finished_at is not None          # ended, not relaunched
    assert job.id not in mgr._pending_rebuilds


# ── restart ──────────────────────────────────────────────────────────────


def _run_with_checkpoint(mgr, tmp_path, name="checkpoint-000100"):
    run = tmp_path / "run"
    ckpt = run / name
    ckpt.mkdir(parents=True)
    (ckpt / "training_state.json").write_text("{}", encoding="utf-8")
    return str(run), str(ckpt)


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    """Poll *predicate* until true or *timeout*.

    The relaunch is deliberately handed to a worker thread (it must not run on
    the tailer's dispatch thread — see
    ``test_rebuild_restart_rotates_the_log_and_relaunches_once``), so tests
    wait for it instead of asserting synchronously.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_restart_for_rebuild_updates_config_and_relaunches(jm_job, tmp_path):
    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    relaunched: list[tuple] = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job",
                         side_effect=lambda jid, fresh: relaunched.append((jid, fresh))):
        mgr._restart_for_rebuild(job.id, _REBUILD)
        assert _wait_until(lambda: bool(relaunched))

    assert job.config["targeted_layers"] == [r"^blocks\.0\.to_q$"]
    # The RESOLVED absolute path, not the basename that arrived over the log.
    assert job.config["resume_from_checkpoint"] == os.path.abspath(ckpt)
    assert job.config["use_cached_latents"] is True
    assert job.config["use_cached_embeddings"] is True
    assert relaunched == [(job.id, False)]
    assert job.status != JobStatus.COMPLETED


def test_restart_for_rebuild_persists_the_narrowed_config(jm_job, tmp_path):
    """The relaunched process reads its config from the DB — an in-memory-only
    update would restart the run with the OLD (wide) targeted_layers."""
    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job"), \
            patch.object(mgr, "_persist_config") as persist:
        mgr._restart_for_rebuild(job.id, _REBUILD)
    persist.assert_called_once()
    persisted = persist.call_args[0][1]
    assert persisted["targeted_layers"] == [r"^blocks\.0\.to_q$"]
    assert persisted["resume_from_checkpoint"] == os.path.abspath(ckpt)


@pytest.mark.parametrize("bad_dir", [
    "..\\..\\evil",                 # windows traversal
    "../../evil",                   # posix traversal
    "checkpoint-000100/../../evil",  # traversal behind a valid-looking prefix
    "/etc/passwd",                  # absolute path
    "",                             # empty
])
def test_restart_for_rebuild_rejects_escaping_checkpoint_dir(jm_job, tmp_path, bad_dir):
    """``checkpoint_dir`` arrives in a log file — it must never escape the run
    dir, and a rejected value must FAIL the job (never fall through to a
    silent 'completed')."""
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": bad_dir})
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED
    assert "rebuild" in (job.error or "").lower()


def test_restart_for_rebuild_rejects_sibling_dir_sharing_the_run_prefix(jm_job, tmp_path):
    """Containment is resolve + commonpath, never ``startswith``: a sibling run
    whose name merely EXTENDS this run's (``…/run2`` vs ``…/run``) is OUTSIDE,
    yet passes a prefix test.

    The anchored name regex would reject this value first, so it is relaxed
    here on purpose — otherwise the containment guard behind it is never
    exercised and could silently be a prefix test. The sibling checkpoint is
    fully resumable, so only containment can reject it.
    """
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    sibling = tmp_path / "run2" / "checkpoint-000100"
    sibling.mkdir(parents=True)
    (sibling / "training_state.json").write_text("{}", encoding="utf-8")
    escaping = os.path.join("..", "run2", "checkpoint-000100")
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.core.job_manager._RESUMABLE_DIR_RE", re.compile(r"^.*$")), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": escaping})
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED


_ESCAPES = "checkpoint escapes the run dir"


def _sibling_run_checkpoint(tmp_path):
    sibling = tmp_path / "run2" / "checkpoint-000100"
    sibling.mkdir(parents=True)
    (sibling / "training_state.json").write_text("{}", encoding="utf-8")
    return sibling


def _assert_escape_rejected(job, restart):
    """Rejected by containment: a regex rejection says ``invalid checkpoint dir``."""
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED
    assert _ESCAPES in (job.error or ""), job.error


def test_restart_for_rebuild_rejects_a_dotdot_sibling_where_the_os_keeps_dotdot(
        jm_job, tmp_path, monkeypatch):
    """On POSIX a recorded path keeps its ``..`` (``anchored`` never normalises
    there), so a text comparison sees ``<run>/../run2/...`` as inside the run.
    ``LEXICAL_PARENT = False`` gives this host the POSIX reading."""
    monkeypatch.setattr("app.core.run_storage.inventory.LEXICAL_PARENT", False)
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    _sibling_run_checkpoint(tmp_path)
    escaping = os.path.join("..", "run2", "checkpoint-000100")
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.core.job_manager._RESUMABLE_DIR_RE", re.compile(r"^.*$")), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": escaping})
    _assert_escape_rejected(job, restart)


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_restart_for_rebuild_rejects_a_checkpoint_linked_into_another_run(
        jm_job, tmp_path, kind):
    """A checkpoint folder the trainer would have made by mkdir, but which is a
    link into a sibling run."""
    from tests.support.links import make_link

    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    sibling = _sibling_run_checkpoint(tmp_path)
    make_link(kind, tmp_path / "run" / "checkpoint-000200", sibling)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": "checkpoint-000200"})
    _assert_escape_rejected(job, restart)


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_restart_for_rebuild_rejects_a_checkpoint_linked_inside_its_own_run(
        jm_job, tmp_path, kind):
    """The trainer makes its checkpoint folder by mkdir: a link is never its
    own work, even one whose target sits in the same run."""
    from tests.support.links import make_link

    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    make_link(kind, tmp_path / "run" / "checkpoint-000200", Path(ckpt))
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": "checkpoint-000200"})
    _assert_escape_rejected(job, restart)


@pytest.mark.parametrize("exc", [
    OSError(13, "denied"), RuntimeError("link loop"), ValueError("embedded null"),
])
@pytest.mark.parametrize("failing", ["checkpoint", "run"])
def test_restart_for_rebuild_fails_the_job_when_the_checkpoint_cannot_be_resolved(
        jm_job, tmp_path, exc, failing):
    """A failed resolve of either side is outside, never inside: the job FAILS
    through the rejection path, and the error names what failed."""
    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    broken = Path(ckpt if failing == "checkpoint" else run_dir)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        with patch.object(Path, "resolve", resolve_failing_at(broken, exc)):
            mgr._restart_for_rebuild(job.id, _REBUILD)
    _assert_escape_rejected(job, restart)
    assert f"{type(exc).__name__}: {exc}" in job.error


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_restart_for_rebuild_accepts_a_run_under_a_linked_output_root(
        jm_job, tmp_path, kind):
    """Both sides resolve, so a run under a linked output root stays accepted,
    and every store holds the path the guard returned: the real one."""
    from tests.support.links import make_link

    mgr, job, _ = jm_job
    ckpt = tmp_path / "real" / "run" / "checkpoint-000100"
    ckpt.mkdir(parents=True)
    (ckpt / "training_state.json").write_text("{}", encoding="utf-8")
    make_link(kind, tmp_path / "out", tmp_path / "real")
    run_dir = str(tmp_path / "out" / "run")
    isfile = os.path.isfile
    checked: list[str] = []

    def recording_isfile(path):
        checked.append(os.fspath(path))
        return isfile(path)

    # A copy at write time: the mock keeps the live dict, which a later
    # in-memory correction would hide.
    persisted: list[dict] = []
    mgr._persist_config.side_effect = lambda _jid, cfg: persisted.append(copy.deepcopy(cfg))
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        with patch("app.core.job_manager.os.path.isfile", recording_isfile):
            mgr._restart_for_rebuild(job.id, _REBUILD)
        assert _wait_until(lambda: restart.call_count == 1)
    real = str(ckpt.resolve())
    # The state file is read through the guard's returned path, never the input.
    state_reads = [p for p in checked if p.endswith("training_state.json")]
    assert state_reads == [os.path.join(real, "training_state.json")]
    assert job.config["resume_from_checkpoint"] == real
    assert [cfg["resume_from_checkpoint"] for cfg in persisted] == [real]
    assert mgr._persist_status.call_args.kwargs["resumed_from"] == real


def test_restart_for_rebuild_rejects_unresumable_checkpoint(jm_job, tmp_path):
    mgr, job, _ = jm_job
    run = tmp_path / "run"
    (run / "checkpoint-000100").mkdir(parents=True)   # no training_state.json
    with patch.object(mgr, "_get_job_output_dir", return_value=str(run)), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, _REBUILD)
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED


def test_restart_for_rebuild_reports_a_missing_checkpoint_as_not_resumable(jm_job, tmp_path):
    """A checkpoint folder that is gone is not resumable, never an escape."""
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "checkpoint_dir": "checkpoint-000900"})
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED
    assert "is not resumable" in (job.error or ""), job.error
    assert _ESCAPES not in (job.error or "")


def test_restart_for_rebuild_reports_an_unreadable_checkpoint_as_unresolvable(
        jm_job, tmp_path):
    """Only a checkpoint that is not there is "missing": an access failure on
    the first read goes to the containment refusal, with its reason."""
    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    lstat = os.lstat

    def denied_lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == os.path.normcase(ckpt):
            raise PermissionError(13, "denied")
        return lstat(path, *args, **kwargs)

    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        with patch("app.core.job_manager.os.lstat", denied_lstat):
            mgr._restart_for_rebuild(job.id, _REBUILD)
    _assert_escape_rejected(job, restart)
    assert "PermissionError: [Errno 13] denied" in job.error
    assert "does not exist" not in job.error


def test_restart_for_rebuild_rejects_empty_keep_patterns(jm_job, tmp_path):
    """An empty ``targeted_layers`` means "train EVERYTHING" downstream — the
    exact inverse of a narrowing rebuild. Reject rather than relaunch wide."""
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, {**_REBUILD, "keep_patterns": []})
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED


def test_rejected_rebuild_leaves_no_pending_entry(jm_job, tmp_path):
    """End-to-end through the dispatcher: a rejected handoff fails the job and
    leaves nothing behind that a later run could trip over."""
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job") as restart:
        mgr._dispatch_log_entry(
            job.id, _adapt({**_REBUILD, "checkpoint_dir": "..\\..\\evil"}),
        )
        mgr._dispatch_log_entry(job.id, _exit(0))
    restart.assert_not_called()
    assert job.status == JobStatus.FAILED
    assert job.id not in mgr._pending_rebuilds


def test_second_rebuild_in_the_same_job_relaunches_from_the_new_checkpoint(
    jm_job, tmp_path,
):
    """rebuild → relaunch → rebuild again, on the SAME job record.

    This is the path where a leaked pending entry would actually bite: the
    first handoff must be fully consumed before the second arrives, and the
    second must resume from ITS checkpoint, not the first one's.
    """
    mgr, job, _ = jm_job
    run_dir, first = _run_with_checkpoint(mgr, tmp_path)
    second = os.path.join(run_dir, "checkpoint-000200")
    os.makedirs(second)
    with open(os.path.join(second, "training_state.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")

    relaunches: list[str] = []

    def fake_restart(job_id, fresh):
        relaunches.append(job_id)
        job.status = JobStatus.RUNNING        # a real relaunch re-enters RUNNING

    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job", side_effect=fake_restart):
        mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
        mgr._dispatch_log_entry(job.id, _exit(0))
        assert _wait_until(lambda: len(relaunches) == 1)
        assert job.config["resume_from_checkpoint"] == os.path.abspath(first)

        mgr._dispatch_log_entry(job.id, _adapt(
            {**_REBUILD, "checkpoint_dir": "checkpoint-000200",
             "keep_patterns": [r"^blocks\.1\.to_k$"], "rebuild_count": 2},
        ))
        mgr._dispatch_log_entry(job.id, _exit(0))
        assert _wait_until(lambda: len(relaunches) == 2)

    assert job.config["resume_from_checkpoint"] == os.path.abspath(second)
    assert job.config["targeted_layers"] == [r"^blocks\.1\.to_k$"]
    assert job.id not in mgr._pending_rebuilds
    assert mgr._rebuild_restarts[job.id] == 2


def test_rebuild_relaunches_are_capped_per_session(jm_job, tmp_path):
    """A backend-side budget, independent of the controller's own cap.

    The controller's counter lives in the trainer and is NOT consulted when
    the backend is replaying its own stale log lines — the runaway this bounds
    emits nothing new. Past the cap the job must FAIL with the reason, not
    relaunch again.
    """
    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    relaunches: list[str] = []

    def fake_restart(job_id, fresh):
        relaunches.append(job_id)
        job.status = JobStatus.RUNNING

    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job", side_effect=fake_restart):
        for i in range(mgr._MAX_REBUILD_RESTARTS):
            mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
            mgr._dispatch_log_entry(job.id, _exit(0))
            assert _wait_until(lambda n=i: len(relaunches) == n + 1), \
                f"relaunch {i + 1} within the cap never happened"
        # One more than the budget allows.
        mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
        mgr._dispatch_log_entry(job.id, _exit(0))

    assert len(relaunches) == mgr._MAX_REBUILD_RESTARTS   # no further relaunch
    assert job.status == JobStatus.FAILED
    assert "cap" in (job.error or "").lower()
    assert job.id not in mgr._pending_rebuilds


def test_rebuild_budget_is_cleared_by_a_fresh_restart(jm_job, tmp_path):
    """A restart-from-zero is a new session — it must not inherit a spent
    budget (mirrors how ``_auto_resume_state`` is managed)."""
    mgr, job, _ = jm_job
    mgr._rebuild_restarts[job.id] = mgr._MAX_REBUILD_RESTARTS
    job.status = JobStatus.FAILED
    with patch.object(mgr, "_get_job_output_dir", return_value=str(tmp_path / "run")), \
            patch.object(mgr, "_reconcile_active_jobs"), \
            patch.object(mgr, "start_job"):
        mgr.restart_job(job.id, fresh=True)
    assert job.id not in mgr._rebuild_restarts


def test_relaunch_failure_before_launch_fails_the_job_loudly(jm_job, tmp_path):
    """``restart_job`` raising BEFORE ``start_job`` used to leave the record
    STOPPED with no error and no broadcast — a run that vanished for no stated
    reason. It must end FAILED, with the reason, and broadcast."""
    mgr, job, broadcasts = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "restart_job", side_effect=RuntimeError("no launcher")):
        mgr._restart_for_rebuild(job.id, _REBUILD)
        assert _wait_until(lambda: job.status == JobStatus.FAILED)
    assert "no launcher" in (job.error or "")
    assert any(topic == "job_update" for topic, _ in broadcasts)


def test_relaunch_stands_down_when_the_user_intervened(jm_job, tmp_path):
    """The sibling ``_schedule_auto_resume._fire`` re-checks before firing;
    match it — a job someone else took over is no longer ours to relaunch."""
    mgr, job, _ = jm_job
    newer_tailer = MagicMock()             # the newer launch's: never retired here
    mgr._tailers[job.id] = newer_tailer
    with patch.object(mgr, "restart_job") as restart:
        job.status = JobStatus.RUNNING     # e.g. a manual relaunch got there first
        mgr._run_rebuild_restart(job.id, dict(job.config))
    restart.assert_not_called()
    assert job.status == JobStatus.RUNNING and job.finished_at is None
    newer_tailer.stop.assert_not_called()
    assert mgr._tailers[job.id] is newer_tailer


class _HeldThread:
    """A ``threading.Thread`` stand-in that holds the worker until released."""

    held: list["_HeldThread"] = []

    def __init__(self, target, args=(), **_kwargs):
        self.target, self.args = target, args

    def start(self):
        _HeldThread.held.append(self)

    def release(self):
        self.target(*self.args)


def test_relaunch_cancels_when_the_config_was_edited_after_validation(jm_job, tmp_path):
    """The checkpoint is validated on the tailer's thread and relaunched on a
    worker: the job sits STOPPED in between, where a config edit is allowed.
    An edit there that points ``resume_from_checkpoint`` at another run must
    never launch: the relaunch is bound to the config it validated.

    Cancelled, the parked run ends STOPPED for good: its finish recorded,
    persisted and broadcast, the tailer that read its exit retired, and the
    queue moved on (the watchdog never looks at a STOPPED job)."""
    mgr, job, broadcasts = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    sibling = _sibling_run_checkpoint(tmp_path)
    tailer = MagicMock()
    mgr._tailers[job.id] = tailer
    _HeldThread.held = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.core.job_manager.threading.Thread", _HeldThread), \
            patch("app.core.db.repositories.job_repo.JobHistoryRepository"), \
            patch("app.core.events.emit_entity_change", MagicMock()), \
            patch.object(mgr, "_surviving_trainer_reason", return_value=None), \
            patch.object(mgr, "restart_job") as restart:
        mgr._restart_for_rebuild(job.id, _REBUILD)
        assert len(_HeldThread.held) == 1 and job.status == JobStatus.STOPPED
        edited = {**job.config, "resume_from_checkpoint": str(sibling)}
        mgr.update_job_config(job.id, edited)
        broadcasts.clear()
        mgr.schedule_advance_queue.reset_mock()
        _HeldThread.held[0].release()
    restart.assert_not_called()
    assert job.status == JobStatus.STOPPED
    assert job.config["resume_from_checkpoint"] == str(sibling)
    assert job.finished_at is not None and job.pid is None
    tailer.stop.assert_called_once()
    assert job.id not in mgr._tailers
    mgr._persist_status.assert_any_call(job.id, "stopped", finished_at=job.finished_at)
    assert [topic for topic, _ in broadcasts] == ["job_update"]
    mgr.schedule_advance_queue.assert_called_once()


class _ResumingTailer:
    """A tailer whose ``stop()`` (the relaunch's join) lets a manual resume in.

    The resume runs on its own thread, as an API request would, and is joined
    before ``stop()`` returns: the overlap is forced, never timed.
    """

    def __init__(self, mgr, job_id, checkpoint_dir):
        self.mgr, self.job_id, self.checkpoint_dir = mgr, job_id, checkpoint_dir
        self.errors: list[BaseException] = []

    def stop(self):
        def resume():
            try:
                self.mgr.resume_from_checkpoint(self.job_id, self.checkpoint_dir)
            except Exception as exc:
                self.errors.append(exc)

        worker = threading.Thread(target=resume)
        worker.start()
        worker.join(5)


def test_a_manual_resume_during_the_relaunch_never_launches_twice(jm_job, tmp_path):
    """The relaunch holds the job's one launch from its check to its start: a
    manual resume that arrives while it joins the tailer is refused, so one
    trainer starts, from the validated checkpoint, and keeps its process."""
    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    _run_with_checkpoint(mgr, tmp_path, name="checkpoint-000200")
    launches: list[tuple[str, MagicMock]] = []

    def fake_start(job_id, *_args, **_kwargs):
        process = MagicMock(pid=4000 + len(launches))
        launches.append((job.config["resume_from_checkpoint"], process))
        job.status, job.pid = JobStatus.RUNNING, process.pid
        mgr._processes[job_id] = process

    tailer = _ResumingTailer(mgr, job.id, "checkpoint-000200")
    mgr._tailers[job.id] = tailer
    _HeldThread.held = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "_reconcile_active_jobs"), \
            patch("app.engine.components.checkpoints.checkpoint_resumable",
                  return_value=(True, "")), \
            patch.object(mgr, "start_job", side_effect=fake_start):
        with patch("app.core.job_manager.threading.Thread", _HeldThread):
            mgr._restart_for_rebuild(job.id, _REBUILD)
        _HeldThread.held[0].release()

    assert len(launches) == 1
    checkpoint, process = launches[0]
    assert checkpoint == os.path.abspath(ckpt)
    assert job.config["resume_from_checkpoint"] == os.path.abspath(ckpt)
    assert mgr._processes[job.id] is process and job.pid == process.pid
    assert job.status == JobStatus.RUNNING
    assert len(tailer.errors) == 1 and isinstance(tailer.errors[0], ValueError)


class _NotedCondition(threading.Condition):
    """A condition that notes each wait: the test knows a waiter is parked."""

    def __init__(self, lock, noted: threading.Event):
        super().__init__(lock)
        self.noted = noted

    def wait(self, timeout=None):
        self.noted.set()
        return super().wait(timeout)


def test_the_relaunch_outlasts_a_manual_resume_that_fails(jm_job, tmp_path):
    """A manual resume that holds the job's launch first, then fails on its
    checkpoint, must not strand the parked run: the relaunch waits for that
    launch to end, finds its run still parked with its validated config, and
    relaunches it, once."""
    from app.engine.components.checkpoints import CheckpointUnreadable

    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    _run_with_checkpoint(mgr, tmp_path, name="checkpoint-000200")
    checking, go, waiting = threading.Event(), threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def slow_unreadable(_path):
        checking.set()
        assert go.wait(5)
        return False, "torn"

    def manual_resume():
        try:
            mgr.resume_from_checkpoint(job.id, "checkpoint-000200")
        except Exception as exc:
            errors.append(exc)

    _HeldThread.held = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.engine.components.checkpoints.checkpoint_resumable",
                  side_effect=slow_unreadable), \
            patch.object(mgr, "restart_job") as restart:
        with patch("app.core.job_manager.threading.Thread", _HeldThread):
            mgr._restart_for_rebuild(job.id, _REBUILD)
        assert job.status == JobStatus.STOPPED and len(_HeldThread.held) == 1
        mgr._launch_released = _NotedCondition(mgr._lock, waiting)
        manual = threading.Thread(target=manual_resume)
        manual.start()
        relaunch = threading.Thread(target=_HeldThread.held[0].release)
        try:
            assert checking.wait(5)
            relaunch.start()
            assert _wait_until(lambda: waiting.is_set() or not relaunch.is_alive())
        finally:
            go.set()
            manual.join(5)
            if relaunch.ident:   # started
                relaunch.join(5)

    assert len(errors) == 1 and isinstance(errors[0], CheckpointUnreadable)
    restart.assert_called_once_with(job.id, fresh=False)


class _GatedCondition(threading.Condition):
    """Notes each wait; a woken waiter is held, the lock let go, until ``gate``."""

    def __init__(self, lock, waiting: threading.Event, gate: threading.Event):
        super().__init__(lock)
        self.waiting, self.gate = waiting, gate

    def wait(self, timeout=None):
        self.waiting.set()
        woke = super().wait(timeout)
        self.release()
        try:
            assert self.gate.wait(5)
        finally:
            self.acquire()
        return woke


def test_a_failed_manual_resume_wakes_the_relaunch_and_the_queue_yet_one_trainer_runs(
    jm_job, tmp_path,
):
    """A manual resume holds the parked job's launch; the relaunch waits for
    it and a queue pass defers to it. The resume fails: both wake. The queue
    pass takes the next job first and is still validating it when the
    relaunch takes its own job: the relaunch must see that launch as the GPU
    taken and queue its run behind it, never start a second trainer."""
    from app.engine.components.checkpoints import CheckpointUnreadable

    mgr, job, _ = jm_job
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    _run_with_checkpoint(mgr, tmp_path, name="checkpoint-000200")
    queued = mgr.create_job("flux/dev", _make_config(lora_name="queued"))
    checking, go, waiting, gate = (threading.Event() for _ in range(4))
    validating, validated = threading.Event(), threading.Event()
    errors: list[BaseException] = []
    spawned: list[str] = []

    def slow_unreadable(_path):
        checking.set()
        assert go.wait(5)
        return False, "torn"

    def manual_resume():
        try:
            mgr.resume_from_checkpoint(job.id, "checkpoint-000200")
        except Exception as exc:
            errors.append(exc)

    def validate(_definition_id):
        if threading.current_thread().name == "deferred-queue-pass":
            validating.set()
            assert validated.wait(5)

    def start_training(config):
        spawned.append(config["lora_name"])
        return MagicMock(spec=[])   # no pid: no tailer, no watchdog threads

    _HeldThread.held = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.engine.components.checkpoints.checkpoint_resumable",
                  side_effect=slow_unreadable), \
            patch("app.core.job_manager.plugin_manager") as pm, \
            patch.object(mgr, "_auto_queue_enabled", return_value=True), \
            patch.object(mgr, "_require_available_definition", side_effect=validate), \
            patch.object(mgr, "_apply_capability_allowlist", return_value=False), \
            patch.object(mgr, "_preflight_download"):
        pm.get_plugin.return_value.start_training.side_effect = start_training
        with patch("app.core.job_manager.threading.Thread", _HeldThread):
            mgr._restart_for_rebuild(job.id, _REBUILD)
        mgr._launch_released = _GatedCondition(mgr._lock, waiting, gate)
        manual = threading.Thread(target=manual_resume)
        relaunch = threading.Thread(target=_HeldThread.held[0].release)
        deferred = threading.Thread(target=mgr.advance_queue, name="deferred-queue-pass")
        try:
            manual.start()
            assert checking.wait(5)
            relaunch.start()
            assert waiting.wait(5)
            mgr.advance_queue()                 # defers to the manual resume
            assert spawned == [] and not mgr.schedule_advance_queue.called
            go.set()
            manual.join(5)
            mgr.schedule_advance_queue.assert_called_once()
            deferred.start()                    # the pass the resume's end asked for
            assert validating.wait(5)
            gate.set()                          # the relaunch takes its job now
            relaunch.join(5)
            validated.set()
            deferred.join(5)
        finally:
            for event in (go, gate, validated):
                event.set()
            for worker in (manual, relaunch, deferred):
                if worker.ident:
                    worker.join(5)

    assert len(errors) == 1 and isinstance(errors[0], CheckpointUnreadable)
    assert spawned == ["queued"]
    assert queued.status == JobStatus.RUNNING
    assert job.status == JobStatus.PENDING     # the relaunched run, queued behind it


# ── the user's own targeted_layers survive a rebuild ─────────────────────


_USER_PATTERNS = [r"^blocks\.\d+\.to_q$"]


def _rebuild_once(mgr, job, run_dir, data=None):
    """Drive one narrowing rebuild through ``_restart_for_rebuild``.

    Its relaunch worker runs to its end here: one left running would still
    hold the job's launch when the test's next launch comes."""
    _HeldThread.held = []
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch("app.core.job_manager.threading.Thread", _HeldThread), \
            patch.object(mgr, "restart_job"):
        mgr._restart_for_rebuild(job.id, data or _REBUILD)
        for worker in _HeldThread.held:
            worker.release()


def _fresh_restart(mgr, job, run_dir):
    job.status = JobStatus.FAILED
    with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
            patch.object(mgr, "_reconcile_active_jobs"), \
            patch.object(mgr, "_persist_config") as persist, \
            patch.object(mgr, "start_job"):
        mgr.restart_job(job.id, fresh=True)
    return persist


def test_fresh_restart_restores_the_users_targeted_layers(jm_job, tmp_path):
    """A rebuild overwrites ``targeted_layers`` on the PERSISTED record. The
    narrowed set is this run's machine-derived state, not user intent — a
    restart-from-zero that inherits it would constrain a full run to the
    previous run's final keep-set forever, and the original selection would be
    unrecoverable from the record."""
    mgr, job, _ = jm_job
    job.config["targeted_layers"] = list(_USER_PATTERNS)
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)

    _rebuild_once(mgr, job, run_dir)
    assert job.config["targeted_layers"] == [r"^blocks\.0\.to_q$"]  # narrowed

    persist = _fresh_restart(mgr, job, run_dir)
    assert job.config["targeted_layers"] == _USER_PATTERNS
    assert "pre_adaptive_targeted_layers" not in job.config
    assert persist.call_args[0][1]["targeted_layers"] == _USER_PATTERNS


def test_fresh_restart_after_a_rebuild_of_an_untargeted_run_clears_the_field(
    jm_job, tmp_path,
):
    """The user selected nothing, so "restore the original" means the field is
    GONE — leaving the narrowed list would silently target a run the user asked
    to train whole."""
    mgr, job, _ = jm_job
    assert "targeted_layers" not in job.config
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)

    _rebuild_once(mgr, job, run_dir)
    _fresh_restart(mgr, job, run_dir)
    assert "targeted_layers" not in job.config
    assert "pre_adaptive_targeted_layers" not in job.config


def test_only_the_first_rebuild_stashes_the_original_selection(jm_job, tmp_path):
    """Segment two must not stash segment one's already-narrowed set — that is
    how a multi-rebuild run loses the original just as thoroughly, one layer of
    indirection later."""
    mgr, job, _ = jm_job
    job.config["targeted_layers"] = list(_USER_PATTERNS)
    run_dir, _ckpt = _run_with_checkpoint(mgr, tmp_path)
    second = os.path.join(run_dir, "checkpoint-000200")
    os.makedirs(second)
    with open(os.path.join(second, "training_state.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")

    _rebuild_once(mgr, job, run_dir)
    _rebuild_once(mgr, job, run_dir, {
        **_REBUILD, "checkpoint_dir": "checkpoint-000200",
        "keep_patterns": [r"^blocks\.1\.to_k$"], "rebuild_count": 2,
    })
    assert job.config["targeted_layers"] == [r"^blocks\.1\.to_k$"]

    _fresh_restart(mgr, job, run_dir)
    assert job.config["targeted_layers"] == _USER_PATTERNS


# ── pending-rebuild entries never outlive their run ──────────────────────


def _kill_via_watchdog(mgr, job):
    """Drive the real PID watchdog through an exit-message-less death.

    ``time.sleep`` is neutralized so the watchdog's poll cadence does not make
    the test wait; everything else — the thread, the finalize block, the status
    transition — is the production path.
    """
    with patch("app.core.job_manager.time.sleep"), \
            patch.object(mgr, "_resolve_worker_pid", return_value=4242), \
            patch.object(mgr, "_trainer_tree_dead", return_value=True), \
            patch.object(mgr, "_terminate_process_tree", return_value=[]):
        mgr._start_pid_watchdog(job.id, 4242)
        assert _wait_until(lambda: job.status == JobStatus.STOPPED), \
            "the watchdog never finalized the job"


def test_hard_killed_trainer_does_not_hijack_the_next_run(jm_job, tmp_path):
    """The trainer announces a rebuild and then dies WITHOUT an exit line (TDR,
    hard kill) — the window between the two covers VRAM-peak capture, loss
    history and teardown. The watchdog finalizes the job, so nothing pops the
    pending entry, and the NEXT run of the same job would be relaunched from a
    stale checkpoint the moment it exits cleanly."""
    mgr, job, _ = jm_job
    job.pid = 4242
    mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
    assert job.id in mgr._pending_rebuilds

    _kill_via_watchdog(mgr, job)
    assert job.id not in mgr._pending_rebuilds

    # The user restarts; that run finishes for real.
    with patch.object(mgr, "_restart_for_rebuild") as restart:
        job.status = JobStatus.RUNNING
        mgr._dispatch_log_entry(job.id, _exit(0))
    restart.assert_not_called()
    assert job.status == JobStatus.COMPLETED


def test_stop_clears_a_pending_rebuild(jm_job):
    """A deliberate Stop between the announcement and the exit line ends the
    run — the exit handler's STOPPED guard suppresses THIS relaunch, but the
    entry itself must not survive to meet a later clean exit."""
    mgr, job, _ = jm_job
    job.pid = 4242
    mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
    with patch.object(mgr, "_terminate_process_tree", return_value=[]):
        mgr.stop_job(job.id)
    assert job.id not in mgr._pending_rebuilds


def test_phantom_reconcile_clears_a_pending_rebuild(jm_job):
    """The queue's self-heal is a fourth way a run ends with no exit line: it
    demotes a RUNNING job whose process is gone straight to FAILED."""
    mgr, job, _ = jm_job
    job.pid = 4242
    mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
    with patch.object(mgr, "_is_trainer_process", return_value=False):
        assert mgr._reconcile_active_jobs() == [job.id]
    assert job.id not in mgr._pending_rebuilds


def test_restart_clears_a_pending_rebuild(jm_job, tmp_path):
    """A manual relaunch of a job whose rebuild handoff was never consumed
    starts a NEW run; the old announcement is not part of it."""
    mgr, job, _ = jm_job
    mgr._dispatch_log_entry(job.id, _adapt(_REBUILD))
    job.status = JobStatus.FAILED
    with patch.object(mgr, "_get_job_output_dir", return_value=str(tmp_path / "run")), \
            patch.object(mgr, "_reconcile_active_jobs"), \
            patch.object(mgr, "start_job"):
        mgr.restart_job(job.id, fresh=False)
    assert job.id not in mgr._pending_rebuilds


def test_rebuild_restart_rotates_the_log_and_relaunches_once(jm_job, tmp_path):
    """End-to-end over a REAL ``LogTailer``: the relaunch must happen only
    after the tailer has released ``job_log.jsonl``.

    The tailer holds that file open for its whole polling loop, and
    ``restart_job`` rotates it — a rename Windows refuses while it is open.
    ``_reset_job_log_state`` swallows that failure, so a relaunch driven from
    the tailer's own dispatch thread leaves the previous run's
    ``rebuild_request`` + ``exit(0)`` lines in place for the next tailer to
    replay: the job would relaunch forever. Asserted on the bytes on disk (the
    old log is gone, a rotated copy exists, the offset was reset) plus exactly
    ONE launch.

    The rename-while-open failure is Windows-specific, so on a POSIX runner
    this test passes for a weaker reason (the rotation would have succeeded
    either way). It still pins the ordering everywhere; the relaunch cap in
    ``test_rebuild_relaunches_are_capped_per_session`` is the platform-neutral
    bound on the same runaway.
    """
    from app.core.log_tailer import LogTailer, LOG_FILENAME

    mgr, job, _ = jm_job
    run_dir, ckpt = _run_with_checkpoint(mgr, tmp_path)
    log_path = os.path.join(run_dir, LOG_FILENAME)
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(_adapt(_REBUILD)) + "\n")
        fh.write(json.dumps(_exit(0)) + "\n")

    launched: list[str] = []
    tailer = LogTailer(job.id, log_path, mgr._dispatch_log_entry, poll_interval=0.02)
    mgr._tailers[job.id] = tailer
    try:
        with patch.object(mgr, "_get_job_output_dir", return_value=run_dir), \
                patch.object(mgr, "start_job", side_effect=launched.append):
            tailer.start()
            assert _wait_until(lambda: bool(launched)), "restart never happened"
            # Give a (buggy) replay loop room to fire a second launch.
            time.sleep(0.3)
        # Asserted BEFORE the cleanup stop() below: a second stop() force-saves
        # the offset again and would recreate the file this checks is gone.
        assert launched == [job.id]                       # exactly one relaunch
        assert not os.path.exists(log_path)               # rotated, not left behind
        assert [p for p in os.listdir(run_dir) if p.startswith("job_log.")]
        assert not os.path.exists(log_path + ".offset")   # next tailer starts at 0
        assert job.config["resume_from_checkpoint"] == os.path.abspath(ckpt)
    finally:
        tailer.stop()
