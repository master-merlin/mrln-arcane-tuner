"""A run folder in use is never cleaned; a folder being cleaned is never launched on."""
from __future__ import annotations

import threading
import uuid
from unittest.mock import MagicMock, patch

import psutil
import pytest

from app.core.db.repositories.job_repo import JobHistoryRepository
from app.core.job import JobStatus
from app.core.job_manager import JobConflictError, JobManager
from app.core.run_storage.guards import Trainers, live_trainer_reason, scan_trainers

NO_TRAINERS = Trainers((), frozenset(), None)
UNFINISHED = "checkpoint-000300.replaced-0123456789ab"


def _config(root, lora: str = "run1") -> dict:
    return {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev"}


@pytest.fixture
def rows(monkeypatch):
    """The storage listing reads these rows instead of the shared session database."""
    stored: list[dict] = []
    monkeypatch.setattr(JobHistoryRepository, "list_for_storage", lambda self: list(stored))
    return stored


def _run_of(mgr: JobManager, job_id: str):
    return next(r for r in mgr.storage_runs() if job_id in {j.id for j in r.jobs})


class _Proc:
    def __init__(self, pid, cmdline, status="running"):
        self.info = {"pid": pid, "cmdline": cmdline, "status": status}


def _listing(*procs):
    return lambda attrs=None: iter(procs)


def _failing(attrs=None):
    raise psutil.Error("listing failed")


@pytest.mark.parametrize(
    "status,where,blocked",
    [
        (JobStatus.PENDING, "memory", True),
        (JobStatus.RUNNING, "memory", True),
        (JobStatus.PAUSED, "memory", True),
        (JobStatus.PENDING, "row", True),
        (JobStatus.RUNNING, "row", True),
        (JobStatus.PAUSED, "row", True),
        (JobStatus.COMPLETED, "memory", False),
        (JobStatus.FAILED, "memory", False),
        (JobStatus.STOPPED, "memory", False),
    ],
)
def test_an_active_job_blocks_its_folder(tmp_path, rows, status, where, blocked):
    mgr = JobManager()
    if where == "memory":
        job = mgr.create_job("flux/dev", _config(tmp_path))
        job.status = status
        job_id = job.id
    else:
        job_id = str(uuid.uuid4())
        rows.append({"id": job_id, "status": status.value, "config": _config(tmp_path),
                     "created_at": 1.0, "pid": None, "output_dir": None})
    reason = mgr.run_folder_block(_run_of(mgr, job_id), NO_TRAINERS)
    assert bool(reason) is blocked


def test_one_active_job_blocks_a_folder_it_shares(tmp_path, rows):
    mgr = JobManager()
    done = mgr.create_job("flux/dev", _config(tmp_path))
    done.status = JobStatus.COMPLETED
    mgr.create_job("flux/dev", _config(tmp_path))  # pending, same folder
    assert mgr.run_folder_block(_run_of(mgr, done.id), NO_TRAINERS)


@pytest.mark.parametrize(
    "listing,pids",
    [
        pytest.param(_failing, set(), id="listing-raises"),
        pytest.param(
            _listing(_Proc(77, ["python", "run_trainer.py", "--config", '{"job_id": "J1"}'])),
            set(), id="trainer-cmdline",
        ),
        pytest.param(_listing(_Proc(4242, None)), {4242}, id="unreadable-held-pid"),
    ],
)
def test_a_trainer_that_cant_be_shown_gone_blocks_the_folder(listing, pids):
    assert live_trainer_reason(scan_trainers(listing), ["J1"], pids)


@pytest.mark.parametrize(
    "listing,pids",
    [
        pytest.param(_listing(_Proc(77, ["python", "server.py", "J1"])), set(), id="unrelated"),
        pytest.param(_listing(_Proc(9, None)), {4242}, id="unreadable-not-held"),
        pytest.param(_listing(), {4242}, id="empty"),
        pytest.param(_listing(_Proc(4242, None, status=psutil.STATUS_ZOMBIE)), {4242}, id="zombie"),
    ],
)
def test_a_trainer_shown_gone_does_not_block(listing, pids):
    assert live_trainer_reason(scan_trainers(listing), ["J1"], pids) is None


def test_a_pid_cleared_in_memory_still_counts_from_the_row(tmp_path, rows):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = JobStatus.STOPPED
    job.pid = None
    rows.append({"id": job.id, "status": "stopped", "config": _config(tmp_path),
                 "created_at": 1.0, "pid": 4242, "output_dir": None})
    run = _run_of(mgr, job.id)
    assert 4242 in run.jobs[0].pids
    trainers = scan_trainers(_listing(_Proc(4242, None)))
    assert mgr.run_folder_block(run, trainers)


def _held_setup(tmp_path):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = JobStatus.COMPLETED
    run_dir = tmp_path / "run1_dev"
    (run_dir / "checkpoint-000100").mkdir(parents=True)
    (run_dir / "checkpoint-000100" / "training_state.json").write_text("{}")
    (run_dir / UNFINISHED).mkdir()
    (run_dir / "keep.txt").write_text("precious")
    return mgr, job, _run_of(mgr, job.id), run_dir


@pytest.mark.parametrize("path", ["start_job", "restart_job", "resume_from_checkpoint", "advance_queue"])
@patch("app.core.job_manager.plugin_manager")
def test_every_launch_path_refuses_a_held_run_folder(mock_pm, tmp_path, rows, path):
    plugin = MagicMock()
    mock_pm.get_plugin.return_value = plugin
    mgr, job, run, run_dir = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue"), \
            patch.object(mgr, "_require_available_definition"), \
            patch.object(mgr, "_preflight_download"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            if path == "advance_queue":
                job.status = JobStatus.PENDING
                with patch.object(JobManager, "_auto_queue_enabled", return_value=True):
                    mgr.advance_queue()  # must return, not loop
            else:
                if path == "start_job":
                    job.status = JobStatus.PENDING
                with pytest.raises(ValueError, match="storage cleanup"):
                    if path == "restart_job":
                        mgr.restart_job(job.id, fresh=True)
                    else:
                        getattr(mgr, path)(job.id)
            plugin.start_training.assert_not_called()
            assert job.status != JobStatus.RUNNING
    assert (run_dir / "keep.txt").is_file()
    assert (run_dir / UNFINISHED).is_dir()
    assert not (run_dir / "checkpoint-000300").exists()


@patch("app.core.job_manager.plugin_manager")
def test_a_hold_is_refused_while_a_launch_is_admitted(mock_pm, tmp_path, rows):
    started, release = threading.Event(), threading.Event()

    def parked(config):
        started.set()
        release.wait(10)
        raise RuntimeError("launch ends here")

    mock_pm.get_plugin.return_value = MagicMock(start_training=parked)
    mgr, job, run, _ = _held_setup(tmp_path)
    job.status = JobStatus.STOPPED
    with patch.object(mgr, "_require_available_definition"), \
            patch.object(mgr, "_persist_status"), \
            patch.object(mgr, "schedule_advance_queue"):
        launcher = threading.Thread(target=lambda: pytest.raises(RuntimeError, mgr.start_job, job.id, preflight=False))
        launcher.start()
        try:
            assert started.wait(10)
            job.status = JobStatus.STOPPED  # the run looks idle: only the admission stops the hold
            with pytest.raises(JobConflictError):
                with mgr.hold_run_folder(run, NO_TRAINERS):
                    pytest.fail("the hold must not be granted")
        finally:
            release.set()
            launcher.join(10)
    assert not mgr._launching


def test_releasing_a_hold_schedules_the_queue(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue") as sched:
        with mgr.hold_run_folder(run, NO_TRAINERS):
            sched.assert_not_called()
        sched.assert_called_once()
    assert not mgr._cleanup_holds


def test_a_hold_is_released_when_the_body_raises(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue"):
        with pytest.raises(RuntimeError):
            with mgr.hold_run_folder(run, NO_TRAINERS):
                raise RuntimeError("boom")
    assert not mgr._cleanup_holds


def test_a_job_made_pending_before_the_hold_blocks_it(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)  # refs read while only a completed job existed
    mgr.create_job("flux/dev", _config(tmp_path))  # a new pending job on the same folder
    with pytest.raises(JobConflictError):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            pytest.fail("the hold must not be granted")
    assert not mgr._cleanup_holds


def test_list_for_storage_returns_every_row():
    repo = JobHistoryRepository()
    ids = [f"storage-{uuid.uuid4()}" for _ in range(3)]
    for i, job_id in enumerate(ids):
        repo.create({"id": job_id, "lora_name": "x", "definition_id": "flux/dev",
                     "status": "completed", "config": {"output_dir": "o"}, "created_at": 1.0 + i})
    found = {r["id"]: r for r in repo.list_for_storage()}
    assert set(ids) <= set(found)
    assert found[ids[0]]["config"] == {"output_dir": "o"}
