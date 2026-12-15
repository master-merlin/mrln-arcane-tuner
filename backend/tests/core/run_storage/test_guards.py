"""A run folder in use is never cleaned; a folder being cleaned is never launched on."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import psutil
import pytest

from app.core.job import JobStatus
from app.core.job_manager import JobConflictError, JobManager
from app.core.run_storage.guards import live_trainer_reason


def _config(root, lora: str = "run1") -> dict:
    return {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev"}


def _run_of(mgr: JobManager, job_id: str):
    runs = mgr.storage_runs()
    return next(r for r in runs if job_id in {j.id for j in r.jobs})


class _Proc:
    def __init__(self, pid, cmdline, status="running"):
        self.info = {"pid": pid, "cmdline": cmdline}
        self._status = status

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status


def _listing(*procs):
    return lambda attrs=None: iter(procs)


@pytest.mark.parametrize(
    "status,blocked",
    [
        (JobStatus.PENDING, True),
        (JobStatus.RUNNING, True),
        (JobStatus.PAUSED, True),
        (JobStatus.COMPLETED, False),
        (JobStatus.FAILED, False),
        (JobStatus.STOPPED, False),
    ],
)
def test_an_active_job_blocks_its_folder(tmp_path, status, blocked):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = status
    with patch("app.core.job_manager.live_trainer_reason", return_value=None):
        reason = mgr.run_folder_block(_run_of(mgr, job.id))
    assert bool(reason) is blocked


def test_one_active_job_blocks_a_folder_it_shares(tmp_path):
    mgr = JobManager()
    done = mgr.create_job("flux/dev", _config(tmp_path))
    done.status = JobStatus.COMPLETED
    mgr.create_job("flux/dev", _config(tmp_path))  # pending, same folder
    with patch("app.core.job_manager.live_trainer_reason", return_value=None):
        reason = mgr.run_folder_block(_run_of(mgr, done.id))
    assert reason


@pytest.mark.parametrize(
    "listing,stored",
    [
        pytest.param("raises", set(), id="listing-raises"),
        pytest.param(
            _listing(_Proc(77, ["python", "run_trainer.py", "--config", '{"job_id": "J1"}'])),
            set(),
            id="trainer-cmdline",
        ),
        pytest.param(_listing(_Proc(4242, None)), {4242}, id="unreadable-stored-pid"),
    ],
)
def test_a_trainer_that_cant_be_shown_gone_blocks_the_folder(listing, stored):
    if listing == "raises":
        def listing(attrs=None):
            raise psutil.Error("listing failed")
    assert live_trainer_reason(["J1"], stored, process_iter=listing)


@pytest.mark.parametrize(
    "listing,stored",
    [
        pytest.param(_listing(_Proc(77, ["python", "server.py", "J1"])), set(), id="unrelated"),
        pytest.param(_listing(_Proc(9, None)), {4242}, id="unreadable-not-stored"),
        pytest.param(_listing(), {4242}, id="empty"),
        pytest.param(_listing(_Proc(4242, None, status=psutil.STATUS_ZOMBIE)), {4242}, id="zombie"),
        pytest.param(_listing(_Proc(4242, None, status=psutil.NoSuchProcess(4242))), {4242}, id="gone"),
    ],
)
def test_a_trainer_shown_gone_does_not_block(listing, stored):
    assert live_trainer_reason(["J1"], stored, process_iter=listing) is None


def _held_setup(tmp_path):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = JobStatus.COMPLETED
    run = _run_of(mgr, job.id)
    return mgr, job, run


@pytest.mark.parametrize("path", ["start_job", "restart_job", "resume_from_checkpoint", "advance_queue"])
@patch("app.core.job_manager.live_trainer_reason", return_value=None)
@patch("app.core.job_manager.plugin_manager")
def test_every_launch_path_refuses_a_held_run_folder(mock_pm, _live, tmp_path, path):
    plugin = MagicMock()
    mock_pm.get_plugin.return_value = plugin
    mgr, job, run = _held_setup(tmp_path)
    (tmp_path / "run1_dev" / "checkpoint-000100").mkdir(parents=True)
    (tmp_path / "run1_dev" / "checkpoint-000100" / "training_state.json").write_text("{}")
    with patch.object(mgr, "schedule_advance_queue"), \
            patch.object(mgr, "_require_available_definition"), \
            patch.object(mgr, "_preflight_download"):
        with mgr.hold_run_folder(run):
            if path == "advance_queue":
                job.status = JobStatus.PENDING
                with patch.object(JobManager, "_auto_queue_enabled", return_value=True):
                    mgr.advance_queue()  # must return, not loop
            else:
                if path == "start_job":
                    job.status = JobStatus.PENDING
                with pytest.raises(ValueError, match="storage cleanup"):
                    if path == "resume_from_checkpoint":
                        mgr.resume_from_checkpoint(job.id)
                    else:
                        getattr(mgr, path)(job.id)
            plugin.start_training.assert_not_called()
            assert job.status != JobStatus.RUNNING
    assert (tmp_path / "run1_dev" / "checkpoint-000100").is_dir()


@patch("app.core.job_manager.live_trainer_reason", return_value=None)
def test_releasing_a_hold_schedules_the_queue(_live, tmp_path):
    mgr, _job, run = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue") as sched:
        with mgr.hold_run_folder(run):
            sched.assert_not_called()
        sched.assert_called_once()
    assert not mgr._cleanup_holds


@patch("app.core.job_manager.live_trainer_reason", return_value=None)
def test_a_hold_is_released_when_the_body_raises(_live, tmp_path):
    mgr, _job, run = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue"):
        with pytest.raises(RuntimeError):
            with mgr.hold_run_folder(run):
                raise RuntimeError("boom")
    assert not mgr._cleanup_holds


@patch("app.core.job_manager.live_trainer_reason", return_value=None)
def test_a_job_made_pending_before_the_hold_blocks_it(_live, tmp_path):
    mgr, _job, run = _held_setup(tmp_path)  # refs gathered while only a completed job existed
    mgr.create_job("flux/dev", _config(tmp_path))  # a new pending job on the same folder
    with pytest.raises(JobConflictError):
        with mgr.hold_run_folder(run):
            pytest.fail("the hold must not be granted")
    assert not mgr._cleanup_holds


@patch("app.core.job_manager.live_trainer_reason", return_value=None)
def test_a_folder_a_launch_is_admitting_cannot_be_held(_live, tmp_path):
    mgr, _job, run = _held_setup(tmp_path)
    mgr._launching[mgr.run_folder_key(_config(tmp_path))] = 1
    with pytest.raises(JobConflictError):
        with mgr.hold_run_folder(run):
            pytest.fail("the hold must not be granted")


def test_storage_refs_take_the_live_job_over_its_row(tmp_path):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = JobStatus.PAUSED
    refs = {r.id: r for r in mgr.storage_job_refs()}
    assert refs[job.id].status == "paused"
