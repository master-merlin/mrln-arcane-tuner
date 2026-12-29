"""A run folder in use is never cleaned; a folder being cleaned is never launched on."""
from __future__ import annotations

import os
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
    def __init__(self, pid, cmdline, status="running", create_time=None):
        self.info = {"pid": pid, "cmdline": cmdline, "status": status, "create_time": create_time}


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


CREATED, FINISHED = 1_000.0, 2_000.0


@pytest.mark.parametrize("status", [JobStatus.STOPPED, JobStatus.COMPLETED, JobStatus.FAILED])
@pytest.mark.parametrize(
    "where,started,blocked",
    [
        ("row", None, True),  # its start can't be read: it may be the trainer
        ("row", 1_500.0, True),  # started while the job ran: it may be the trainer
        ("row", 3_000.0, False),  # started after the job ended: the pid was reused
        ("row", 500.0, False),  # older than the job: never its trainer
        ("memory", None, True),
        ("memory", 3_000.0, False),
    ],
)
def test_a_finished_jobs_unreadable_pid_blocks_until_shown_reused(tmp_path, rows, status, where, started, blocked):
    """A backend restart can mark a job stopped while its trainer lives on, so
    an unreadable recorded pid counts; one whose process began outside the
    job's lifetime is another process (the OS reuses pids) and never blocks."""
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status, job.created_at, job.finished_at = status, CREATED, FINISHED
    job.pid = 4242 if where == "memory" else None
    rows.append({"id": job.id, "status": status.value, "config": _config(tmp_path), "created_at": CREATED,
                 "finished_at": FINISHED, "pid": 4242 if where == "row" else None, "output_dir": None})
    run = _run_of(mgr, job.id)
    trainers = scan_trainers(_listing(_Proc(4242, None, create_time=started)))
    assert bool(mgr.run_folder_block(run, trainers)) is blocked


@pytest.mark.parametrize("where", ["memory", "row"])
def test_a_finish_before_the_latest_start_proves_no_reuse(tmp_path, rows, where):
    """A relaunch's trainer starts after the previous attempt's finish: that
    stale finish never shows its pid reused."""
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    rows.append({"id": job.id, "status": "stopped", "config": _config(tmp_path), "created_at": CREATED,
                 "started_at": 2_500.0, "finished_at": FINISHED, "pid": 4242, "output_dir": None})
    if where == "memory":
        job.status, job.created_at, job.started_at, job.finished_at = JobStatus.STOPPED, CREATED, 2_500.0, FINISHED
        job.pid = 4242
    else:
        mgr._jobs.pop(job.id)
    trainers = scan_trainers(_listing(_Proc(4242, None, create_time=2_600.0)))
    assert mgr.run_folder_block(_run_of(mgr, job.id), trainers)


@pytest.mark.parametrize("status", ["running", "paused"])
def test_a_hydrated_attempt_keeps_no_previous_finish(tmp_path, rows, status):
    """A row still running when the backend went down is mid-attempt: a
    finish time it holds is an earlier attempt's, never this one's."""
    mgr = JobManager()
    row = {"id": str(uuid.uuid4()), "status": status, "config": _config(tmp_path), "created_at": CREATED,
           "started_at": CREATED, "finished_at": FINISHED, "pid": 4242, "output_dir": None}
    with patch.object(mgr, "_is_trainer_process", return_value=False):
        mgr._hydrate_row(dict(row), MagicMock())
    assert mgr._jobs[row["id"]].finished_at is None
    rows.append(dict(row, status="stopped"))
    trainers = scan_trainers(_listing(_Proc(4242, None, create_time=3_000.0)))
    assert mgr.run_folder_block(_run_of(mgr, row["id"]), trainers)


@patch("app.core.job_manager.plugin_manager")
def test_a_new_attempt_clears_the_stored_finish(mock_pm, tmp_path, rows):
    mock_pm.get_plugin.return_value = MagicMock(start_training=MagicMock(return_value=MagicMock(pid=4242)))
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status, job.started_at, job.finished_at = JobStatus.STOPPED, CREATED, FINISHED
    with patch.object(mgr, "_require_available_definition"), \
            patch.object(mgr, "_persist_status") as persist, \
            patch.object(mgr, "schedule_advance_queue"), \
            patch.object(mgr, "_start_pid_watchdog"), \
            patch("app.core.job_manager.LogTailer"):
        mgr.restart_job(job.id, fresh=False)
    written = [(c.args[1], c.kwargs.get("finished_at", "absent")) for c in persist.call_args_list]
    for status in ("pending", "running"):
        assert (status, None) in written, written


@pytest.mark.parametrize("trainer", ["unreadable", "readable", "unreadable-config"])
def test_a_surviving_trainer_resuming_from_the_run_blocks_it(tmp_path, rows, trainer):
    """A stopped job of another run may still have a trainer reading its
    resume checkpoint here: that trainer counts for this run too."""
    mgr = JobManager()
    owner = mgr.create_job("flux/dev", _config(tmp_path))
    owner.status = JobStatus.COMPLETED
    source = tmp_path / "run1_dev" / "checkpoint-000100"
    source.mkdir(parents=True)
    resumer = mgr.create_job("flux/dev", dict(_config(tmp_path, "run2"), resume_from_checkpoint=str(source)))
    resumer.status, resumer.pid = JobStatus.STOPPED, 4242
    if trainer == "unreadable-config":
        mgr._jobs.pop(resumer.id)
        rows.append({"id": resumer.id, "status": "stopped", "config": "{not json", "created_at": CREATED,
                     "pid": 4242, "output_dir": None})
    if trainer == "readable":
        proc = _Proc(4242, ["python", "run_trainer.py", "--config", f'{{"job_id": "{resumer.id}"}}'])
    else:
        born = CREATED if trainer == "unreadable-config" else resumer.created_at
        proc = _Proc(4242, None, create_time=born + 10)
    assert mgr.run_folder_block(_run_of(mgr, owner.id), scan_trainers(_listing(proc)))


@pytest.mark.parametrize("trainer", ["readable", "unreadable", "listing-fails", "gone"])
def test_an_edit_never_hides_what_a_surviving_trainer_was_launched_with(tmp_path, rows, monkeypatch, trainer):
    """A stopped job's trainer may live on with the config it was launched
    with: while it may, the config stays, so the guards still see the
    checkpoint it resumes from. Once it is shown gone, the edit goes through."""
    from app.core.run_storage import guards

    mgr = JobManager()
    owner = mgr.create_job("flux/dev", _config(tmp_path))
    owner.status = JobStatus.COMPLETED
    source = tmp_path / "run1_dev" / "checkpoint-000100"
    source.mkdir(parents=True)
    launched = dict(_config(tmp_path, "run2"), resume_from_checkpoint=str(source))
    resumer = mgr.create_job("flux/dev", launched)
    resumer.status, resumer.pid = JobStatus.STOPPED, 4242
    procs = {
        "readable": [_Proc(4242, ["python", "run_trainer.py", "--config", f'{{"job_id": "{resumer.id}"}}'])],
        "unreadable": [_Proc(4242, None, create_time=resumer.created_at + 10)],
        "listing-fails": None,
        "gone": [],
    }[trainer]
    listing = _failing if procs is None else _listing(*procs)
    looked = []
    monkeypatch.setattr(guards, "trainers_of", lambda pids: looked.append(tuple(pids)) or scan_trainers(listing))
    edited = _config(tmp_path, "run3")
    if trainer == "gone":
        mgr.update_job_config(resumer.id, edited)
        assert "resume_from_checkpoint" not in resumer.config
        return
    with pytest.raises(ValueError, match="trainer|process"):
        mgr.update_job_config(resumer.id, edited)
    assert looked == [(4242,)]  # the job's own pid only, never the whole process table
    assert resumer.config["resume_from_checkpoint"] == str(source)
    trainers = scan_trainers(listing)
    assert mgr.run_folder_block(_run_of(mgr, owner.id), trainers)


def test_trainers_of_looks_at_the_given_pids_only():
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "run_trainer", "J-edit"])
    try:
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait(30)
        from app.core.run_storage.guards import trainers_of

        trainers = trainers_of([child.pid, gone.pid])
        assert trainers.error is None
        assert [pid for pid, _ in trainers.cmdlines] == [child.pid]
        assert live_trainer_reason(trainers, ["J-edit"], [child.pid, gone.pid])
        assert trainers_of([]) == Trainers((), frozenset(), None, {})
    finally:
        child.kill()
        child.wait(30)


class _AskedProc:
    """A process that answers only what it is asked for and records it."""

    def __init__(self, pid, asked, status="running", create_time=None):
        self.pid, self._asked, self._status, self._create_time = pid, asked, status, create_time

    def read(self, attrs, cmdline=None):
        for name in attrs:
            self._asked.append((self.pid, name))
        known = {"pid": self.pid, "cmdline": cmdline, "status": self._status, "create_time": self._create_time}
        self.info = {name: known[name] for name in attrs}
        return self

    def create_time(self):
        self._asked.append((self.pid, "create_time"))
        if self._create_time is None:
            raise psutil.AccessDenied(self.pid)
        return self._create_time


def test_storage_trainer_scan_asks_no_status_on_windows(monkeypatch):
    from app.core.run_storage import guards

    asked: list[tuple[int, str]] = []
    readable = _AskedProc(77, asked, create_time=1_500.0)
    zombie = _AskedProc(4242, asked, status=psutil.STATUS_ZOMBIE)

    def listing(attrs):
        return iter([readable.read(attrs, ["python", "run_trainer.py", "J1"]), zombie.read(attrs)])

    monkeypatch.setattr(guards, "ZOMBIES_EXIST", False)
    assert live_trainer_reason(scan_trainers(listing), ["J1"], {77})
    assert {name for _, name in asked} == {"pid", "cmdline"}
    # A host that has zombies: one is shown gone, so it never counts.
    monkeypatch.setattr(guards, "ZOMBIES_EXIST", True)
    assert scan_trainers(listing).unreadable == frozenset()
    assert "create_time" not in {name for _, name in asked}


@pytest.mark.parametrize("started,blocked", [(1_500.0, True), (3_000.0, False), (None, True)])
def test_storage_trainer_scan_reads_the_start_only_of_a_recorded_pid(tmp_path, rows, started, blocked):
    asked: list[tuple[int, str]] = []
    procs = [_AskedProc(pid, asked, create_time=started) for pid in (9, 4242, 11)]
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status, job.created_at, job.finished_at, job.pid = JobStatus.STOPPED, CREATED, FINISHED, 4242
    trainers = scan_trainers(lambda attrs: iter([p.read(attrs) for p in procs]))
    run = _run_of(mgr, job.id)
    reason = mgr.run_folder_block(run, trainers)
    assert reason == ("process 4242 of this run cannot be inspected and may still be alive" if blocked else None)
    assert mgr.run_folder_block(run, trainers) == reason
    assert [a for a in asked if a[1] == "create_time"] == [(4242, "create_time")]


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


def test_list_for_storage_carries_lora_files_and_datasets():
    from app.core.db.repositories.checkpoint_repo import CheckpointRepository

    repo = JobHistoryRepository()
    job_id, bare = f"storage-{uuid.uuid4()}", f"storage-{uuid.uuid4()}"
    repo.create({"id": job_id, "lora_name": "x", "definition_id": "flux/dev", "status": "completed",
                 "config": {"output_dir": "o"}, "created_at": 1.0,
                 "datasets_config": [{"dataset_name": "old"}, {"dataset_name": "older"}]})
    repo.create({"id": bare, "lora_name": "x", "definition_id": "flux/dev", "status": "completed",
                 "config": {"output_dir": "o"}, "created_at": 2.0})
    for step, lora_file in ((100, "o/x_dev/x_000100.safetensors"), (200, None)):
        CheckpointRepository().add({"job_id": job_id, "step": step, "path": "o/x_dev", "lora_file": lora_file})
    found = {r["id"]: r for r in repo.list_for_storage()}
    assert found[job_id]["lora_files"] == ["o/x_dev/x_000100.safetensors"]
    assert sorted(found[job_id]["dataset_names"]) == ["old", "older"]
    assert (found[bare]["lora_files"], found[bare]["dataset_names"]) == ([], [])


@pytest.mark.parametrize("status,blocks", [("pending", True), ("running", True), ("completed", False)])
def test_an_unreadable_active_config_blocks_every_run(tmp_path, rows, status, blocks):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    job.status = JobStatus.COMPLETED
    broken = str(uuid.uuid4())
    rows.append({"id": broken, "status": status, "config": "{not json", "created_at": 2.0,
                 "pid": None, "output_dir": None})
    refs = mgr.storage_job_refs()
    ref = next(r for r in refs if r.id == broken)
    assert ref.config == {} and ref.config_error
    assert [r.run_name for r in mgr.storage_runs(refs) if broken in {j.id for j in r.jobs}] == []
    reason = mgr.unreadable_active_reason(refs)
    assert (reason is not None) is blocks
    if blocks:
        assert broken in reason


def _pending_on(mgr: JobManager, root, lora: str):
    job = mgr.create_job("flux/dev", _config(root, lora))
    job.status = JobStatus.PENDING
    return job


def test_create_and_edit_refuse_a_held_folder(tmp_path, rows):
    mgr, _job, run, run_dir = _held_setup(tmp_path)
    other = _pending_on(mgr, tmp_path, "run2")
    with patch.object(mgr, "schedule_advance_queue"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.create_job("flux/dev", _config(tmp_path))
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.update_job_config(other.id, _config(tmp_path))
            resume = {**_config(tmp_path, "run2"),
                      "resume_from_checkpoint": str(tmp_path / "run2_dev" / ".." / "run1_dev" / "checkpoint-000100")}
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.update_job_config(other.id, resume)
    assert other.config["lora_name"] == "run2" and "resume_from_checkpoint" not in other.config
    assert sum(1 for j in mgr.list_jobs() if j.config.get("lora_name") == "run1") == 1


def test_a_job_being_admitted_cannot_be_edited(tmp_path, rows):
    mgr = JobManager()
    job = _pending_on(mgr, tmp_path, "run1")
    with mgr._admit_run_folder(job):
        with pytest.raises(ValueError, match="the job is starting"):
            mgr.update_job_config(job.id, _config(tmp_path, "run2"))
    assert job.config["lora_name"] == "run1"


@pytest.mark.parametrize("spelling", ["dotdot", "link"])
@patch("app.core.job_manager.plugin_manager")
def test_a_launch_resuming_from_a_held_folder_is_refused(mock_pm, tmp_path, rows, spelling):
    from tests.support.links import make_link

    plugin = MagicMock()
    mock_pm.get_plugin.return_value = plugin
    mgr, _job, run, run_dir = _held_setup(tmp_path)
    if spelling == "link":
        make_link("junction" if __import__("os").name == "nt" else "symlink_dir", tmp_path / "alias", run_dir)
        target = tmp_path / "alias" / "checkpoint-000100"
    else:
        target = tmp_path / "run2_dev" / ".." / "run1_dev" / "checkpoint-000100"
    other = mgr.create_job("flux/dev", {**_config(tmp_path, "run2"), "resume_from_checkpoint": str(target)})
    other.status = JobStatus.PENDING
    with pytest.raises(JobConflictError, match="is pending"):  # an active job resuming from it blocks the hold
        with mgr.hold_run_folder(run, NO_TRAINERS):
            pytest.fail("the hold must not be granted")
    other.status = JobStatus.STOPPED
    with patch.object(mgr, "schedule_advance_queue"), \
            patch.object(mgr, "_require_available_definition"), \
            patch.object(mgr, "_preflight_download"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            other.status = JobStatus.PENDING
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.start_job(other.id)
            assert mgr._claim_next_pending() is None
    plugin.start_training.assert_not_called()


def test_a_config_moved_onto_the_folder_while_the_hold_is_taken_never_shares_it(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)
    mover = _pending_on(mgr, tmp_path, "run2")
    real_keys, edits = JobManager._folder_keys, []

    def keys_then_move(config):
        keys = real_keys(config)
        if config.get("job_id") == mover.id and not edits:
            edit = threading.Thread(target=lambda: _quiet(mgr.update_job_config, mover.id, _config(tmp_path)))
            edits.append(edit)
            edit.start()
            edit.join(1)
        return keys

    with patch.object(JobManager, "_folder_keys", side_effect=keys_then_move), \
            patch.object(mgr, "schedule_advance_queue"):
        try:
            with mgr.hold_run_folder(run, NO_TRAINERS):
                for edit in edits:
                    edit.join(10)
                assert edits, "the hold never read the mover's folder keys"
                assert mover.config["lora_name"] == "run2", "an active job moved onto a held folder"
        except JobConflictError:
            pass


def _quiet(fn, *args):
    try:
        fn(*args)
    except ValueError:
        pass


def test_auto_resume_and_file_delete_refuse_a_held_folder(tmp_path, rows):
    mgr, job, run, run_dir = _held_setup(tmp_path)
    with patch.object(mgr, "schedule_advance_queue"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            assert mgr._select_resumable_checkpoint(job) == (None, [])
            outcome = mgr.delete_job(job.id, delete_files=True)
    assert outcome["files_deleted"] is False and "storage cleanup" in outcome["files_error"]
    assert (run_dir / "keep.txt").is_file()
    assert (run_dir / UNFINISHED).is_dir()
    assert not (run_dir / "checkpoint-000300").exists()


def test_an_auto_resume_deferred_by_a_hold_is_tried_once_when_it_ends(tmp_path, rows):
    mgr, job, run, _ = _held_setup(tmp_path)
    job.status = JobStatus.FAILED
    job.error = "CUDA error: device lost"
    with patch.object(JobManager, "_auto_resume_enabled", return_value=True), \
            patch.object(mgr, "_is_gpu_fault_error", return_value=True), \
            patch("app.engine.components.checkpoints.select_resumable_checkpoint",
                  return_value=(("checkpoint-000100", 100), [])), \
            patch.object(mgr, "_schedule_auto_resume") as scheduled, \
            patch.object(mgr, "schedule_advance_queue"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            assert mgr._maybe_auto_resume(job, job.error) is False
            scheduled.assert_not_called()
        scheduled.assert_called_once_with(job.id, "checkpoint-000100")
        with mgr.hold_run_folder(run, NO_TRAINERS):
            pass
    scheduled.assert_called_once()


def test_a_db_only_edit_in_flight_refuses_the_hold(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)
    stored = str(uuid.uuid4())
    rows.append({"id": stored, "status": "completed", "config": _config(tmp_path, "run2"),
                 "created_at": 1.0, "pid": None, "output_dir": None})
    entered, release = threading.Event(), threading.Event()

    def slow_write(self, job_id, config):
        entered.set()
        release.wait(10)

    target = {**_config(tmp_path, "run2"), "resume_from_checkpoint": str(tmp_path / "run1_dev" / "checkpoint-000100")}
    with patch.object(JobHistoryRepository, "get_by_id", return_value={"id": stored, "status": "completed"}), \
            patch.object(JobHistoryRepository, "update_config", slow_write):
        editor = threading.Thread(target=lambda: mgr.update_job_config(stored, target))
        editor.start()
        try:
            assert entered.wait(10)
            with pytest.raises(JobConflictError, match="starting"):
                with mgr.hold_run_folder(run, NO_TRAINERS):
                    pytest.fail("the hold must not be granted while the edit is written")
        finally:
            release.set()
            editor.join(10)
    assert not mgr._launching and not mgr._cleanup_holds


def test_a_hydrated_job_keeps_its_unreadable_stored_config(tmp_path, rows):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", {})
    job.status = JobStatus.PENDING
    rows.append({"id": job.id, "status": "pending", "config": "{not json", "created_at": 1.0,
                 "pid": None, "output_dir": None})
    ref = next(r for r in mgr.storage_job_refs() if r.id == job.id)
    assert ref.config_error
    assert job.id in (mgr.unreadable_active_reason(mgr.storage_job_refs()) or "")


def test_auto_resume_reads_the_folder_under_admission(tmp_path, rows):
    mgr, job, run, run_dir = _held_setup(tmp_path)
    real_admit = mgr._admit_run_folder

    def admit_after_a_move(j):
        j.config = _config(tmp_path, "run2")  # edited between the path read and the admission
        return real_admit(j)

    (tmp_path / "run2_dev").mkdir()
    selected = []
    with patch.object(mgr, "_admit_run_folder", side_effect=admit_after_a_move), \
            patch("app.engine.components.checkpoints.select_resumable_checkpoint",
                  side_effect=lambda folder: (selected.append(os.path.basename(folder)), (None, []))[1]):
        mgr._select_resumable_checkpoint(job)
    assert selected == ["run2_dev"], "a folder read before the admission was selected under it"


def test_a_running_job_resuming_from_the_folder_refuses_the_hold(tmp_path, rows):
    mgr, _job, run, _ = _held_setup(tmp_path)
    runner = mgr.create_job("flux/dev", {**_config(tmp_path, "run2"),
                                         "resume_from_checkpoint": str(tmp_path / "run1_dev" / "checkpoint-000100")})
    runner.status = JobStatus.RUNNING
    with pytest.raises(JobConflictError, match="is running"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            pytest.fail("the hold must not be granted")


def test_a_relative_resume_target_is_the_backend_roots(tmp_path, rows, monkeypatch):
    from app.core.run_storage import inventory

    monkeypatch.setattr(inventory, "BACKEND_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path / "..")
    mgr, _job, run, _ = _held_setup(tmp_path)
    runner = mgr.create_job("flux/dev", {**_config(tmp_path, "run2"),
                                         "resume_from_checkpoint": os.path.join("run1_dev", "checkpoint-000100")})
    runner.status = JobStatus.PENDING
    with pytest.raises(JobConflictError, match="is pending"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            pytest.fail("the hold must not be granted")


def test_a_resume_onto_a_link_into_a_held_folder_changes_nothing(tmp_path, rows):
    """The checkpoint picked in the job's own folder is a link into the held
    one: the resume is refused before its config is installed or stored."""
    from tests.support.links import make_link

    mgr, _job, run, run_dir = _held_setup(tmp_path)
    job = mgr.create_job("flux/dev", _config(tmp_path, "run2"))
    job.status = JobStatus.STOPPED
    (tmp_path / "run2_dev").mkdir()
    make_link("junction" if os.name == "nt" else "symlink_dir",
              tmp_path / "run2_dev" / "checkpoint-000200", run_dir / "checkpoint-000100")
    before = dict(job.config)
    with patch.object(mgr, "schedule_advance_queue"), \
            patch.object(mgr, "_persist_config") as persisted, \
            patch.object(mgr, "_persist_status") as status_written, \
            patch("app.engine.components.checkpoints.select_resumable_checkpoint", return_value=(None, [])), \
            patch("app.engine.components.checkpoints.checkpoint_resumable", return_value=(True, None)):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.resume_from_checkpoint(job.id, "checkpoint-000200")
    assert job.config == before
    persisted.assert_not_called()
    status_written.assert_not_called()
    assert not mgr._launching


def _resume_through_parent_step(mgr, root: str) -> str:
    job = mgr.create_job("flux/dev", {"output_dir": root, "lora_name": "A", "definition_id": "flux/dev"})
    job.status = JobStatus.STOPPED
    with patch.object(mgr, "restart_job"), patch.object(mgr, "_persist_config"), \
            patch.object(mgr, "_persist_status"), \
            patch("app.engine.components.checkpoints.select_resumable_checkpoint", return_value=(None, [])), \
            patch("app.engine.components.checkpoints.checkpoint_resumable", return_value=(True, None)):
        mgr.resume_from_checkpoint(job.id, "checkpoint-000100")
    return job.config["resume_from_checkpoint"]


@pytest.mark.parametrize("collapses", [True, False])
def test_a_resume_stores_the_path_it_validated(tmp_path, rows, monkeypatch, collapses):
    """Where the OS resolves ``..`` after a link (POSIX), the stored resume
    target and the run's root keep the spelling the filesystem resolved."""
    from app.core.run_storage import inventory

    monkeypatch.setattr(inventory, "LEXICAL_PARENT", collapses)
    (tmp_path / "out" / "alias").mkdir(parents=True)
    (tmp_path / "out" / "A_dev" / "checkpoint-000100").mkdir(parents=True)
    root = os.path.join(str(tmp_path), "out", "alias", "..")
    mgr = JobManager()
    stored = _resume_through_parent_step(mgr, root)
    validated = os.path.join(root, "A_dev", "checkpoint-000100")
    assert stored == (os.path.normpath(validated) if collapses else validated)
    run = next(r for r in mgr.storage_runs() if r.run_name == "A_dev")
    assert run.root == (os.path.abspath(root) if collapses else root)


@pytest.mark.skipif(os.name == "nt", reason="Windows collapses '..' before following a link")
def test_a_resume_through_a_root_link_and_a_parent_step_reserves_the_real_folder(tmp_path, rows):
    from tests.support.links import make_link

    real = tmp_path / "disk" / "A"
    (real / "child").mkdir(parents=True)
    (real / "A_dev" / "checkpoint-000100").mkdir(parents=True)
    (tmp_path / "out").mkdir()
    make_link("symlink_dir", tmp_path / "out" / "alias", real / "child")
    root = str(tmp_path / "out" / "alias" / "..")
    mgr = JobManager()
    stored = _resume_through_parent_step(mgr, root)
    assert os.path.realpath(stored) == os.path.realpath(real / "A_dev" / "checkpoint-000100")
    run = next(r for r in mgr.storage_runs() if r.run_name == "A_dev")
    path, refusal = mgr.contained_run_dir(run.run_dir, run.root)
    assert refusal is None and path == (real / "A_dev").resolve()


def test_a_null_definition_id_names_the_folders_the_trainer_may_write(tmp_path, rows):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", {"output_dir": str(tmp_path), "lora_name": "x", "definition_id": None})
    job.status = JobStatus.PENDING
    dirs = {os.path.basename(d) for d in JobManager.run_dirs_of_config(job.config)}
    assert "x_sdxl_base_1.0" in dirs  # the launch's default for a falsey id
    assert mgr.storage_runs() and JobManager._folder_keys(job.config)


def test_a_definition_id_that_is_no_string_is_refused_and_a_stored_one_still_lists(tmp_path, rows):
    mgr = JobManager()
    odd = {"output_dir": str(tmp_path), "lora_name": "x", "definition_id": 7}
    with pytest.raises(ValueError, match="definition_id"):
        mgr.create_job("flux/dev", odd)
    rows.append({"id": str(uuid.uuid4()), "status": "pending", "config": odd, "created_at": 1.0,
                 "pid": None, "output_dir": None})
    assert mgr.storage_runs()


@pytest.mark.parametrize("field", ["output_dir", "lora_name"])
@pytest.mark.parametrize("value", [None, 7])
def test_a_folder_naming_field_that_is_no_text_is_refused(tmp_path, rows, field, value):
    mgr = JobManager()
    with pytest.raises(ValueError, match=field):
        mgr.create_job("flux/dev", {**_config(tmp_path), field: value})
    job = mgr.create_job("flux/dev", _config(tmp_path))
    with pytest.raises(ValueError, match=field):
        mgr.update_job_config(job.id, {**_config(tmp_path), field: value})


class _Spun(BaseException):
    """Raised past ``advance_queue``'s own handler once it is plainly looping."""


def test_a_launch_that_fails_before_its_status_changes_is_tried_once_per_pass(tmp_path, rows):
    mgr = JobManager()
    for lora in ("a", "b"):
        mgr.create_job("flux/dev", _config(tmp_path, lora))
    calls = []

    def fails(job, *args):
        calls.append(job.id)
        if len(calls) > 10:
            raise _Spun
        raise RuntimeError("admission failed")

    with patch.object(JobManager, "_auto_queue_enabled", return_value=True), \
            patch.object(mgr, "_start_job_admitted", side_effect=fails):
        mgr.advance_queue()
    assert len(calls) == 2 and len(set(calls)) == 2


@pytest.mark.parametrize("lora", ["lora", "untitled"])
def test_a_job_without_naming_fields_meets_the_hold_on_each_trainer_folder(tmp_path, rows, lora):
    mgr = JobManager()
    done = mgr.create_job("flux/dev", {"output_dir": str(tmp_path), "lora_name": lora,
                                       "definition_id": "sdxl_base_1.0"})
    done.status = JobStatus.COMPLETED
    run = _run_of(mgr, done.id)
    with patch.object(mgr, "schedule_advance_queue"):
        with mgr.hold_run_folder(run, NO_TRAINERS):
            with pytest.raises(ValueError, match="storage cleanup"):
                mgr.create_job("flux/dev", {"output_dir": str(tmp_path)})
        mgr.create_job("flux/dev", {"output_dir": str(tmp_path)})
        with pytest.raises(JobConflictError, match="is pending"):
            with mgr.hold_run_folder(run, NO_TRAINERS):
                pytest.fail("the hold must not be granted")
