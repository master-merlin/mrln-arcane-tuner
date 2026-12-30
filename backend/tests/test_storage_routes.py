"""Storage routes: run folders listed from job records, cleaned by preset after a preview.

Every test runs against its own ``JobManager``, its own tmp output root, an
empty set of database rows and an injected process table: nothing here
touches the real outputs folder, the shared session database or real
processes.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.api import storage_routes
from app.core.db.repositories.job_repo import JobHistoryRepository
from app.core.job import JobStatus
from app.core.job_manager import JobManager
from app.core.run_storage import cleanup, guards, inventory, service
from app.core.run_storage.inventory import run_id_of, run_key
from tests.support.links import make_link

RUN = "run1_dev"
LINK_DIR = "junction" if os.name == "nt" else "symlink_dir"


@pytest.fixture
def mgr(monkeypatch):
    manager = JobManager()
    manager.advance_calls = 0

    def counted():
        manager.advance_calls += 1

    monkeypatch.setattr(manager, "schedule_advance_queue", counted)
    monkeypatch.setattr(JobManager, "_auto_queue_enabled", staticmethod(lambda: False))
    monkeypatch.setattr(JobHistoryRepository, "list_for_storage", lambda self: [])
    monkeypatch.setattr(storage_routes, "get_job_manager", lambda: manager)
    monkeypatch.setattr(service, "scan_trainers", lambda: guards.scan_trainers(lambda attrs=None: iter(())))
    return manager


def _rid(job) -> str:
    """The run id of the folder the job's config names."""
    return run_id_of(run_key(JobManager.run_dir_of_config(job.config)))


def _job(mgr, root: Path, lora: str = "run1", status=JobStatus.COMPLETED, datasets=("ds1",)):
    config = {
        "output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev",
        "datasets": [{"dataset_name": d} for d in datasets],
    }
    job = mgr.create_job("flux/dev", config)
    job.status = status
    return job


def _state(run: Path, step: int | None, size: int = 1000, intact: bool = True) -> None:
    folder = run / ("final" if step is None else f"checkpoint-{step:06d}")
    folder.mkdir(parents=True)
    (folder / ("training_state.json" if intact else "other.json")).write_text("{}")
    (folder / "pad.bin").write_bytes(b"x" * (size - 2))


def _weights(run: Path, step: int | None, size: int = 100) -> None:
    tag = "final" if step is None else f"{step:06d}"
    (run / f"run1_{tag}.safetensors").write_bytes(b"x" * size)


def _fixture(root: Path, steps, final: bool = False, records=None, weights=None, states=None) -> Path:
    run = root / RUN
    run.mkdir(parents=True, exist_ok=True)
    for step in states if states is not None else steps:
        _state(run, step)
    for step in weights if weights is not None else steps:
        _weights(run, step)
    if final:
        _state(run, None)
        _weights(run, None)
    if records is not None:
        lines = [json.dumps({"step": s, "mean": m}) for s, m in records]
        (run / "validation_metrics.jsonl").write_text("\n".join(lines) + "\n")
    return run


FIX_A = list(range(100, 1001, 100))
FIX_B = list(range(100, 501, 100))
FIX_C = [250, 500, 750, 1000]
C_RECORDS = [(200, 0.50), (400, 0.30), (800, 0.40)]


def _fixture_d(root: Path) -> Path:
    return _fixture(root, [], final=True, weights=[100, 200, 400], states=[400, 500],
                    records=[(150, 0.40), (350, 0.20)])


def _fixture_e(root: Path) -> Path:
    """The newest state folder is a real format-2 save corrupted at the same size."""
    from tests.engine.test_checkpoint_truncated_resume import _save, _truncate_optimizer

    run = _fixture(root, [100], weights=[100, 200])
    _truncate_optimizer(_save(run, 200))
    return run


def _same_size(state: Path, text: str) -> None:
    """Overwrite ``state`` with ``text``, padded to its old size (a size map still matches)."""
    data = text.encode()
    state.write_bytes(data + b" " * max(0, state.stat().st_size - len(data)))


# The newest save's training_state.json as load_checkpoint can't use it.
BAD_STATES = {
    "garbage": lambda s: s.write_bytes(b"{" * s.stat().st_size),
    "array": lambda s: _same_size(s, "[1, 2]"),
    "step": lambda s: _same_size(s, json.dumps({"global_step": "x", "config": {"lora_name": "t"}})),
    "config": lambda s: _same_size(s, json.dumps({"global_step": 200, "config": "x"})),
}


def _fixture_f(root: Path, bad: str = "garbage") -> Path:
    """Two real saves; the newest one's training_state.json can't be loaded."""
    from tests.engine.test_checkpoint_truncated_resume import _save

    run = root / RUN
    run.mkdir(parents=True, exist_ok=True)
    _save(run, 100)
    BAD_STATES[bad](_save(run, 200) / "training_state.json")
    for step in (100, 200):
        _weights(run, step)
    return run


def _listing(path: Path) -> list[tuple[str, int]]:
    out = []
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            full = Path(dirpath) / name
            out.append((str(full.relative_to(path)), full.stat().st_size))
    return sorted(out)


def _preview(client, job_id, preset, **extra):
    r = client.post(f"/api/storage/runs/{job_id}/cleanup", json={"preset": preset, "dry_run": True, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _apply(client, job_id, preset, plan, **extra):
    body = {"preset": preset, "dry_run": False, "confirm_delete": [d["name"] for d in plan["delete"]],
            "plan_token": plan["plan_token"], **extra}
    return client.post(f"/api/storage/runs/{job_id}/cleanup", json=body)


def _mine(rows, *jobs):
    ids = {j.id for j in jobs}
    return [r for r in rows if {j["id"] for j in r["jobs"]} & ids]


def test_list_groups_jobs_by_run_folder_and_filters_by_dataset(client, mgr, tmp_path):
    a = _job(mgr, tmp_path, datasets=("ds1",))
    b = _job(mgr, tmp_path, datasets=("ds2",))
    c = _job(mgr, tmp_path, lora="run2", datasets=("ds2",))
    _fixture(tmp_path, [100], final=True)
    mine = _mine(client.get("/api/storage/runs").json(), a, b, c)
    assert len(mine) == 2
    run1 = next(r for r in mine if r["run_name"] == RUN)
    assert {j["id"] for j in run1["jobs"]} == {a.id, b.id}
    assert run1["exists"] is True and run1["has_final"] is True
    assert (run1["state_count"], run1["weights_count"]) == (2, 2)
    assert set(run1["datasets"]) == {"ds1", "ds2"}
    assert next(r for r in mine if r["run_name"] == "run2_dev")["exists"] is False
    only = _mine(client.get("/api/storage/runs", params={"dataset": "ds1"}).json(), a, b, c)
    assert [r["run_name"] for r in only] == [RUN]


def test_detail_lists_items_bytes_and_presets(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=C_RECORDS)
    detail = client.get(f"/api/storage/runs/{_rid(job)}").json()
    assert len(detail["items"]) == 8
    assert detail["bytes"] == 4400
    item = next(i for i in detail["items"] if i["name"] == "checkpoint-000750")
    assert (item["score"], item["score_step"]) == (0.30, 400)
    assert next(i for i in detail["items"] if i["name"] == "checkpoint-001000")["resume"] is True
    presets = {p["id"]: p for p in detail["presets"]}
    assert presets["keep_best_validation"]["available"] is True
    assert presets["keep_final"]["available"] is False and presets["keep_final"]["reason"]


def test_the_validation_preset_is_absent_without_a_metrics_file(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C)
    detail = client.get(f"/api/storage/runs/{_rid(job)}").json()
    assert "keep_best_validation" not in {p["id"] for p in detail["presets"]}


def test_a_mixed_history_makes_the_validation_preset_unavailable(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=[(400, 0.3), (200, 0.5)])
    presets = {p["id"]: p for p in client.get(f"/api/storage/runs/{_rid(job)}").json()["presets"]}
    assert presets["keep_best_validation"]["available"] is False
    assert "mixed" in presets["keep_best_validation"]["reason"]
    r = client.post(f"/api/storage/runs/{_rid(job)}/cleanup", json={"preset": "keep_best_validation"})
    assert r.status_code == 400


def test_a_dry_run_changes_nothing_on_disk(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=C_RECORDS)
    before = _listing(tmp_path)
    plan = _preview(client, _rid(job), "keep_best_validation")
    assert _listing(tmp_path) == before
    assert plan["bytes_freed"] == 2300
    assert {d["name"] for d in plan["delete"]} == {
        "checkpoint-000250", "run1_000250.safetensors",
        "checkpoint-000750", "run1_000750.safetensors", "run1_001000.safetensors",
    }
    assert plan["results"] == [] and plan["plan_token"]


def test_apply_deletes_exactly_the_previewed_items(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    (run / "samples").mkdir()
    (run / "samples" / "x.png").write_bytes(b"x" * 10)
    plan = _preview(client, _rid(job), "keep_every_nth", every_n=2)
    r = _apply(client, _rid(job), "keep_every_nth", plan, every_n=2)
    assert r.status_code == 200, r.text
    assert r.json()["bytes_freed"] == 2200
    for name in ("checkpoint-000100", "run1_000100.safetensors", "checkpoint-000300", "run1_000300.safetensors"):
        assert not (run / name).exists()
    for step in (200, 400, 500):
        assert (run / f"checkpoint-{step:06d}").is_dir()
        assert (run / f"run1_{step:06d}.safetensors").is_file()
    assert (run / "samples" / "x.png").is_file()
    assert all(res["deleted"] for res in r.json()["results"])
    assert mgr.advance_calls == 1


@pytest.mark.parametrize("change", ["added", "recreated", "moved"])
def test_apply_refuses_a_changed_plan(client, mgr, tmp_path, change):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    rid = _rid(job)
    plan = _preview(client, rid, "keep_last")
    if change == "added":
        _state(run, 600)
    elif change == "recreated":
        shutil.rmtree(run / "checkpoint-000100")
        _state(run, 100)
    else:
        # The config edit moves the job to another folder with the same items.
        job.config["lora_name"] = "run2"
        shutil.copytree(run, tmp_path / "run2_dev")
    before = _listing(tmp_path)
    r = _apply(client, rid, "keep_last", plan)
    # A run whose only job moved away is no run any more: its id is unknown.
    assert r.status_code == (404 if change == "moved" else 409), r.text
    assert _listing(tmp_path) == before


def test_apply_without_confirm_delete_or_token_is_refused(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    before = _listing(tmp_path)
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    names = [d["name"] for d in plan["delete"]]
    assert client.post(url, json={"preset": "keep_last", "dry_run": False,
                                  "plan_token": plan["plan_token"]}).status_code == 409
    assert client.post(url, json={"preset": "keep_last", "dry_run": False,
                                  "confirm_delete": names}).status_code == 409
    assert _listing(tmp_path) == before


def test_apply_checks_the_block_itself(client, mgr, tmp_path):
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(done), "keep_last")
    _job(mgr, tmp_path, status=JobStatus.PENDING)
    before = _listing(tmp_path)
    r = _apply(client, _rid(done), "keep_last", plan)
    assert r.status_code == 409
    assert "pending" in r.json()["detail"]
    assert _listing(tmp_path) == before


def test_a_blocked_dry_run_reports_the_reason(client, mgr, tmp_path):
    _job(mgr, tmp_path, status=JobStatus.RUNNING)
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(done), "keep_last")
    assert plan["blocked"] and "running" in plan["blocked"]
    assert client.get(f"/api/storage/runs/{_rid(done)}").json()["blocked"]


@pytest.mark.parametrize("kind", ["symlink_dir", "symlink_file", "junction"])
def test_a_linked_item_is_never_followed_counted_or_deleted(client, mgr, tmp_path, kind):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, [100])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 5000)
    if kind == "symlink_file":
        name, target = "run1_000200.safetensors", outside / "big.bin"
    else:
        name, target = "checkpoint-000200", outside
    make_link(kind, run / name, target)
    plan = _preview(client, _rid(job), "delete_all")
    assert {"name": name, "reason": "link"} in plan["keep"]
    assert plan["bytes_freed"] == 1100
    r = _apply(client, _rid(job), "delete_all", plan)
    assert r.status_code == 200, r.text
    assert os.path.lexists(run / name)
    assert (outside / "big.bin").stat().st_size == 5000


def test_an_item_swapped_for_a_link_before_its_delete_is_skipped(client, mgr, tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, [100, 200])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.bin").write_bytes(b"x" * 10)
    plan = _preview(client, _rid(job), "keep_last")
    real_delete = service._remove_together
    swapped = []

    def swap_first(run_dir, items, *args):
        if not swapped:
            swapped.append(items[0].name)
            shutil.rmtree(run_dir / "checkpoint-000100")
            make_link(LINK_DIR, run_dir / "checkpoint-000100", outside)
        return real_delete(run_dir, items, *args)

    monkeypatch.setattr(service, "_remove_together", swap_first)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    assert res["checkpoint-000100"]["deleted"] is False and res["checkpoint-000100"]["error"]
    assert (outside / "keep.bin").is_file()
    assert not (run / "run1_000100.safetensors").exists()


@pytest.mark.parametrize("replacement", ["plain", "link"])
def test_a_run_folder_swapped_during_apply_stops_it(client, mgr, tmp_path, monkeypatch, replacement):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, FIX_B)
    other = tmp_path / "other_run"
    plan = _preview(client, _rid(job), "keep_last")
    real_remove = service.remove_tree_verified
    calls = []

    def remove_then_swap(target):
        result = real_remove(target)
        if not calls:
            calls.append(target)
            run.rename(root / "run1_dev.old")
            fresh = other if replacement == "link" else run
            _state(fresh, 300)
            if replacement == "link":
                make_link(LINK_DIR, run, other)
        return result

    monkeypatch.setattr(service, "remove_tree_verified", remove_then_swap)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert results[0]["deleted"] is True
    assert all(not x["deleted"] and "refused" in x["error"] for x in results[1:])
    target = other if replacement == "link" else run
    assert (target / "checkpoint-000300").is_dir()


def test_a_locked_item_fails_alone(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    real = service.remove_file_verified

    def locked(target):
        if "run1_000100.safetensors" in Path(target).name:  # moved aside by now
            return False, "locked by another process"
        return real(target)

    plan = _preview(client, _rid(job), "keep_last")
    monkeypatch.setattr(service, "remove_file_verified", locked)
    body = _apply(client, _rid(job), "keep_last", plan).json()
    res = {x["name"]: x for x in body["results"]}
    assert res["run1_000100.safetensors"] == {
        "name": "run1_000100.safetensors", "deleted": False, "error": "locked by another process",
    }
    assert (run / "run1_000100.safetensors").exists()
    assert not (run / "checkpoint-000100").exists()
    assert body["bytes_freed"] == 4 * 1000 + 3 * 100


def _resume_cases():
    every = ["keep_last", "keep_weights_last_state", "keep_every_nth"]
    cases = {
        "A": (lambda r: _fixture(r, FIX_A, final=True), every + ["keep_final"]),
        "B": (lambda r: _fixture(r, FIX_B), every),
        "C": (lambda r: _fixture(r, FIX_C, records=C_RECORDS), every + ["keep_best_validation"]),
        "D": (_fixture_d, every + ["keep_final", "keep_best_validation"]),
        "E": (_fixture_e, every),
        **{f"F_{bad}": (lambda r, bad=bad: _fixture_f(r, bad), every) for bad in BAD_STATES},
    }
    for fix, (build, presets) in cases.items():
        for preset in presets:
            yield pytest.param(fix, build, preset, id=f"{fix}-{preset}")


@pytest.mark.parametrize("fix,build,preset", list(_resume_cases()))
def test_resume_still_selects_a_checkpoint_after_each_preset(client, mgr, tmp_path, fix, build, preset):
    from app.engine.components.checkpoints import select_resumable_checkpoint

    job = _job(mgr, tmp_path)
    run = build(tmp_path)
    before = select_resumable_checkpoint(run)[0]
    assert before is not None
    extra = {"every_n": 2} if preset == "keep_every_nth" else {}
    r = _apply(client, _rid(job), preset, _preview(client, _rid(job), preset, **extra), **extra)
    assert r.status_code == 200, r.text
    after = select_resumable_checkpoint(run)[0]
    assert after is not None and after == before
    if fix == "E":
        assert after == ("checkpoint-000100", 100)
    if fix.startswith("F_"):
        # The trainer's own selection is untouched (it still names the newest
        # save); cleanup keeps that unloadable save as a problem and keeps the
        # newest save the trainer could really load.
        from app.engine.components.checkpoints import CheckpointManager

        assert (run / "checkpoint-000200").is_dir()
        assert CheckpointManager(str(run)).load_checkpoint(str(run / "checkpoint-000100")).global_step == 100


def test_routes_run_on_the_storage_executor(client, mgr, monkeypatch):
    names = []
    monkeypatch.setattr(service, "list_runs", lambda dataset=None, *, manager, sizes=False: names.append(
        threading.current_thread().name) or [])
    assert client.get("/api/storage/runs").status_code == 200
    assert names and names[0].startswith("run-storage")


def test_a_fifth_concurrent_scan_is_refused(client, mgr):
    taken = 0
    try:
        for _ in range(4):
            assert storage_routes._in_flight.acquire(blocking=False)
            taken += 1
        r = client.get("/api/storage/runs")
        assert r.status_code == 503
        assert r.json()["error_code"]
    finally:
        for _ in range(taken):
            storage_routes._in_flight.release()


@pytest.mark.parametrize("dry_run", [True, False])
def test_storage_busy_refusal_has_its_own_error_code(client, mgr, tmp_path, monkeypatch, dry_run):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    before = _listing(run)
    monkeypatch.setattr(storage_routes, "_in_flight", threading.BoundedSemaphore(1))
    with storage_routes._in_flight:
        r = client.post(f"/api/storage/runs/{_rid(job)}/cleanup", json={"preset": "delete_all", "dry_run": dry_run})
    assert (r.status_code, r.json()["error_code"]) == (503, "STORAGE_BUSY")
    assert r.json()["detail"] == "Storage is busy; try again shortly"
    assert _listing(run) == before


def test_a_cancelled_request_keeps_its_slot_until_its_work_ends():
    """The slot follows the executor work, not the coroutine awaiting it."""
    entered, release = threading.Event(), threading.Event()

    def parked():
        entered.set()
        release.wait(10)

    async def scenario():
        task = asyncio.ensure_future(storage_routes._run(parked))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        taken = 0
        try:
            for _ in range(3):
                assert storage_routes._in_flight.acquire(blocking=False)
                taken += 1
            with pytest.raises(HTTPException) as refused:
                await storage_routes._run(lambda: None)
            assert refused.value.status_code == 503
        finally:
            release.set()
            for _ in range(taken):
                storage_routes._in_flight.release()

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while storage_routes._in_flight._value < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert storage_routes._in_flight._value == 4, "the slot never came back after the work ended"


def test_cancelled_requests_still_queued_give_their_slots_back():
    """Both workers busy: two more requests wait in the executor's queue and
    are cancelled there; their work never runs, yet their slots return."""
    started, release = threading.Semaphore(0), threading.Event()

    def parked():
        started.release()
        release.wait(10)

    async def scenario():
        running = [asyncio.ensure_future(storage_routes._run(parked)) for _ in range(2)]
        for _ in range(2):
            while not started.acquire(blocking=False):
                await asyncio.sleep(0.01)
        queued = [asyncio.ensure_future(storage_routes._run(parked)) for _ in range(2)]
        await asyncio.sleep(0.05)
        for task in queued:
            task.cancel()
        await asyncio.gather(*queued, return_exceptions=True)
        release.set()
        await asyncio.gather(*running)

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while storage_routes._in_flight._value < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert storage_routes._in_flight._value == 4, "a cancelled queued request kept its slot"


def test_storage_apply_while_another_runs_has_its_own_error_code(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "delete_all")
    before = _listing(run)
    with storage_routes._apply_lock:
        r = _apply(client, _rid(job), "delete_all", plan)
    assert (r.status_code, r.json()["error_code"]) == (409, "STORAGE_CLEANUP_RUNNING")
    assert "another storage cleanup is running" in r.json()["detail"]
    assert _listing(run) == before
    # Any other conflict keeps the general code.
    r = _apply(client, _rid(job), "delete_all", {**plan, "plan_token": "x"})
    assert (r.status_code, r.json()["error_code"]) == (409, "CONFLICT")


def test_bad_requests_use_the_error_envelope(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    responses = {
        404: client.get("/api/storage/runs/no-such-job"),
        422: client.post(url, json={"preset": "keep_every_nth", "every_n": 1}),
        400: client.post(url, json={"preset": "keep_final"}),
    }
    for status, r in responses.items():
        assert r.status_code == status, r.text
        assert r.json()["error_code"]
    unknown = client.post(url, json={"preset": "keep_everything"})
    assert unknown.status_code == 422 and unknown.json()["error_code"]


def test_a_run_whose_folder_is_missing_answers_with_an_empty_plan(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    plan = _preview(client, _rid(job), "keep_final")
    assert (plan["delete"], plan["bytes_freed"]) == ([], 0)


def _rows(monkeypatch, *rows):
    monkeypatch.setattr(JobHistoryRepository, "list_for_storage", lambda self: [dict(r) for r in rows])


def _row_of(job, **extra):
    return {"id": job.id, "status": job.status.value, "config": dict(job.config), "created_at": job.created_at,
            "pid": None, "output_dir": None, "lora_files": [], "dataset_names": [], **extra}


def test_one_job_on_two_folders_opens_each_by_run_id(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path, lora="run2")  # its config moved from run1 to run2
    old = _fixture(tmp_path, [100])
    new = tmp_path / "run2_dev"
    _state(new, 200)
    (new / "run2_000200.safetensors").write_bytes(b"x" * 100)
    _rows(monkeypatch, _row_of(job, output_dir=str(old), lora_files=[str(old / "run1_000100.safetensors")]))
    rows = _mine(client.get("/api/storage/runs").json(), job)
    assert len({r["run_id"] for r in rows}) == 2
    by_name = {r["run_name"]: r for r in rows}
    assert by_name[RUN]["run_dir"] == str(old)
    for name, expected in ((RUN, {"checkpoint-000100", "run1_000100.safetensors"}),
                           ("run2_dev", {"checkpoint-000200", "run2_000200.safetensors"})):
        detail = client.get(f"/api/storage/runs/{by_name[name]['run_id']}").json()
        assert {i["name"] for i in detail["items"]} == expected


def test_an_item_replaced_after_the_token_check_is_skipped(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    real_remove = service.remove_tree_verified
    replaced = []

    def remove_then_replace(target):
        result = real_remove(target)
        if not replaced:
            replaced.append(True)
            shutil.rmtree(run / "checkpoint-000300")
            (run / "checkpoint-000300").mkdir()
            (run / "checkpoint-000300" / "new.txt").write_text("new")
        return result

    monkeypatch.setattr(service, "remove_tree_verified", remove_then_replace)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    assert res["checkpoint-000300"]["deleted"] is False
    assert "changed since the preview" in res["checkpoint-000300"]["error"]
    assert (run / "checkpoint-000300" / "new.txt").is_file()


def test_apply_checks_the_block_from_the_row(client, mgr, tmp_path, monkeypatch):
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(done), "keep_last")
    pending = dict(_row_of(done), id="row-only-job", status="pending")
    _rows(monkeypatch, _row_of(done), pending)
    before = _listing(tmp_path)
    r = _apply(client, _rid(done), "keep_last", plan)
    assert r.status_code == 409 and "is pending" in r.json()["detail"]
    assert _listing(tmp_path) == before


@pytest.mark.parametrize("field", ["output_dir", "lora_name", "definition_id"])
def test_a_stored_null_naming_field_never_breaks_the_list_or_the_detail(client, mgr, tmp_path, monkeypatch, field):
    """A row stored before the fields were checked lists like a config that
    leaves the field out."""
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, [100])
    odd = dict(_row_of(job), id="row-only-odd", config={**job.config, field: None})
    _rows(monkeypatch, _row_of(job), odd)
    r = client.get("/api/storage/runs")
    assert r.status_code == 200, r.text
    mine = [x for x in r.json() if "row-only-odd" in {j["id"] for j in x["jobs"]}]
    assert mine
    for run in mine:
        assert client.get(f"/api/storage/runs/{run['run_id']}").status_code == 200


@pytest.mark.parametrize("preset", ["delete_all", "keep_last"])
@pytest.mark.parametrize("lock", ["payload-check", "open"])
def test_a_locked_older_state_folder_never_reaches_removal(client, mgr, tmp_path, monkeypatch, preset, lock):
    """The newest save is intact, so the preview never read the older ones:
    a lock in one is found right before its removal, and it stays whole."""
    import builtins

    from app.engine.components import checkpoints

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), preset)
    assert "checkpoint-000100" in {d["name"] for d in plan["delete"]}
    locked = run / "checkpoint-000100"
    if lock == "payload-check":
        real_intact = checkpoints._checkpoint_content_intact

        def intact(folder):
            if Path(folder).name == locked.name:
                raise PermissionError("optimizer.pt is locked")
            return real_intact(folder)

        monkeypatch.setattr(checkpoints, "_checkpoint_content_intact", intact)
    else:
        real_open = builtins.open

        def guarded_open(file, *args, **kwargs):
            if Path(os.fspath(file)) == locked / "pad.bin":
                raise PermissionError("pad.bin is locked")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", guarded_open)
    removed = []
    real_remove = service.remove_tree_verified
    monkeypatch.setattr(service, "remove_tree_verified", lambda t: removed.append(Path(t).name) or real_remove(t))
    r = _apply(client, _rid(job), preset, plan)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    assert res[locked.name]["deleted"] is False and "locked" in res[locked.name]["error"]
    assert locked.name not in removed
    assert _listing(locked) == [("pad.bin", 998), ("training_state.json", 2)]


def test_the_list_reads_each_jobs_folders_once(client, mgr, tmp_path, monkeypatch):
    """Which jobs act on which folder is worked out once per listing, not
    once per run: the list stays linear in the job count."""
    for n in range(1, 6):
        _job(mgr, tmp_path, lora=f"run{n}")
    refs = len(mgr.storage_job_refs())
    real, calls = JobManager._folder_keys.__func__, []
    monkeypatch.setattr(JobManager, "_folder_keys",
                        classmethod(lambda cls, config: calls.append(1) or real(cls, config)))
    r = client.get("/api/storage/runs")
    assert r.status_code == 200, r.text
    assert len(r.json()) >= 5
    assert len(calls) <= refs, f"{len(calls)} folder reads for {refs} jobs"


def test_a_save_in_use_is_removed_whole_or_not_at_all(client, mgr, tmp_path):
    """A file another reader holds open can be read, but on Windows it can't
    be deleted: the save is never left half removed."""
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    held = run / "checkpoint-000100"
    before = _listing(held)
    plan = _preview(client, _rid(job), "keep_last")
    assert held.name in {d["name"] for d in plan["delete"]}
    with open(held / "pad.bin", "rb"):
        r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    if res[held.name]["deleted"]:
        assert not os.path.lexists(held)
    else:
        assert _listing(held) == before, res[held.name]
    assert sorted(p.name for p in run.iterdir() if p.name.startswith(".")) == []


def test_the_lock_check_never_reads_through_a_link(client, mgr, tmp_path, monkeypatch):
    """A link found in a save before its removal stops it before any file of
    the save is opened or its payloads are checked."""
    import builtins

    from app.engine.components import checkpoints

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    save = run / "checkpoint-000100"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"x")
    real_lstat, stamps = service._lstat, []

    def lstat_then_link(path, fields):
        """The second stamp of the save is the removal's own check: right
        after it, a link appears inside (the save's own stamp unchanged)."""
        result = real_lstat(path, fields)
        if path is not None and Path(path) == save and fields == service.STAMP:
            stamps.append(result)
            if len(stamps) == 2:
                st = save.stat()
                make_link(LINK_DIR, save / "linked", outside)
                os.utime(save, ns=(st.st_atime_ns, st.st_mtime_ns))
        return result

    monkeypatch.setattr(service, "_lstat", lstat_then_link)
    checked, opened = [], []
    real_intact, real_open = checkpoints._checkpoint_content_intact, builtins.open
    monkeypatch.setattr(checkpoints, "_checkpoint_content_intact",
                        lambda f: checked.append(Path(f).name) or real_intact(f))

    def spy_open(file, *args, **kwargs):
        opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    r = _apply(client, _rid(job), "keep_last", plan)
    monkeypatch.setattr(builtins, "open", real_open)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    assert res[save.name]["deleted"] is False and "link" in res[save.name]["error"]
    assert save.name not in checked
    assert not [p for p in opened if str(save) in str(p) or str(outside) in str(p)]
    assert (outside / "secret.bin").is_file()


@pytest.mark.parametrize("proc", ["readable", "unreadable"])
def test_a_stopped_resumers_live_trainer_blocks_the_apply(client, mgr, tmp_path, monkeypatch, proc):
    """A stopped job of another run whose trainer survives still reads its
    resume checkpoint here: the apply is refused and nothing is removed."""
    done = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(done), "delete_all")
    resumer = mgr.create_job("flux/dev", {"output_dir": str(tmp_path), "lora_name": "run2", "definition_id": "flux/dev",
                                          "resume_from_checkpoint": str(run / "checkpoint-000100")})
    resumer.status, resumer.pid = JobStatus.STOPPED, 4242
    info = ({"pid": 4242, "cmdline": ["python", "run_trainer.py", resumer.id], "status": "running", "create_time": None}
            if proc == "readable" else
            {"pid": 4242, "cmdline": None, "status": "running", "create_time": resumer.created_at + 1})
    listing = [type("P", (), {"info": info})()]
    monkeypatch.setattr(service, "scan_trainers", lambda: guards.scan_trainers(lambda attrs=None: iter(listing)))
    removed = []
    monkeypatch.setattr(service, "remove_tree_verified", lambda target: removed.append(target) or (True, None))
    r = _apply(client, _rid(done), "delete_all", plan)
    assert r.status_code == 409, r.text
    assert removed == [] and (run / "checkpoint-000100").is_dir()


@pytest.mark.parametrize("status", ["pending", "running", "paused"])
def test_a_row_only_job_resuming_from_the_run_blocks_every_surface(client, mgr, tmp_path, monkeypatch, status):
    """A job known only from its row, writing to another run while resuming
    from this one, blocks the list, the detail, the preview and the apply."""
    done = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(done), "delete_all")
    assert "checkpoint-000100" in {d["name"] for d in plan["delete"]}
    resumer = {"id": "row-only-resumer", "status": status, "created_at": 1.0, "pid": None, "output_dir": None,
               "config": {"output_dir": str(tmp_path), "lora_name": "run2", "definition_id": "flux/dev",
                          "resume_from_checkpoint": str(run / "checkpoint-000100")},
               "lora_files": [], "dataset_names": []}
    _rows(monkeypatch, _row_of(done), resumer)
    assert _mine(client.get("/api/storage/runs").json(), done)[0]["blocked"]
    assert client.get(f"/api/storage/runs/{_rid(done)}").json()["blocked"]
    assert _preview(client, _rid(done), "delete_all")["blocked"]
    before = _listing(tmp_path)
    r = _apply(client, _rid(done), "delete_all", plan)
    assert r.status_code == 409 and f"is {status}" in r.json()["detail"]
    assert _listing(tmp_path) == before


def test_apply_refuses_a_wrong_confirm_or_token(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    other = _preview(client, _rid(job), "keep_weights_last_state")
    names = [d["name"] for d in plan["delete"]]
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    before = _listing(tmp_path)
    for confirm, token in ((names + ["run1_000500.safetensors"], plan["plan_token"]),
                           (names[1:], plan["plan_token"]), (names, other["plan_token"])):
        body = {"preset": "keep_last", "dry_run": False, "confirm_delete": confirm, "plan_token": token}
        assert client.post(url, json=body).status_code == 409
    assert _listing(tmp_path) == before


def test_apply_after_the_folder_vanished_is_refused(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    shutil.rmtree(run)
    assert _apply(client, _rid(job), "keep_last", plan).status_code == 409


def test_an_unlistable_folder_is_refused_and_named(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    real = os.scandir

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) == os.path.normcase(str(run)):
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    row = _mine(client.get("/api/storage/runs").json(), job)[0]
    assert "Access is denied" in row["blocked"]
    r = client.get(f"/api/storage/runs/{_rid(job)}")
    assert r.status_code == 409 and "Access is denied" in r.json()["detail"]
    r = client.post(f"/api/storage/runs/{_rid(job)}/cleanup", json={"preset": "keep_last"})
    assert r.status_code == 409


def test_every_n_belongs_to_its_preset(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    for body in ({"preset": "keep_every_nth"}, {"preset": "keep_last", "every_n": 2}):
        r = client.post(url, json=body)
        assert r.status_code == 422 and r.json()["error_code"], body


def test_a_resume_target_set_before_the_hold_is_kept(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    other = _job(mgr, tmp_path, lora="run2")
    plan = _preview(client, _rid(job), "keep_last")
    assert "checkpoint-000100" in {d["name"] for d in plan["delete"]}
    real_hold = mgr.hold_run_folder

    def hold_after_a_resume_is_set(*args, **kwargs):
        other.config["resume_from_checkpoint"] = str(run / "checkpoint-000100")
        return real_hold(*args, **kwargs)

    monkeypatch.setattr(mgr, "hold_run_folder", hold_after_a_resume_is_set)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 409, r.text
    assert (run / "checkpoint-000100").is_dir()


def test_detail_and_preview_carry_an_items_problem(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    real = os.scandir
    locked = os.path.normcase(str(run / "checkpoint-000200"))

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) == locked:
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    items = {i["name"]: i for i in client.get(f"/api/storage/runs/{_rid(job)}").json()["items"]}
    assert items["checkpoint-000200"]["problem"].startswith("unreadable:")
    assert items["checkpoint-000200"]["bytes"] == 0
    keep = {k["name"]: k["reason"] for k in _preview(client, _rid(job), "delete_all")["keep"]}
    assert keep["checkpoint-000200"].startswith("unreadable:")


def test_delete_all_keeps_a_state_folder_whose_check_hit_a_lock(client, mgr, tmp_path, monkeypatch):
    import app.engine.components.checkpoints as ckpt

    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    real = ckpt._checkpoint_content_intact

    def check(folder):
        if Path(folder).name == "checkpoint-000500":
            raise PermissionError(13, "locked", folder)
        return real(folder)

    monkeypatch.setattr(ckpt, "_checkpoint_content_intact", check)
    detail = client.get(f"/api/storage/runs/{_rid(job)}").json()
    items = {i["name"]: i for i in detail["items"]}
    assert items["checkpoint-000500"]["problem"] and items["checkpoint-000500"]["resume"] is False
    assert items["checkpoint-000400"]["resume"] is True
    plan = _preview(client, _rid(job), "delete_all")
    assert "checkpoint-000500" not in {d["name"] for d in plan["delete"]}


def test_a_locked_state_folder_a_job_resumes_from_stays_a_problem(client, mgr, tmp_path, monkeypatch):
    import app.engine.components.checkpoints as ckpt

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    referrer = _job(mgr, tmp_path, lora="run2")
    referrer.config["resume_from_checkpoint"] = str(run / "checkpoint-000500")
    real = ckpt._checkpoint_content_intact

    def check(folder):
        if Path(folder).name == "checkpoint-000500":
            raise PermissionError(13, "locked", folder)
        return real(folder)

    monkeypatch.setattr(ckpt, "_checkpoint_content_intact", check)
    items = {i["name"]: i for i in client.get(f"/api/storage/runs/{_rid(job)}").json()["items"]}
    assert items["checkpoint-000500"]["problem"].startswith("unreadable:")
    plan = _preview(client, _rid(job), "delete_all")
    assert "checkpoint-000500" not in {d["name"] for d in plan["delete"]}
    _apply(client, _rid(job), "delete_all", plan)
    assert (run / "checkpoint-000500").is_dir()


def _deny_state_read(monkeypatch, folder: Path) -> None:
    """``training_state.json`` of ``folder`` lists and stats, but can't be read."""
    real = Path.read_text
    denied = os.path.normcase(str(folder / "training_state.json"))

    def read_text(self, *args, **kwargs):
        if os.path.normcase(str(self)) == denied:
            raise PermissionError(13, "Access is denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


def test_a_state_record_that_cant_be_read_keeps_its_folder(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    _deny_state_read(monkeypatch, run / "checkpoint-000100")
    items = {i["name"]: i for i in client.get(f"/api/storage/runs/{_rid(job)}").json()["items"]}
    assert items["checkpoint-000100"]["problem"].startswith("unreadable:")
    plan = _preview(client, _rid(job), "delete_all")
    assert "checkpoint-000100" not in {d["name"] for d in plan["delete"]}
    _apply(client, _rid(job), "delete_all", plan)
    assert (run / "checkpoint-000100" / "training_state.json").is_file()


def test_a_state_record_denied_after_the_preview_is_not_deleted(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    real_hold = mgr.hold_run_folder

    def deny_under_the_hold(*args, **kwargs):
        _deny_state_read(monkeypatch, run / "checkpoint-000100")
        return real_hold(*args, **kwargs)

    monkeypatch.setattr(mgr, "hold_run_folder", deny_under_the_hold)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code in (200, 409), r.text
    assert (run / "checkpoint-000100" / "training_state.json").is_file()


def test_a_read_error_at_the_last_look_refuses_the_delete(client, mgr, tmp_path, monkeypatch):
    from app.core.run_storage.inventory import TreeSize

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    real = service.tree_bytes
    monkeypatch.setattr(service, "tree_bytes", lambda path: TreeSize(0, False, "denied")
                        if Path(path).name == "checkpoint-000100" else real(path))
    res = {x["name"]: x for x in _apply(client, _rid(job), "keep_last", plan).json()["results"]}
    assert res["checkpoint-000100"]["deleted"] is False and "denied" in res["checkpoint-000100"]["error"]
    assert (run / "checkpoint-000100").is_dir()


def _trained(folder: Path, lora: str, *datasets: str) -> None:
    config = {"lora_name": lora, "datasets": [{"dataset_name": d} for d in datasets]}
    (folder / "training_state.json").write_text(json.dumps({"global_step": 100, "config": config}))


def test_a_run_is_filtered_by_the_dataset_it_was_trained_on(client, mgr, tmp_path):
    job = _job(mgr, tmp_path, datasets=("B",))  # the config was edited after the training on A
    run = _fixture(tmp_path, [100])
    _trained(run / "checkpoint-000100", "run1", "A")
    assert _mine(client.get("/api/storage/runs", params={"dataset": "A"}).json(), job)
    assert not _mine(client.get("/api/storage/runs", params={"dataset": "B"}).json(), job)


def test_recorded_prefixes_reach_the_row_detail_and_apply(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path, lora="run2")
    run = tmp_path / RUN
    _state(run, 100)
    _trained(run / "checkpoint-000100", "run1")
    for name in ("run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"):
        (run / name).write_bytes(b"x" * 100)
    _rows(monkeypatch, _row_of(job, output_dir=str(run)))
    row = next(r for r in _mine(client.get("/api/storage/runs").json(), job) if r["run_name"] == RUN)
    assert (row["state_count"], row["weights_count"]) == (1, 2)
    detail = client.get(f"/api/storage/runs/{row['run_id']}").json()
    assert len(detail["items"]) == 3
    plan = _preview(client, row["run_id"], "delete_all")
    r = _apply(client, row["run_id"], "delete_all", plan)
    assert r.status_code == 200 and all(x["deleted"] for x in r.json()["results"]), r.text
    assert sorted(p.name for p in run.iterdir()) == []


def test_storage_weights_outlive_the_last_state_that_named_them(client, mgr, tmp_path, monkeypatch):
    """The job moved to another name: once the last state that recorded the
    old one is deleted, the weights beside it are still listed and counted."""
    job = _job(mgr, tmp_path, lora="run2")
    run = tmp_path / RUN
    _state(run, 100)
    _trained(run / "checkpoint-000100", "run1")
    for name in (HIGH, LOW):
        (run / name).write_bytes(b"x" * 100)
    (run / "other_000100.safetensors").write_bytes(b"x" * 100)
    _rows(monkeypatch, _row_of(job, output_dir=str(run)))
    rid = run_id_of(run_key(str(run)))
    plan = _preview(client, rid, PICK, names=["checkpoint-000100"])
    assert _apply(client, rid, PICK, plan, names=["checkpoint-000100"]).status_code == 200
    detail = client.get(f"/api/storage/runs/{rid}").json()
    assert ({i["name"] for i in detail["items"]}, detail["bytes"]) == ({HIGH, LOW}, 200)
    rows = client.get("/api/storage/runs", params={"sizes": "true"}).json()
    assert next(r for r in rows if r["run_id"] == rid)["bytes"] == 200


TRAINER_FOLDERS = ("lora_sdxl_base_1.0", "untitled_sdxl_base_1.0")


def test_a_pending_job_without_naming_fields_blocks_the_trainers_folder(client, mgr, tmp_path):
    # The trainer fills a missing lora_name and definition_id with its own
    # defaults: its checkpoints and its log go to these folders.
    pending = mgr.create_job("flux/dev", {"output_dir": str(tmp_path)})
    assert pending.status == JobStatus.PENDING
    for name in TRAINER_FOLDERS:
        _state(tmp_path / name, 100)
        _state(tmp_path / name, 200)
    rows = {r["run_name"]: r for r in _mine(client.get("/api/storage/runs").json(), pending)}
    for name in TRAINER_FOLDERS:
        assert rows[name]["exists"] and "pending" in rows[name]["blocked"], rows.keys()
        plan = _preview(client, rows[name]["run_id"], "keep_last")
        assert [d["name"] for d in plan["delete"]] == ["checkpoint-000100"]
        before = _listing(tmp_path)
        r = _apply(client, rows[name]["run_id"], "keep_last", plan)
        assert r.status_code == 409 and "pending" in r.json()["detail"], r.text
        assert _listing(tmp_path) == before


def test_an_unreadable_active_config_blocks_every_surface(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    broken = {"id": "broken-job", "status": "pending", "config": "{not json", "created_at": 9.0,
              "pid": None, "output_dir": None, "lora_files": [], "dataset_names": []}
    plan = _preview(client, _rid(job), "keep_last")
    _rows(monkeypatch, _row_of(job), broken)
    assert "broken-job" in _mine(client.get("/api/storage/runs").json(), job)[0]["blocked"]
    assert "broken-job" in client.get(f"/api/storage/runs/{_rid(job)}").json()["blocked"]
    assert "broken-job" in _preview(client, _rid(job), "keep_last")["blocked"]
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 409 and "broken-job" in r.json()["detail"]


PICK = "delete_selected"


def test_storage_selection_preview_and_apply_delete_only_the_named_items(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    names = ["checkpoint-000100", "run1_000300.safetensors"]
    before = _listing(tmp_path)
    plan = _preview(client, _rid(job), PICK, names=names)
    assert {d["name"] for d in plan["delete"]} == set(names)
    assert plan["bytes_freed"] == 1100
    assert _listing(tmp_path) == before
    r = _apply(client, _rid(job), PICK, plan, names=names)
    assert r.status_code == 200, r.text
    assert r.json()["bytes_freed"] == 1100
    assert [res["deleted"] for res in r.json()["results"]] == [True, True]
    assert {p.name for p in run.iterdir()} == {
        "checkpoint-000200", "checkpoint-000300", "checkpoint-000400", "checkpoint-000500",
        "run1_000100.safetensors", "run1_000200.safetensors", "run1_000400.safetensors", "run1_000500.safetensors",
    }


@pytest.mark.parametrize("folder", [True, False])
def test_storage_selection_of_a_missing_item_is_refused(client, mgr, tmp_path, folder):
    job = _job(mgr, tmp_path)
    if folder:
        _fixture(tmp_path, FIX_B)
    before = _listing(tmp_path)
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    for names in (["checkpoint-000999"], ["../x"], ["checkpoint-000999", "checkpoint-000100"]):
        r = client.post(url, json={"preset": PICK, "names": names})
        assert r.status_code == 409, (names, r.text)
        assert names[0] in r.json()["detail"]
    assert _listing(tmp_path) == before


def test_storage_selection_never_deletes_a_held_item(client, mgr, tmp_path):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, [100, 300])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 5000)
    make_link(LINK_DIR, run / "checkpoint-000200", outside)
    names = ["checkpoint-000200", "checkpoint-000300"]
    plan = _preview(client, _rid(job), PICK, names=names)
    assert [d["name"] for d in plan["delete"]] == ["checkpoint-000300"]
    assert {"name": "checkpoint-000200", "reason": "link"} in plan["keep"]
    r = _apply(client, _rid(job), PICK, plan, names=names)
    assert r.status_code == 200, r.text
    assert not (run / "checkpoint-000300").exists()
    assert os.path.lexists(run / "checkpoint-000200")
    assert _listing(outside) == [("big.bin", 5000)]


def test_storage_selection_marks_and_deletes_the_resume_state(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    rid = _rid(job)
    other = _preview(client, rid, PICK, names=["checkpoint-000100"])
    assert [d["resume"] for d in other["delete"]] == [False]
    whole = _preview(client, rid, "delete_all")
    assert [d["name"] for d in whole["delete"] if d["resume"]] == ["checkpoint-000500"]
    plan = _preview(client, rid, PICK, names=["checkpoint-000500"])
    assert [(d["name"], d["resume"]) for d in plan["delete"]] == [("checkpoint-000500", True)]
    assert _apply(client, rid, PICK, plan, names=["checkpoint-000500"]).status_code == 200
    assert not (run / "checkpoint-000500").exists()


def test_storage_selection_apply_refuses_a_resume_target_set_after_the_preview(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    other = _job(mgr, tmp_path, lora="run2")
    names = ["checkpoint-000100"]
    plan = _preview(client, _rid(job), PICK, names=names)
    real_hold = mgr.hold_run_folder

    def hold_after_a_resume_is_set(*args, **kwargs):
        other.config["resume_from_checkpoint"] = str(run / "checkpoint-000100")
        return real_hold(*args, **kwargs)

    monkeypatch.setattr(mgr, "hold_run_folder", hold_after_a_resume_is_set)
    r = _apply(client, _rid(job), PICK, plan, names=names)
    assert r.status_code == 409, r.text
    assert (run / "checkpoint-000100").is_dir()


def test_storage_selection_apply_refuses_an_item_changed_since_the_preview(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    names = ["run1_000300.safetensors"]
    plan = _preview(client, _rid(job), PICK, names=names)
    _weights(run, 300, size=200)
    assert _apply(client, _rid(job), PICK, plan, names=names).status_code == 409
    assert (run / names[0]).stat().st_size == 200
    plan = _preview(client, _rid(job), PICK, names=names)
    _weights(run, 600)  # not selected: the plan of the selection is the same
    assert _apply(client, _rid(job), PICK, plan, names=names).status_code == 200
    assert not (run / names[0]).exists()


def _edit_in_place(path: Path, later_ns: int = 5_000_000_000) -> None:
    """Rewrite a file at its old size, its folder untouched, as a save does in place."""
    st = path.stat()
    with open(path, "r+b") as f:
        f.write(b"y" * st.st_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + later_ns))


@pytest.mark.parametrize("nested", [False, True])
def test_storage_apply_refuses_a_same_size_edit_inside_a_state(client, mgr, tmp_path, nested):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    state = run / "checkpoint-000100"
    target = state / "adapter" / "deep.bin" if nested else state / "pad.bin"
    if nested:
        target.parent.mkdir()
        target.write_bytes(b"x" * 50)
    names = [state.name]
    plan = _preview(client, _rid(job), PICK, names=names)
    before, stamp = _listing(tmp_path), os.stat(state).st_mtime_ns
    _edit_in_place(target)
    assert (_listing(tmp_path), os.stat(state).st_mtime_ns) == (before, stamp)  # nothing else tells of it
    r = _apply(client, _rid(job), PICK, plan, names=names)
    assert r.status_code == 409, r.text
    assert _listing(tmp_path) == before
    again = _preview(client, _rid(job), PICK, names=names)
    assert _apply(client, _rid(job), PICK, again, names=names).status_code == 200
    assert not state.exists()


def test_storage_state_edited_after_the_token_check_is_skipped(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    plan = _preview(client, _rid(job), "keep_last")
    real_remove, edited = service.remove_tree_verified, []

    def remove_then_edit(target):
        if not edited:
            edited.append(True)
            _edit_in_place(run / "checkpoint-000300" / "pad.bin")
        return real_remove(target)

    monkeypatch.setattr(service, "remove_tree_verified", remove_then_edit)
    r = _apply(client, _rid(job), "keep_last", plan)
    assert r.status_code == 200, r.text
    res = {x["name"]: x for x in r.json()["results"]}
    assert [n for n, x in res.items() if not x["deleted"]] == ["checkpoint-000300"]
    assert "changed since the preview" in res["checkpoint-000300"]["error"]
    assert (run / "checkpoint-000300" / "pad.bin").is_file()
    assert r.json()["bytes_freed"] == 3 * 1000 + 4 * 100


def test_storage_state_file_with_no_readable_stamp_keeps_its_state(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    hidden = os.path.normcase(str(run / "checkpoint-000100" / "pad.bin"))
    real = os.lstat

    def lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == hidden:
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    plan = _preview(client, _rid(job), "delete_all")
    assert "checkpoint-000100" not in {d["name"] for d in plan["delete"]}
    assert any(k["name"] == "checkpoint-000100" and "Access is denied" in k["reason"] for k in plan["keep"])


HIGH, LOW = "run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"
ASIDE = ".{}.removing-0123456789ab"


def _pair_run(root: Path) -> Path:
    """Weights of two experts at step 100 (100 and 60 bytes) and one later save."""
    run = _fixture(root, [200])
    (run / HIGH).write_bytes(b"h" * 100)
    (run / LOW).write_bytes(b"l" * 60)
    return run


def _pair_delete(client, rid: str, preset: str):
    """The preset's or the selection's apply, and its outcome per file of the pair."""
    extra = {"names": [HIGH, LOW]} if preset == PICK else {}
    plan = _preview(client, rid, preset, **extra)
    assert {HIGH, LOW} <= {d["name"] for d in plan["delete"]}
    return lambda: _apply(client, rid, preset, plan, **extra).json()


@pytest.mark.parametrize("preset", [PICK, "keep_last"])
@pytest.mark.parametrize("held", [HIGH, LOW, "the first removal"])
def test_storage_pair_with_a_locked_file_stays_whole(client, mgr, tmp_path, monkeypatch, preset, held):
    """One expert's file can't be moved aside, or the first removal fails: both stay as they were."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    before = _listing(run)
    apply = _pair_delete(client, _rid(job), preset)
    real_rename, real_unlink, unlinked = os.rename, os.unlink, []

    def unlink(path, **kwargs):
        if "run1_000100" in Path(path).name and not unlinked:
            unlinked.append(path)
            raise PermissionError(13, "in use", os.fspath(path))
        return real_unlink(path, **kwargs)

    def rename(src, dst, **kwargs):
        if Path(src).name == held:
            raise PermissionError(13, "in use", os.fspath(src))
        return real_rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", rename)
    if held == "the first removal":
        monkeypatch.setattr(os, "unlink", unlink)
    body = apply()
    res = {x["name"]: x for x in body["results"]}
    assert [res[n]["deleted"] for n in (HIGH, LOW)] == [False, False]
    assert all("in use" in res[n]["error"] for n in (HIGH, LOW)), res
    assert body["bytes_freed"] == 0
    assert _listing(run) == before
    assert (run / HIGH).read_bytes() == b"h" * 100 and (run / LOW).read_bytes() == b"l" * 60


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete an open or read-only file")
@pytest.mark.parametrize("held", [HIGH, LOW])
@pytest.mark.parametrize("how", ["open", "read-only"])
def test_storage_pair_windows_wont_delete_stays_whole(client, mgr, tmp_path, held, how):
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    before = _listing(run)
    apply = _pair_delete(client, _rid(job), PICK)
    if how == "open":
        with open(run / held, "rb"):
            body = apply()
    else:
        os.chmod(run / held, 0o400)
        body = apply()
        os.chmod(run / held, 0o600)
    assert [x["deleted"] for x in body["results"]] == [False, False], body
    assert body["bytes_freed"] == 0
    assert _listing(run) == before


def test_storage_pair_changed_since_the_token_check_stays_whole(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)
    real = service._token

    def edited_after(*args):
        out = real(*args)
        _edit_in_place(run / LOW)
        return out

    monkeypatch.setattr(service, "_token", edited_after)
    body = apply()
    assert [x["deleted"] for x in body["results"]] == [False, False], body
    assert (run / HIGH).is_file() and (run / LOW).is_file()


def test_storage_pair_left_half_removed_is_reported_and_listed(client, mgr, tmp_path, monkeypatch):
    """Both could be moved aside, yet the second removal failed: the first is
    gone and counted, the second is named where it is now and can be deleted."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)
    real = service.remove_file_verified
    monkeypatch.setattr(service, "remove_file_verified",
                        lambda target: (False, "in use") if LOW in Path(target).name else real(target))
    body = apply()
    res = {x["name"]: x for x in body["results"]}
    assert (res[HIGH]["deleted"], res[LOW]["deleted"], body["bytes_freed"]) == (True, False, 100)
    left = next(p.name for p in run.iterdir() if LOW in p.name)
    assert left in res[LOW]["error"] and (run / left).is_file()
    monkeypatch.setattr(service, "remove_file_verified", real)
    items = client.get(f"/api/storage/runs/{_rid(job)}").json()["items"]
    assert [(i["kind"], i["step"], i["bytes"]) for i in items if i["name"] == left] == [("weights", 100, 60)]
    plan = _preview(client, _rid(job), PICK, names=[left])
    assert _apply(client, _rid(job), PICK, plan, names=[left]).json()["bytes_freed"] == 60
    assert not (run / left).exists()


def test_storage_pair_moved_aside_before_a_crash_is_still_a_pair(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    names = [ASIDE.format(n) for n in (HIGH, LOW)]
    for name in (HIGH, LOW):
        (run / name).rename(run / ASIDE.format(name))
    row = _mine(client.get("/api/storage/runs").json(), job)[0]
    assert row["weights_count"] == 3
    alone = _preview(client, _rid(job), PICK, names=names[1:])
    assert alone["delete"] == [] and {"name": names[1], "reason": "its pair is not selected"} in alone["keep"]
    plan = _preview(client, _rid(job), PICK, names=names)
    assert plan["bytes_freed"] == 160
    body = _apply(client, _rid(job), PICK, plan, names=names).json()
    assert body["bytes_freed"] == 160 and all(x["deleted"] for x in body["results"]), body
    assert {p.name for p in run.iterdir()} == {"checkpoint-000200", "run1_000200.safetensors"}


def test_storage_pair_rollback_never_overwrites_a_newer_file(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)

    def fails_as_a_new_file_appears(target):
        (run / HIGH).write_bytes(b"new")
        return False, "in use"

    monkeypatch.setattr(service, "remove_file_verified", fails_as_a_new_file_appears)
    res = {x["name"]: x for x in apply()["results"]}
    assert (run / HIGH).read_bytes() == b"new"
    left = next(p for p in run.iterdir() if p.name.startswith(f".{HIGH}"))
    assert left.name in res[HIGH]["error"] and left.read_bytes() == b"h" * 100
    assert (run / LOW).read_bytes() == b"l" * 60


@pytest.mark.parametrize("pair", [False, True], ids=["single", "pair"])
def test_storage_leftover_can_be_deleted_without_its_replacement(client, mgr, tmp_path, pair):
    """A save written again beside its own leftover: only the leftover goes."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path) if pair else _fixture(tmp_path, [100, 200])
    names = [HIGH, LOW] if pair else ["run1_000100.safetensors"]
    left = [ASIDE.format(n) for n in names]
    for name in left:
        (run / name).write_bytes(b"old" * 10)
    before = _listing(run)
    plan = _preview(client, _rid(job), PICK, names=left)
    assert {d["name"] for d in plan["delete"]} == set(left)
    body = _apply(client, _rid(job), PICK, plan, names=left).json()
    assert all(x["deleted"] for x in body["results"]) and body["bytes_freed"] == 30 * len(left)
    assert _listing(run) == [(n, size) for n, size in before if n not in left]
    presets = client.get(f"/api/storage/runs/{_rid(job)}").json()["presets"]
    assert next(p for p in presets if p["id"] == "keep_last")["available"]
    # The replacement goes alone just as well.
    (run / left[0]).write_bytes(b"old")
    plan = _preview(client, _rid(job), PICK, names=names)
    assert {d["name"] for d in plan["delete"]} == set(names)


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete a read-only file")
@pytest.mark.parametrize("what", ["pad.bin", "adapter/deep.bin", "adapter", "."])
def test_storage_state_with_read_only_nested_file_stays_whole(client, mgr, tmp_path, what):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    state = run / "checkpoint-000100"
    held = state / what
    (state / "adapter").mkdir()
    (state / "adapter" / "deep.bin").write_bytes(b"x" * 50)
    os.chmod(held, 0o400)
    before = _listing(state)
    plan = _preview(client, _rid(job), PICK, names=[state.name])
    body = _apply(client, _rid(job), PICK, plan, names=[state.name]).json()
    whole = _listing(state) if state.is_dir() else None
    for p in run.rglob("*"):
        os.chmod(p, 0o600)
    assert body["results"][0]["deleted"] is False
    assert held.name in body["results"][0]["error"] and "read-only" in body["results"][0]["error"]
    assert whole == before and body["bytes_freed"] == 0


FINAL_HIGH, FINAL_LOW = "run1_final_high_noise.safetensors", "run1_final_low_noise.safetensors"
KEEPING = ("keep_last", "keep_weights_last_state", "keep_final", "keep_every_nth", "keep_best_validation")


def _cut_short(root: Path) -> Path:
    """A complete pair at step 100, and a final pair whose delete was cut
    short: the high expert moved aside, the low one still in place."""
    run = _pair_run(root)
    (run / ASIDE.format(FINAL_HIGH)).write_bytes(b"h" * 100)
    (run / FINAL_LOW).write_bytes(b"l" * 100)
    (run / "validation_metrics.jsonl").write_text(json.dumps({"step": 100, "mean": 0.5}) + "\n")
    return run


def _refuses_every_keeping_preset(client, rid: str, named: str) -> None:
    presets = {p["id"]: p for p in client.get(f"/api/storage/runs/{rid}").json()["presets"]}
    assert set(presets) == {*KEEPING, "delete_all"} and presets["delete_all"]["available"]
    for preset in KEEPING:
        assert presets[preset]["available"] is False and named in presets[preset]["reason"]
        body = {"preset": preset, **({"every_n": 2} if preset == "keep_every_nth" else {})}
        for how in ({"dry_run": True}, {"dry_run": False, "confirm_delete": [], "plan_token": "x"}):
            r = client.post(f"/api/storage/runs/{rid}/cleanup", json={**body, **how})
            assert r.status_code == 400 and "an earlier delete was cut short" in r.json()["detail"], (preset, r.text)


def _leftover_goes_alone(client, rid: str, left: str) -> dict:
    """Deleting ``left`` takes nothing else and brings every preset back; its item as it was."""
    _refuses_every_keeping_preset(client, rid, left)
    item = next(i for i in client.get(f"/api/storage/runs/{rid}").json()["items"] if i["name"] == left)
    plan = _preview(client, rid, PICK, names=[left])
    assert [d["name"] for d in plan["delete"]] == [left]
    results = _apply(client, rid, PICK, plan, names=[left]).json()["results"]
    assert [(x["name"], x["deleted"]) for x in results] == [(left, True)]
    presets = client.get(f"/api/storage/runs/{rid}").json()["presets"]
    assert {p["id"]: p["available"] for p in presets} == dict.fromkeys([*KEEPING, "delete_all"], True)
    return item


def test_storage_keep_last_preserves_recoverable_final_pair(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _cut_short(tmp_path)
    before = _listing(run)
    _refuses_every_keeping_preset(client, _rid(job), ASIDE.format(FINAL_HIGH))
    assert _listing(run) == before


def test_storage_stranded_final_expert_with_link_at_original_name_keeps_last_complete_pair(client, mgr, tmp_path):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _cut_short(root)
    gone = tmp_path / "gone"
    gone.mkdir()
    make_link(LINK_DIR, run / FINAL_HIGH, gone)
    gone.rmdir()
    _refuses_every_keeping_preset(client, _rid(job), ASIDE.format(FINAL_HIGH))
    assert (run / HIGH).is_file() and (run / LOW).is_file()


@pytest.mark.parametrize("leftover", ["weights", "state"])
def test_storage_presets_return_once_the_leftover_is_deleted(client, mgr, tmp_path, leftover):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B, records=[(100, 0.5)], final=True)
    name = "run1_000300.safetensors" if leftover == "weights" else "checkpoint-000300"
    left = ASIDE.format(name)
    (run / name).rename(run / left)
    rid = _rid(job)
    item = _leftover_goes_alone(client, rid, left)
    assert (item["kind"], item["step"], item["problem"]) == (leftover, 300, None)
    assert "final" not in {d["name"] for d in _preview(client, rid, "keep_last")["delete"]}


def test_storage_state_left_aside_is_never_the_resume_state(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, [100, 200])
    left = ASIDE.format("checkpoint-000200")
    (run / "checkpoint-000200").rename(run / left)
    plan = _preview(client, _rid(job), "delete_all")
    marks = {d["name"]: d["resume"] for d in plan["delete"]}
    assert marks["checkpoint-000100"] is True and marks[left] is False


def test_storage_single_weight_written_again_as_its_unlink_fails_stays(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    name = "run1_000100.safetensors"
    plan = _preview(client, _rid(job), PICK, names=[name])
    real, refused = os.unlink, []

    def unlink(path, **kwargs):
        if name in Path(path).name and not refused:
            refused.append(path)
            (tmp_path / "new.bin").write_bytes(b"new")
            os.replace(tmp_path / "new.bin", run / name)
            raise PermissionError(13, "in use", os.fspath(path))
        return real(path, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    body = _apply(client, _rid(job), PICK, plan, names=[name]).json()
    assert refused and (run / name).read_bytes() == b"new"
    assert (body["results"][0]["deleted"], body["bytes_freed"]) == (False, 0)
    left = next(p for p in run.iterdir() if p.name.startswith(f".{name}"))  # the previewed one
    assert left.stat().st_size == 100 and left.name in body["results"][0]["error"]


@pytest.mark.parametrize("record", ["manifest.json", "training_state.json"])
@pytest.mark.parametrize("when", ["before the move", "after the move"])
def test_storage_manifest_read_error_after_token_check_keeps_state(client, mgr, tmp_path, monkeypatch, record, when):
    from app.engine.components.checkpoints import MANIFEST_NAME

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    state = run / "checkpoint-000100"
    (state / MANIFEST_NAME).write_text(json.dumps({"files": {}}))
    name = MANIFEST_NAME if record == "manifest.json" else record
    before = _listing(state)
    plan = _preview(client, _rid(job), PICK, names=[state.name])
    real_token, real_read, armed = service._token, Path.read_text, []

    def read_text(self, *args, **kwargs):
        there = self.parent.name == state.name if when == "before the move" else "removing-" in self.parent.name
        if armed and self.name == name and there:
            raise OSError(5, "I/O error", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(service, "_token", lambda *args: (real_token(*args), armed.append(True))[0])
    monkeypatch.setattr(Path, "read_text", read_text)
    body = _apply(client, _rid(job), PICK, plan, names=[state.name]).json()
    assert body["results"][0]["deleted"] is False and "I/O error" in body["results"][0]["error"]
    assert _listing(state) == before


def test_storage_damaged_save_that_reads_fine_is_deleted(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture_e(tmp_path)
    plan = _preview(client, _rid(job), PICK, names=["checkpoint-000200"])
    body = _apply(client, _rid(job), PICK, plan, names=["checkpoint-000200"]).json()
    assert body["results"][0]["deleted"] is True, body
    assert not (run / "checkpoint-000200").exists()


def test_storage_single_weight_staged_replacement_during_unlink_retry_stays(client, mgr, tmp_path, monkeypatch):
    """Another file takes the staged name as the unlink fails: it is not tried again."""
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    name = "run1_000100.safetensors"
    plan = _preview(client, _rid(job), PICK, names=[name])
    real, refused = os.unlink, []

    def unlink(path, **kwargs):
        if name in Path(path).name and not refused:
            refused.append(path)
            (tmp_path / "new.bin").write_bytes(b"new")
            os.replace(tmp_path / "new.bin", path)
            raise PermissionError(13, "in use", os.fspath(path))
        return real(path, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    body = _apply(client, _rid(job), PICK, plan, names=[name]).json()
    assert (body["results"][0]["deleted"], body["bytes_freed"]) == (False, 0)
    assert "in use" in body["results"][0]["error"]
    assert (run / name).read_bytes() == b"new"


def test_storage_pair_failed_unlink_and_denied_stat_keeps_both(client, mgr, tmp_path, monkeypatch):
    """The first removal fails and nothing can be looked at after it: the second is not touched."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    before = _listing(run)
    apply = _pair_delete(client, _rid(job), PICK)
    real_unlink, real_lstat, refused = os.unlink, os.lstat, []

    def unlink(path, **kwargs):
        if HIGH in Path(path).name and not refused:  # the removal only: a put-back may unlink too
            refused.append(path)
            raise PermissionError(13, "in use", os.fspath(path))
        return real_unlink(path, **kwargs)

    def lstat(path, **kwargs):
        if refused and HIGH in Path(path).name:
            raise PermissionError(13, "denied", os.fspath(path))
        return real_lstat(path, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(cleanup, "_lstat", lstat)
    body = apply()
    monkeypatch.undo()
    assert [x["deleted"] for x in body["results"]] == [False, False], body
    assert "removing-" not in json.dumps(body["results"])  # both have their names back
    assert body["bytes_freed"] == 0
    assert _listing(run) == before
    assert [cleanup.original_name(Path(p).name) for p in refused] == [HIGH]
    assert {x["name"]: x["error"] for x in body["results"]}[HIGH] == "not verified: denied"  # not "in use"


def test_storage_first_staged_expert_edited_during_second_move_keeps_pair(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)
    real = os.rename

    def rename(src, dst, **kwargs):
        if Path(src).name == LOW:
            next(p for p in run.iterdir() if HIGH in p.name).write_bytes(b"edited")
        return real(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", rename)
    body = apply()
    assert [x["deleted"] for x in body["results"]] == [False, False], body
    assert body["bytes_freed"] == 0
    assert (run / HIGH).read_bytes() == b"edited" and (run / LOW).read_bytes() == b"l" * 60


def test_storage_state_nested_link_added_during_lock_check_stays(client, mgr, tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, FIX_B)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.bin").write_bytes(b"x")
    nested = run / "checkpoint-000100" / "adapter"
    nested.mkdir()
    plan = _preview(client, _rid(job), PICK, names=["checkpoint-000100"])
    real = service._lock_problem

    def linked(folder):
        out = real(folder)
        make_link(LINK_DIR, nested / "linked", outside)
        return out

    monkeypatch.setattr(service, "_lock_problem", linked)
    body = _apply(client, _rid(job), PICK, plan, names=["checkpoint-000100"]).json()
    assert body["results"][0]["deleted"] is False and "link" in body["results"][0]["error"]
    assert os.path.lexists(nested / "linked") and (nested.parent / "pad.bin").is_file()
    assert (outside / "keep.bin").is_file()


def test_storage_pair_file_replaced_while_it_is_moved_stays(client, mgr, tmp_path, monkeypatch):
    """Another program replaces the second file during the first move: a file
    nobody previewed is never deleted, and both files keep their names."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)
    real, done = os.rename, []

    def rename(src, dst, **kwargs):
        if not done and Path(src).name == HIGH:
            done.append(True)
            (tmp_path / "new.bin").write_bytes(b"n" * 60)
            os.replace(tmp_path / "new.bin", run / LOW)
        return real(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", rename)
    body = apply()
    assert [x["deleted"] for x in body["results"]] == [False, False], body
    assert "changed since the preview" in {x["name"]: x for x in body["results"]}[LOW]["error"]
    assert body["bytes_freed"] == 0
    assert (run / HIGH).read_bytes() == b"h" * 100 and (run / LOW).read_bytes() == b"n" * 60


def test_storage_state_edited_during_its_lock_check_stays(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    state = run / "checkpoint-000100"
    plan = _preview(client, _rid(job), PICK, names=[state.name])
    real = service._lock_problem

    def edited(folder):
        out = real(folder)
        _edit_in_place(state / "pad.bin")
        return out

    monkeypatch.setattr(service, "_lock_problem", edited)
    body = _apply(client, _rid(job), PICK, plan, names=[state.name]).json()
    assert body["results"][0]["deleted"] is False and "changed since the preview" in body["results"][0]["error"]
    assert (state / "pad.bin").read_bytes() == b"y" * 998
    assert not [p.name for p in run.iterdir() if p.name.startswith(".")]


def test_storage_apply_refuses_a_replaced_file_that_kept_its_time(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    state = run / "checkpoint-000100"
    deep = state / "adapter" / "deep.bin"
    deep.parent.mkdir()
    deep.write_bytes(b"x" * 50)
    plan = _preview(client, _rid(job), PICK, names=[state.name])
    old, outer = deep.stat(), state.stat().st_mtime_ns
    other = tmp_path / "other.bin"
    other.write_bytes(b"z" * 50)
    os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(other, deep)
    assert (deep.stat().st_mtime_ns, state.stat().st_mtime_ns) == (old.st_mtime_ns, outer)
    assert _apply(client, _rid(job), PICK, plan, names=[state.name]).status_code == 409
    assert deep.read_bytes() == b"z" * 50


def test_storage_putting_back_never_replaces_a_file(tmp_path):
    """No look comes first: the operation itself fails when the name is taken."""
    target, staged = tmp_path / HIGH, tmp_path / ASIDE.format(HIGH)
    target.write_bytes(b"new")
    staged.write_bytes(b"old")
    assert f"it is now named {staged.name}" in cleanup.put_back(staged, target)
    assert (target.read_bytes(), staged.read_bytes()) == (b"new", b"old")
    target.unlink()
    assert cleanup.put_back(staged, target) == ""
    assert target.read_bytes() == b"old" and not staged.exists()
    assert "now named" not in cleanup.put_back(staged, target)  # nothing is there to name


def _posix_put_back(monkeypatch, staged: Path, target: Path) -> str:
    """``put_back`` by its POSIX way (a link, then an unlink), on any system."""
    with monkeypatch.context() as m:
        m.setattr(os, "name", "posix")
        return cleanup.put_back(staged, target)


def test_storage_putting_back_a_link_to_a_folder_never_replaces_a_file(tmp_path, monkeypatch):
    """A link to a folder reads as a folder, but a rename puts it over a file."""
    target, staged, folder = tmp_path / HIGH, tmp_path / ASIDE.format(HIGH), tmp_path / "folder"
    folder.mkdir()
    make_link("symlink_dir", staged, folder)
    target.write_bytes(b"new")
    assert f"it is now named {staged.name}" in _posix_put_back(monkeypatch, staged, target)
    assert target.read_bytes() == b"new" and staged.is_symlink()


@pytest.mark.parametrize("name", [HIGH, ASIDE.format(HIGH)], ids=["ordinary", "leftover"])
def test_storage_putting_back_what_was_a_folder_a_moment_ago_never_replaces_a_file(tmp_path, monkeypatch, name):
    """The look said folder, and it is a file by the time it is renamed."""
    target, staged = tmp_path / name, tmp_path / f".{HIGH}.removing-ba9876543210"
    staged.write_bytes(b"old")
    target.write_bytes(b"new")
    with monkeypatch.context() as m:
        m.setattr(Path, "is_dir", lambda self, **kwargs: True)
        m.setattr(Path, "is_symlink", lambda self: False)
        out = _posix_put_back(monkeypatch, staged, target)
    assert f"it is now named {staged.name}" in out
    assert (target.read_bytes(), staged.read_bytes()) == (b"new", b"old")


@pytest.mark.parametrize("denied", [False, True])
def test_storage_putting_back_a_leftover_says_it_was_moved(tmp_path, monkeypatch, denied):
    """Also when nothing can be looked at: then without a name nobody saw."""
    target, staged = tmp_path / ASIDE.format(HIGH), tmp_path / f".{HIGH}.removing-ba9876543210"
    staged.write_bytes(b"old")

    def look(path):
        raise PermissionError(13, "denied", os.fspath(path))

    with monkeypatch.context() as m:
        if denied:
            m.setattr(cleanup, "_lstat", look)
        out = _posix_put_back(monkeypatch, staged, target)
    assert out == "; its old name was not given back" + ("" if denied else f"; it is now named {staged.name}")
    assert staged.read_bytes() == b"old" and not target.exists()


def _second_name_stayed(reason: str, staged: str) -> str:
    return (f"; its name is back, but a second name of the same file stayed ({reason}): {staged}; "
            "deleting that one leaves the file")


def _put_back_with_failing_unlink(monkeypatch, staged: Path, target: Path, unlink) -> tuple[str, list[str]]:
    """The answer, and every look at one of the two names once ``unlink`` was called."""
    called, looks, ours = [], [], (str(staged), str(target))

    def failing(path, **kwargs):
        called.append(path)
        return unlink(path, **kwargs)

    def seen(real):
        def look(path, *args, **kwargs):
            if called and str(path) in ours:
                looks.append(str(path))
            return real(path, *args, **kwargs)
        return look

    with monkeypatch.context() as m:
        m.setattr(cleanup, "_lstat", seen(cleanup._lstat))
        m.setattr(os, "lstat", seen(os.lstat))
        m.setattr(os, "stat", seen(os.stat))
        m.setattr(os, "unlink", failing)
        return _posix_put_back(monkeypatch, staged, target), looks


@pytest.mark.parametrize("error, reason", [
    (PermissionError(13, "in use"), "in use"), (OSError(5, "I/O error"), "I/O error"), (OSError("no number"), "no number"),
], ids=["permission", "io", "no-strerror"])
def test_storage_putting_back_reports_a_second_name_that_stayed(tmp_path, monkeypatch, error, reason):
    """The name is back and only the other one could not go: it says that, and looks at nothing for it."""
    target, staged = tmp_path / HIGH, tmp_path / ASIDE.format(HIGH)
    staged.write_bytes(b"old")

    def unlink(path, **kwargs):
        raise error

    out, looks = _put_back_with_failing_unlink(monkeypatch, staged, target, unlink)
    assert out == _second_name_stayed(reason, staged.name)
    assert looks == []
    assert target.read_bytes() == b"old" and os.path.samefile(staged, target)


def test_storage_putting_back_says_nothing_when_the_second_name_is_gone(tmp_path, monkeypatch):
    target, staged = tmp_path / LOW, tmp_path / ASIDE.format(LOW)
    staged.write_bytes(b"old")
    real = os.unlink

    def unlink(path, **kwargs):
        real(path, **kwargs)  # another program was faster
        raise FileNotFoundError(2, "gone", os.fspath(path))

    assert _put_back_with_failing_unlink(monkeypatch, staged, target, unlink) == ("", [])
    assert target.read_bytes() == b"old" and not staged.exists()


def test_storage_apply_reports_the_second_name_of_a_file_put_back(client, mgr, tmp_path, monkeypatch):
    """The removal and the put-back's unlink are both refused: the answer names what stayed."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    before = _listing(run)
    apply = _pair_delete(client, _rid(job), PICK)
    real, refused = os.unlink, []

    def unlink(path, **kwargs):
        if cleanup.original_name(os.path.basename(path)) == HIGH:
            refused.append(os.path.basename(path))
            raise PermissionError(13, "in use", os.fspath(path))
        return real(path, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(service, "put_back", lambda staged, target: _posix_put_back(monkeypatch, staged, target))
    body = apply()
    monkeypatch.undo()
    second = refused[0]
    assert refused == [second, second] and second != HIGH
    results = {x["name"]: x for x in body["results"]}
    assert results[HIGH]["error"] == "in use" + _second_name_stayed("in use", second)
    assert results[LOW]["error"] == f"skipped: {HIGH} of its step stays (in use)"
    assert not any(x["deleted"] for x in body["results"]) and body["bytes_freed"] == 0
    assert _listing(run) == sorted([*before, (second, 100)])
    assert (run / HIGH).read_bytes() == b"h" * 100 and os.path.samefile(run / HIGH, run / second)
    assert (run / LOW).read_bytes() == b"l" * 60


@pytest.mark.parametrize("taken", [False, True], ids=["free", "taken"])
def test_storage_leftover_that_stays_has_one_name(client, mgr, tmp_path, monkeypatch, taken):
    """Two names of one leftover would share a row: deleting it would take the last copy.
    A file that has its old name by now is never replaced."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    _fixture(tmp_path, [], final=True, records=[(100, 0.5)])  # what each preset needs of a run
    left = ASIDE.format(HIGH)
    (run / HIGH).rename(run / left)
    before, rid = _listing(run), _rid(job)
    plan = _preview(client, rid, PICK, names=[left])
    assert [d["name"] for d in plan["delete"]] == [left]
    refused = []

    def unlink(path, **kwargs):
        refused.append(os.path.basename(path))
        if taken:
            (run / left).write_bytes(b"new")
        raise PermissionError(13, "in use", os.fspath(path))

    with monkeypatch.context() as m:
        m.setattr(os, "unlink", unlink)
        m.setattr(service, "put_back", lambda staged, target: _posix_put_back(monkeypatch, staged, target))
        body = _apply(client, rid, PICK, plan, names=[left]).json()
    [now] = refused  # its removal only
    assert now != left and cleanup.original_name(now) == HIGH
    assert [(x["name"], x["deleted"], x["error"]) for x in body["results"]] == [
        (left, False, f"in use; its old name was not given back; it is now named {now}")]
    assert (run / now).read_bytes() == b"h" * 100 and os.stat(run / now).st_nlink == 1
    others = [e for e in before if e[0] != left]
    if taken:
        assert (run / left).read_bytes() == b"new"
        assert _listing(run) == sorted([*others, (left, 3), (now, 100)])
        return
    assert _listing(run) == sorted([*others, (now, 100)])
    assert _leftover_goes_alone(client, rid, now)["bytes"] == 100  # and a later try works


def test_storage_second_name_of_a_put_back_file_goes_alone(client, mgr, tmp_path):
    """Deleting the second name, as the message says, leaves the file and brings every preset back."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    _fixture(tmp_path, [], final=True, records=[(100, 0.5)])  # what each preset needs of a run
    before, left = _listing(run), ASIDE.format(HIGH)
    os.link(run / HIGH, run / left)
    assert _leftover_goes_alone(client, _rid(job), left)["kind"] == "weights"
    assert _listing(run) == before
    assert (run / HIGH).read_bytes() == b"h" * 100 and os.stat(run / HIGH).st_nlink == 1


def test_storage_pair_removal_that_cant_be_verified_names_no_place(client, mgr, tmp_path, monkeypatch):
    """The first file is gone but the look afterwards failed: it says so,
    names no place and counts nothing as freed; the second is not touched."""
    job = _job(mgr, tmp_path)
    run = _pair_run(tmp_path)
    apply = _pair_delete(client, _rid(job), PICK)
    monkeypatch.setattr(cleanup, "_lstat", lambda path: (_ for _ in ()).throw(PermissionError(13, "denied")))
    body = apply()
    assert "removing-" not in json.dumps(body["results"]), body
    monkeypatch.undo()
    assert [p.name for p in run.iterdir() if "run1_000100" in p.name] == [LOW]
    assert all(not x["deleted"] and "not verified" in x["error"] for x in body["results"])
    assert "its name could not be given back" in {x["name"]: x for x in body["results"]}[HIGH]["error"]
    assert body["bytes_freed"] == 0


def test_storage_selection_apply_checks_the_block(client, mgr, tmp_path):
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    names = ["checkpoint-000100"]
    plan = _preview(client, _rid(done), PICK, names=names)
    _job(mgr, tmp_path, status=JobStatus.PENDING)
    before = _listing(tmp_path)
    r = _apply(client, _rid(done), PICK, plan, names=names)
    assert r.status_code == 409 and "pending" in r.json()["detail"]
    assert _listing(tmp_path) == before


def test_storage_selection_request_shape(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    url = f"/api/storage/runs/{_rid(job)}/cleanup"
    for body in ({"preset": PICK}, {"preset": PICK, "names": []}, {"preset": "keep_last", "names": ["x"]},
                 {"preset": PICK, "names": ["x"] * 10001}, {"preset": PICK, "names": ["x"], "every_n": 2}):
        r = client.post(url, json=body)
        assert r.status_code == 422 and r.json()["error_code"], (str(body)[:80], r.text[:200])
    # Control: the same mode with a name of the run is accepted.
    assert client.post(url, json={"preset": PICK, "names": ["checkpoint-000100"]}).status_code == 200


def test_storage_detail_never_offers_the_selection_mode(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=C_RECORDS)
    ids = [p["id"] for p in client.get(f"/api/storage/runs/{_rid(job)}").json()["presets"]]
    assert len(ids) == 6 and PICK not in ids


def test_storage_selection_apply_refuses_other_names_than_previewed(client, mgr, tmp_path):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, [100, 300])
    outside = tmp_path / "outside"
    outside.mkdir()
    make_link(LINK_DIR, run / "checkpoint-000200", outside)
    plan = _preview(client, _rid(job), PICK, names=["checkpoint-000200", "checkpoint-000300"])
    assert [d["name"] for d in plan["delete"]] == ["checkpoint-000300"]
    # The held item is planned for no delete, yet it was part of the request.
    r = _apply(client, _rid(job), PICK, plan, names=["checkpoint-000300"])
    assert r.status_code == 409, r.text
    assert (run / "checkpoint-000300").is_dir()


def test_storage_preview_marks_the_newest_state_and_another_jobs_target(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    other = _job(mgr, tmp_path, lora="run2")
    other.config["resume_from_checkpoint"] = str(run / "checkpoint-000200")
    names = ["checkpoint-000100", "checkpoint-000200", "checkpoint-000500"]
    plan = _preview(client, _rid(job), PICK, names=names)
    assert {d["name"]: d["resume"] for d in plan["delete"]} == {
        "checkpoint-000100": False, "checkpoint-000200": True, "checkpoint-000500": True,
    }


def test_storage_resume_mark_matches_the_trainer_for_equal_ranks(client, mgr, tmp_path):
    """``checkpoint-000100`` and ``checkpoint-100`` are the same step: the
    warning goes with the one the trainer would take."""
    from app.engine.components.checkpoints import select_resumable_checkpoint

    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, [50, 100])
    shutil.copytree(run / "checkpoint-000100", run / "checkpoint-100")
    assert select_resumable_checkpoint(run)[0] == ("checkpoint-100", 100)
    plan = _preview(client, _rid(job), PICK, names=["checkpoint-000100", "checkpoint-100"])
    assert {d["name"]: d["resume"] for d in plan["delete"]} == {"checkpoint-000100": False, "checkpoint-100": True}
    kept = {k["name"] for k in _preview(client, _rid(job), "keep_last")["keep"]}
    assert "checkpoint-100" in kept


def _sized(client, job) -> dict:
    return _mine(client.get("/api/storage/runs", params={"sizes": "true"}).json(), job)[0]


def _deny_scandir(monkeypatch, folder: Path) -> None:
    real, denied = os.scandir, os.path.normcase(str(folder))

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) == denied:
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)


def test_storage_list_sizes_equal_the_detail(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C)
    row = _sized(client, job)
    assert row["bytes"] == 4400
    assert client.get(f"/api/storage/runs/{_rid(job)}").json()["bytes"] == 4400
    plain = _mine(client.get("/api/storage/runs").json(), job)[0]
    assert plain == {**row, "bytes": None}
    assert (plain["state_count"], plain["weights_count"]) == (4, 4)


def test_storage_list_sizes_of_an_unreadable_or_missing_folder_are_unknown(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    gone = _job(mgr, tmp_path, lora="run2")
    run = _fixture(tmp_path, FIX_B)
    assert _sized(client, job)["bytes"] == 5500  # control: the same folder, readable
    _deny_scandir(monkeypatch, run)
    row = _sized(client, job)
    assert row["bytes"] is None and "Access is denied" in row["blocked"]
    missing = _sized(client, gone)
    assert (missing["bytes"], missing["exists"]) == (None, False)


def test_storage_list_sizes_of_an_unreadable_item_are_unknown(client, mgr, tmp_path, monkeypatch):
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_B)
    assert _sized(client, job)["bytes"] == 5500
    nested = run / "checkpoint-000200" / "adapter"
    nested.mkdir()
    _deny_scandir(monkeypatch, nested)
    row = _sized(client, job)
    assert row["bytes"] is None
    assert (row["state_count"], row["blocked"]) == (5, None)


def test_storage_list_sizes_only_the_runs_the_dataset_filter_keeps(client, mgr, tmp_path, monkeypatch):
    kept = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_C)
    _job(mgr, tmp_path, lora="run2", datasets=("ds2",))
    _state(tmp_path / "run2_dev", 100)
    sized: list[str] = []
    real = inventory.tree_bytes
    monkeypatch.setattr(inventory, "tree_bytes", lambda path: (sized.append(Path(path).parent.name), real(path))[1])

    def rows() -> list[tuple[str, int | None]]:
        answer = client.get("/api/storage/runs", params={"sizes": "true", "dataset": "ds1"}).json()
        return [(r["run_id"], r["bytes"]) for r in answer]

    assert rows() == [(_rid(kept), 4400)]
    assert set(sized) == {RUN}
    nested = run / "checkpoint-000500" / "adapter"
    nested.mkdir()
    _deny_scandir(monkeypatch, nested)
    assert rows() == [(_rid(kept), None)]


def test_storage_list_sizes_leave_a_linked_item_out(client, mgr, tmp_path):
    root = tmp_path / "outputs"
    job = _job(mgr, root)
    run = _fixture(root, [100])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 5000)
    make_link(LINK_DIR, run / "checkpoint-000200", outside)
    assert _sized(client, job)["bytes"] == 1100


def test_storage_list_sizes_scan_each_run_folder_once(client, mgr, tmp_path, monkeypatch):
    """Counts and size come from one listing, so they can't tell of two moments."""
    job = _job(mgr, tmp_path)
    run = _fixture(tmp_path, FIX_C)
    real, scans, wanted = os.scandir, [], os.path.normcase(str(run))

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) == wanted:
            scans.append(path)
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    row = _sized(client, job)
    assert (row["bytes"], row["state_count"], row["weights_count"]) == (4400, 4, 4)
    assert len(scans) == 1


def test_storage_list_sizes_read_no_payload(client, mgr, tmp_path, monkeypatch):
    from app.engine.components import checkpoints

    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C)

    def never(folder):
        raise AssertionError(f"the list read a payload: {folder}")

    monkeypatch.setattr(checkpoints, "_checkpoint_content_intact", never)
    assert _sized(client, job)["bytes"] == 4400
