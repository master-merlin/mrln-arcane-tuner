"""Storage routes: run folders listed from job records, cleaned by preset after a preview.

Every test runs against its own ``JobManager``, its own tmp output root, an
empty set of database rows and an injected process table: nothing here
touches the real outputs folder, the shared session database or real
processes.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from app.api import storage_routes
from app.core.db.repositories.job_repo import JobHistoryRepository
from app.core.job import JobStatus
from app.core.job_manager import JobManager
from app.core.run_storage import guards, service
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
    run = _fixture(root, [100], weights=[100, 200])
    _state(run, 200, intact=False)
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
    detail = client.get(f"/api/storage/runs/{job.id}").json()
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
    detail = client.get(f"/api/storage/runs/{job.id}").json()
    assert "keep_best_validation" not in {p["id"] for p in detail["presets"]}


def test_a_mixed_history_makes_the_validation_preset_unavailable(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=[(400, 0.3), (200, 0.5)])
    presets = {p["id"]: p for p in client.get(f"/api/storage/runs/{job.id}").json()["presets"]}
    assert presets["keep_best_validation"]["available"] is False
    assert "mixed" in presets["keep_best_validation"]["reason"]
    r = client.post(f"/api/storage/runs/{job.id}/cleanup", json={"preset": "keep_best_validation"})
    assert r.status_code == 400


def test_a_dry_run_changes_nothing_on_disk(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_C, records=C_RECORDS)
    before = _listing(tmp_path)
    plan = _preview(client, job.id, "keep_best_validation")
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
    plan = _preview(client, job.id, "keep_every_nth", every_n=2)
    r = _apply(client, job.id, "keep_every_nth", plan, every_n=2)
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
    plan = _preview(client, job.id, "keep_last")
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
    r = _apply(client, job.id, "keep_last", plan)
    assert r.status_code == 409, r.text
    assert _listing(tmp_path) == before


def test_apply_without_confirm_delete_or_token_is_refused(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, job.id, "keep_last")
    before = _listing(tmp_path)
    url = f"/api/storage/runs/{job.id}/cleanup"
    names = [d["name"] for d in plan["delete"]]
    assert client.post(url, json={"preset": "keep_last", "dry_run": False,
                                  "plan_token": plan["plan_token"]}).status_code == 409
    assert client.post(url, json={"preset": "keep_last", "dry_run": False,
                                  "confirm_delete": names}).status_code == 409
    assert _listing(tmp_path) == before


def test_apply_checks_the_block_itself(client, mgr, tmp_path):
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, done.id, "keep_last")
    _job(mgr, tmp_path, status=JobStatus.PENDING)
    before = _listing(tmp_path)
    r = _apply(client, done.id, "keep_last", plan)
    assert r.status_code == 409
    assert "pending" in r.json()["detail"]
    assert _listing(tmp_path) == before


def test_a_blocked_dry_run_reports_the_reason(client, mgr, tmp_path):
    _job(mgr, tmp_path, status=JobStatus.RUNNING)
    done = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    plan = _preview(client, done.id, "keep_last")
    assert plan["blocked"] and "running" in plan["blocked"]
    assert client.get(f"/api/storage/runs/{done.id}").json()["blocked"]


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
    plan = _preview(client, job.id, "delete_all")
    assert {"name": name, "reason": "link"} in plan["keep"]
    assert plan["bytes_freed"] == 1100
    r = _apply(client, job.id, "delete_all", plan)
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
    plan = _preview(client, job.id, "keep_last")
    real_delete = service._delete_item
    swapped = []

    def swap_first(run_dir, item, prefixes):
        if not swapped:
            swapped.append(item.name)
            shutil.rmtree(run_dir / "checkpoint-000100")
            make_link(LINK_DIR, run_dir / "checkpoint-000100", outside)
        return real_delete(run_dir, item, prefixes)

    monkeypatch.setattr(service, "_delete_item", swap_first)
    r = _apply(client, job.id, "keep_last", plan)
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
    plan = _preview(client, job.id, "keep_last")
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
    r = _apply(client, job.id, "keep_last", plan)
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
        if Path(target).name == "run1_000100.safetensors":
            return False, "locked by another process"
        return real(target)

    plan = _preview(client, job.id, "keep_last")
    monkeypatch.setattr(service, "remove_file_verified", locked)
    body = _apply(client, job.id, "keep_last", plan).json()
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
    r = _apply(client, job.id, preset, _preview(client, job.id, preset, **extra), **extra)
    assert r.status_code == 200, r.text
    after = select_resumable_checkpoint(run)[0]
    assert after is not None and after == before
    if fix == "E":
        assert after == ("checkpoint-000100", 100)


def test_routes_run_on_the_storage_executor(client, mgr, monkeypatch):
    names = []
    monkeypatch.setattr(service, "list_runs", lambda dataset=None, *, manager: names.append(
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


def test_bad_requests_use_the_error_envelope(client, mgr, tmp_path):
    job = _job(mgr, tmp_path)
    _fixture(tmp_path, FIX_B)
    url = f"/api/storage/runs/{job.id}/cleanup"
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
    plan = _preview(client, job.id, "keep_final")
    assert (plan["delete"], plan["bytes_freed"]) == ([], 0)
