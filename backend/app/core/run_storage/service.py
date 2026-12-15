"""Run-folder storage: list runs, show one, clean it by preset.

A run is addressed by the id of any job on it; the folder is resolved through
the job manager (the one resolver) and contained in its output root. The
client never sends a path. An apply recomputes everything a preview showed
(the block, the protection, the plan and its token) and refuses when the
plan or the folder differs from what the user previewed and confirmed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from app.core.run_storage.cleanup import remove_file_verified, remove_tree_verified
from app.core.run_storage.guards import Trainers, scan_trainers
from app.core.run_storage.inventory import (
    JobRef,
    RunFolder,
    ValidationHistory,
    classify,
    is_link,
    manifest_leaves,
    protected_folders,
    read_validation_records,
    run_key,
    scan_run_folder,
    tree_bytes,
    weight_prefixes,
)
from app.core.run_storage.planner import (
    PRESETS,
    CleanupPlan,
    PresetUnavailable,
    RunItem,
    nearest_scores,
    plan_cleanup,
    preset_availability,
)

__all__ = ["PlanChanged", "list_runs", "run_detail", "cleanup_run", "scan_trainers"]


class PlanChanged(Exception):
    """The folder no longer matches what the user previewed and confirmed."""


def _datasets(run: RunFolder) -> list[str]:
    names: set[str] = set()
    for job in run.jobs:
        for ds in job.config.get("datasets") or []:
            if isinstance(ds, dict) and ds.get("dataset_name"):
                names.add(str(ds["dataset_name"]))
    return sorted(names)


def _contained(manager, config: dict) -> tuple[Path | None, str | None]:  # noqa: ANN001
    return manager.contained_run_dir(
        manager.run_dir_of_config(config), manager.output_root_of_config(config)
    )


def _row(manager, run: RunFolder, trainers: Trainers) -> dict[str, Any]:  # noqa: ANN001
    newest = run.jobs[0]
    path, refusal = _contained(manager, newest.config)
    exists = path is not None and path.is_dir()
    items = scan_run_folder(path, weight_prefixes(run.jobs), sizes=False) if exists else []
    return {
        "job_id": newest.id,
        "run_name": run.run_name,
        "lora_name": str(newest.config.get("lora_name", "")),
        "definition_id": str(newest.config.get("definition_id", "")),
        "jobs": [{"id": j.id, "status": j.status, "created_at": j.created_at} for j in run.jobs],
        "datasets": _datasets(run),
        "exists": exists,
        "blocked": refusal or manager.run_folder_block(run, trainers),
        "state_count": sum(1 for i in items if i.kind == "state"),
        "weights_count": sum(1 for i in items if i.kind == "weights"),
        "has_final": any(i.is_final for i in items),
    }


def list_runs(dataset: str | None = None, *, manager) -> list[dict[str, Any]]:  # noqa: ANN001
    """One row per run folder any job resolves to, newest job first."""
    runs = manager.storage_runs()
    if dataset is not None:
        runs = [r for r in runs if dataset in _datasets(r)]
    runs.sort(key=lambda r: r.jobs[0].created_at, reverse=True)
    trainers = scan_trainers()
    return [_row(manager, r, trainers) for r in runs]


def _find(manager, job_id: str, refs: list[JobRef]) -> tuple[JobRef, RunFolder]:  # noqa: ANN001
    """The job's ref and the run of its config's folder (what a click addresses)."""
    ref = next((r for r in refs if r.id == job_id), None)
    if ref is None:
        raise KeyError(job_id)
    key = run_key(manager.run_dir_of_config(ref.config))
    for run in manager.storage_runs(refs):
        if run_key(run.run_dir) == key:
            return ref, run
    raise KeyError(job_id)


def _inventory(run: RunFolder, path: Path | None, refs: list[JobRef]):
    """Items, protection, validation history and scores of a contained folder."""
    if path is None or not path.is_dir():
        return [], {}, None, {}
    items = scan_run_folder(path, weight_prefixes(run.jobs))
    protected = protected_folders(path, items, refs)
    history = read_validation_records(path)
    usable = history.records if history and not history.problem else []
    scores = nearest_scores([i.step for i in items if i.step is not None], usable)
    return items, protected, history, scores


def _presets(items, scores, history: ValidationHistory | None) -> list[dict[str, Any]]:  # noqa: ANN001
    availability = preset_availability(items, scores)
    if history is not None and history.problem:
        availability["keep_best_validation"] = history.problem
    return [
        {"id": p, "available": availability[p] is None, "reason": availability[p]}
        for p in PRESETS
        if not (p == "keep_best_validation" and history is None)
    ]


def run_detail(job_id: str, *, manager) -> dict[str, Any]:  # noqa: ANN001
    """The run's items with bytes, resume and score marks, and its presets."""
    refs = manager.storage_job_refs()
    ref, run = _find(manager, job_id, refs)
    trainers = scan_trainers()
    path, refusal = _contained(manager, ref.config)
    items, protected, history, scores = _inventory(run, path, refs)
    row = _row(manager, run, trainers)
    row["blocked"] = refusal or row["blocked"]
    row["items"] = [
        {
            "name": i.name, "kind": i.kind, "step": i.step, "is_final": i.is_final,
            "bytes": i.bytes, "link": i.link, "resume": i.name in protected,
            "score": scores[i.step].value if i.step in scores else None,
            "score_step": scores[i.step].step if i.step in scores else None,
        }
        for i in items
    ]
    row["bytes"] = sum(i.bytes for i in items)
    row["presets"] = _presets(items, scores, history)
    return row


def _identity(path: Path | None) -> tuple[int, int] | None:
    try:
        st = os.lstat(path) if path is not None else None
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st else None


def _token(key: str, ident, preset: str, every_n: int | None, run_dir: Path | None, plan: CleanupPlan) -> str:  # noqa: ANN001
    parts: list[Any] = [key, ident, preset, every_n]
    for item in sorted(plan.delete, key=lambda i: i.name):
        try:
            st = os.lstat(run_dir / item.name)
            stamp = (st.st_ino, st.st_mtime_ns)
        except (OSError, TypeError):
            stamp = None
        parts.append((item.name, item.kind, item.bytes, stamp))
    return hashlib.sha256(json.dumps(parts, default=list).encode()).hexdigest()


def _plan(run, path, refs, preset: str, every_n: int | None) -> CleanupPlan:  # noqa: ANN001
    items, protected, history, scores = _inventory(run, path, refs)
    if not items:
        return CleanupPlan((), (), 0)
    if preset == "keep_best_validation" and history is not None and history.problem:
        raise PresetUnavailable(history.problem)
    return plan_cleanup(items, preset, every_n=every_n, protected=protected, scores=scores)


def _response(plan: CleanupPlan, dry_run: bool, blocked, token: str, results=None, freed=None) -> dict[str, Any]:  # noqa: ANN001
    return {
        "dry_run": dry_run,
        "blocked": blocked,
        "delete": [{"name": i.name, "bytes": i.bytes} for i in plan.delete],
        "keep": [{"name": i.name, "reason": reason} for i, reason in plan.keep],
        "bytes_freed": plan.bytes_freed if freed is None else freed,
        "plan_token": token,
        "results": results or [],
    }


def _delete_item(run_dir: Path, item: RunItem, prefixes) -> tuple[bool, str | None]:  # noqa: ANN001
    """Delete one planned item after checking, at that moment, it is still one."""
    target = run_dir / item.name
    try:
        if is_link(target):
            return False, "skipped: the item is now a link"
        is_dir = target.is_dir()
        if classify(item.name, is_dir, prefixes) is None or (item.kind == "state") != is_dir:
            return False, "skipped: the item is no longer what was planned"
        if is_dir and (tree_bytes(target)[1] or manifest_leaves(target)):
            return False, "skipped: the item now holds a link"
    except OSError as exc:
        return False, f"skipped: {exc}"
    return remove_tree_verified(target) if is_dir else remove_file_verified(target)


def cleanup_run(
    job_id: str,
    preset: str,
    *,
    manager,  # noqa: ANN001
    every_n: int | None = None,
    dry_run: bool = True,
    confirm_delete: list[str] | None = None,
    plan_token: str | None = None,
) -> dict[str, Any]:
    """Preview (``dry_run``) or apply a preset on the run of ``job_id``."""
    refs = manager.storage_job_refs()
    trainers = scan_trainers()
    ref, run = _find(manager, job_id, refs)
    path, refusal = _contained(manager, ref.config)
    key, ident = run_key(run.run_dir), _identity(path)
    if dry_run:
        plan = _plan(run, path, refs, preset, every_n)
        blocked = refusal or manager.run_folder_block(run, trainers)
        return _response(plan, True, blocked, _token(key, ident, preset, every_n, path, plan))
    if path is None:
        raise PlanChanged(refusal or "refused: the run folder cannot be resolved")
    with manager.hold_run_folder(run, trainers):
        plan = _plan(run, path, refs, preset, every_n)
        token = _token(key, ident, preset, every_n, path, plan)
        names = {i.name for i in plan.delete}
        if plan_token != token or confirm_delete is None or set(confirm_delete) != names:
            raise PlanChanged("the run folder changed since the preview; preview again")
        prefixes = weight_prefixes(run.jobs)
        results, freed, broken = [], 0, None
        for item in plan.delete:
            if broken is None:
                again, why = _contained(manager, ref.config)
                if again != path or _identity(again) != ident:
                    broken = why or "refused: the run folder changed during the cleanup"
            if broken is not None:
                results.append({"name": item.name, "deleted": False, "error": broken})
                continue
            deleted, error = _delete_item(path, item, prefixes)
            results.append({"name": item.name, "deleted": deleted, "error": error})
            freed += item.bytes if deleted else 0
    return _response(plan, False, None, token, results, freed)
