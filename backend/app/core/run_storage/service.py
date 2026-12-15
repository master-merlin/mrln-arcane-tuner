"""Run-folder storage: list runs, show one, clean it by preset.

A run is addressed by its ``run_id`` (a hash of its folder's real path); the
server rebuilds the runs from the job records and finds it, the client never
sends a path. The folder is contained in the run's output root. An apply
takes the folder's hold, then reads the job records again and recomputes
everything a preview showed (the block, the protection, the plan and its
token); it refuses when the plan or the folder differs from what the user
previewed and confirmed, and re-checks each item's identity before its delete.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from app.core.run_storage.cleanup import remove_file_verified, remove_tree_verified
from app.core.run_storage.guards import Trainers, scan_trainers
from app.core.run_storage.inventory import (
    InventoryError,
    JobRef,
    Recorded,
    RunFolder,
    ValidationHistory,
    classify,
    is_link,
    manifest_check,
    protected_folders,
    read_recorded,
    read_validation_records,
    run_datasets,
    run_key,
    run_prefixes,
    scan_run_folder,
    tree_bytes,
)
from app.core.run_storage.planner import (
    PRESETS,
    CleanupPlan,
    PresetUnavailable,
    RunItem,
    Score,
    nearest_scores,
    plan_cleanup,
    preset_availability,
)

__all__ = ["InventoryError", "PlanChanged", "list_runs", "run_detail", "cleanup_run", "scan_trainers"]

RESUME = "resume"


class PlanChanged(Exception):
    """The folder no longer matches what the user previewed and confirmed."""


@dataclasses.dataclass(frozen=True)
class Inventory:
    items: list[RunItem]
    protected: dict[str, str]  # name -> "resume"
    history: ValidationHistory | None
    scores: dict[int, Score]
    prefixes: set[str]
    recorded: Recorded


def _contained(manager, run: RunFolder) -> tuple[Path | None, str | None]:  # noqa: ANN001
    return manager.contained_run_dir(run.run_dir, run.root)


def _inventory(run: RunFolder, path: Path | None, refs: list[JobRef], *, sizes: bool = True) -> Inventory:
    """Items, protection, history and scores of a contained folder.

    The prefixes come from the run's jobs and from what its saves recorded,
    one set for the row, the detail and the apply alike. A state folder whose
    resume check hit a lock is kept with that problem under every preset.
    Raises ``InventoryError`` when the folder exists but can't be listed.
    """
    if path is None or not path.is_dir():
        return Inventory([], {}, None, {}, run_prefixes(run), Recorded(None, set()))
    recorded = read_recorded(path, scan_run_folder(path, (), sizes=False))
    prefixes = run_prefixes(run, recorded.prefixes)
    items = scan_run_folder(path, prefixes, sizes=sizes)
    protected = protected_folders(path, items, refs) if sizes else {}
    items = [
        dataclasses.replace(i, problem=protected[i.name])
        if protected.get(i.name, RESUME) != RESUME and not i.problem else i
        for i in items
    ]
    protected = {name: why for name, why in protected.items() if why == RESUME}
    history = read_validation_records(path) if sizes else None
    usable = history.records if history and not history.problem else []
    scores = nearest_scores([i.step for i in items if i.step is not None], usable)
    return Inventory(items, protected, history, scores, prefixes, recorded)


def _blocked(manager, run: RunFolder, refs: list[JobRef], trainers: Trainers) -> str | None:  # noqa: ANN001
    return manager.unreadable_active_reason(refs) or manager.run_folder_block(run, trainers)


def _row(manager, run: RunFolder, refs: list[JobRef], trainers: Trainers) -> dict[str, Any]:  # noqa: ANN001
    newest = run.jobs[0]
    path, refusal = _contained(manager, run)
    exists = path is not None and path.is_dir()
    try:
        inv = _inventory(run, path, refs, sizes=False) if exists else None
    except InventoryError as exc:
        inv, refusal = None, refusal or str(exc)
    items = inv.items if inv else []
    return {
        "run_id": run.run_id,
        "run_dir": run.run_dir,
        "job_id": newest.id,
        "run_name": run.run_name,
        "lora_name": str(newest.config.get("lora_name", "")),
        "definition_id": str(newest.config.get("definition_id", "")),
        "jobs": [{"id": j.id, "status": j.status, "created_at": j.created_at} for j in run.jobs],
        "datasets": run_datasets(run, inv.recorded.datasets if inv else None),
        "exists": exists,
        "blocked": refusal or _blocked(manager, run, refs, trainers),
        "state_count": sum(1 for i in items if i.kind == "state"),
        "weights_count": sum(1 for i in items if i.kind == "weights"),
        "has_final": any(i.is_final for i in items),
    }


def list_runs(dataset: str | None = None, *, manager) -> list[dict[str, Any]]:  # noqa: ANN001
    """One row per run folder any job resolves to, newest job first.

    ``dataset`` keeps the runs trained on it (see ``run_datasets``).
    """
    refs = manager.storage_job_refs()
    runs = sorted(manager.storage_runs(refs), key=lambda r: r.jobs[0].created_at, reverse=True)
    trainers = scan_trainers()
    rows = [_row(manager, r, refs, trainers) for r in runs]
    return [r for r in rows if dataset is None or dataset in r["datasets"]]


def _find(manager, run_id: str, refs: list[JobRef]) -> RunFolder:  # noqa: ANN001
    for run in manager.storage_runs(refs):
        if run.run_id == run_id:
            return run
    raise KeyError(run_id)


def _presets(items, scores, history: ValidationHistory | None) -> list[dict[str, Any]]:  # noqa: ANN001
    availability = preset_availability(items, scores)
    if history is not None and history.problem:
        availability["keep_best_validation"] = history.problem
    return [
        {"id": p, "available": availability[p] is None, "reason": availability[p]}
        for p in PRESETS
        if not (p == "keep_best_validation" and history is None)
    ]


def run_detail(run_id: str, *, manager) -> dict[str, Any]:  # noqa: ANN001
    """The run's items with bytes, problems, resume and score marks, and its presets."""
    refs = manager.storage_job_refs()
    run = _find(manager, run_id, refs)
    trainers = scan_trainers()
    path, _refusal = _contained(manager, run)
    inv = _inventory(run, path, refs)
    row = _row(manager, run, refs, trainers)
    row["items"] = [
        {
            "name": i.name, "kind": i.kind, "step": i.step, "is_final": i.is_final,
            "bytes": i.bytes, "link": i.link, "problem": i.problem,
            "resume": inv.protected.get(i.name) == RESUME,
            "score": inv.scores[i.step].value if i.step in inv.scores else None,
            "score_step": inv.scores[i.step].step if i.step in inv.scores else None,
        }
        for i in inv.items
    ]
    row["bytes"] = sum(i.bytes for i in inv.items)
    row["presets"] = _presets(inv.items, inv.scores, inv.history)
    return row


def _identity(path: Path | None) -> tuple[int, int] | None:
    try:
        st = os.lstat(path) if path is not None else None
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st else None


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns)


def _token(
    key: str, ident, preset: str, every_n: int | None, run_dir: Path | None, plan: CleanupPlan  # noqa: ANN001
) -> tuple[str, dict[str, tuple[int, int] | None]]:
    """The plan's token, and each delete item's ``(st_ino, st_mtime_ns)`` it hashed."""
    parts: list[Any] = [key, ident, preset, every_n]
    stamps: dict[str, tuple[int, int] | None] = {}
    for item in sorted(plan.delete, key=lambda i: i.name):
        stamps[item.name] = _stamp(run_dir / item.name) if run_dir is not None else None
        parts.append((item.name, item.kind, item.bytes, stamps[item.name]))
    return hashlib.sha256(json.dumps(parts, default=list).encode()).hexdigest(), stamps


def _plan(inv: Inventory, preset: str, every_n: int | None) -> CleanupPlan:
    if not inv.items:
        return CleanupPlan((), (), 0)
    if preset == "keep_best_validation" and inv.history is not None and inv.history.problem:
        raise PresetUnavailable(inv.history.problem)
    return plan_cleanup(inv.items, preset, every_n=every_n, protected=inv.protected, scores=inv.scores)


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


def _delete_item(run_dir: Path, item: RunItem, prefixes, stamp) -> tuple[bool, str | None]:  # noqa: ANN001
    """Delete one planned item after checking, at that moment, it is still the one previewed.

    Same file system object (``st_ino``, ``st_mtime_ns``) as at the token
    check, not a link, still an item of its kind, and for a folder: fully
    readable, holding no link and no manifest name that leaves it.
    """
    target = run_dir / item.name
    if stamp is None or _stamp(target) != tuple(stamp):
        return False, "skipped: the item changed since the preview"
    try:
        if is_link(target):
            return False, "skipped: the item is now a link"
        is_dir = target.is_dir()
        if classify(item.name, is_dir, prefixes) is None or (item.kind == "state") != is_dir:
            return False, "skipped: the item is no longer what was planned"
        if is_dir:
            tree = tree_bytes(target)
            leaves, problem = manifest_check(target)
            if tree.error or problem:
                return False, f"skipped: the item can't be read ({tree.error or problem})"
            if tree.linked or leaves:
                return False, "skipped: the item now holds a link"
    except OSError as exc:
        return False, f"skipped: {exc}"
    return remove_tree_verified(target) if is_dir else remove_file_verified(target)


def cleanup_run(
    run_id: str,
    preset: str,
    *,
    manager,  # noqa: ANN001
    every_n: int | None = None,
    dry_run: bool = True,
    confirm_delete: list[str] | None = None,
    plan_token: str | None = None,
) -> dict[str, Any]:
    """Preview (``dry_run``) or apply a preset on the run ``run_id``."""
    from app.core.job_manager import JobConflictError

    refs = manager.storage_job_refs()
    trainers = scan_trainers()
    run = _find(manager, run_id, refs)
    path, refusal = _contained(manager, run)
    key, ident = run_key(run.run_dir), _identity(path)
    if dry_run:
        plan = _plan(_inventory(run, path, refs), preset, every_n)
        blocked = refusal or _blocked(manager, run, refs, trainers)
        return _response(plan, True, blocked, _token(key, ident, preset, every_n, path, plan)[0])
    if path is None:
        raise PlanChanged(refusal or "refused: the run folder cannot be resolved")
    with manager.hold_run_folder(run, trainers):
        # Read again under the hold: a job record changed since (a resume
        # target set on another run, a job moved here) counts.
        refs = manager.storage_job_refs()
        try:
            run = _find(manager, run_id, refs)
        except KeyError:
            raise PlanChanged("the run changed since the preview; preview again") from None
        reason = _blocked(manager, run, refs, trainers)
        if reason:
            raise JobConflictError(reason)
        inv = _inventory(run, path, refs)
        plan = _plan(inv, preset, every_n)
        token, stamps = _token(key, ident, preset, every_n, path, plan)
        names = {i.name for i in plan.delete}
        if plan_token != token or confirm_delete is None or set(confirm_delete) != names:
            raise PlanChanged("the run folder changed since the preview; preview again")
        results, freed, broken = [], 0, None
        for item in plan.delete:
            if broken is None:
                again, why = _contained(manager, run)
                if again != path or _identity(again) != ident:
                    broken = why or "refused: the run folder changed during the cleanup"
            if broken is not None:
                results.append({"name": item.name, "deleted": False, "error": broken})
                continue
            deleted, error = _delete_item(path, item, inv.prefixes, stamps.get(item.name))
            results.append({"name": item.name, "deleted": deleted, "error": error})
            freed += item.bytes if deleted else 0
    return _response(plan, False, None, token, results, freed)
