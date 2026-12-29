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
import stat
from collections.abc import Collection
from pathlib import Path
from typing import Any

from app.core.run_storage.cleanup import (
    aside,
    moved_back,
    remove_file_verified,
    remove_files_together,
    remove_tree_verified,
)
from app.core.run_storage.guards import Trainers, scan_trainers
from app.core.run_storage.inventory import (
    InventoryError,
    JobRef,
    Recorded,
    RunFolder,
    ValidationHistory,
    Weights,
    classify,
    folder_prefixes,
    is_link,
    items_of,
    list_run_folder,
    manifest_check,
    protected_folders,
    read_recorded,
    read_state,
    read_validation_records,
    run_datasets,
    run_key,
    run_prefixes,
    tree_bytes,
    weights_pattern,
)
from app.core.run_storage.planner import (
    PRESETS,
    SELECTED,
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
    entries: list[os.DirEntry]  # the one listing all of it was read from


def _with_problems(items: list[RunItem], problems: dict[str, str]) -> list[RunItem]:
    """The items, one without a problem of its own taking the one named in ``problems``."""
    return [
        dataclasses.replace(i, problem=problems[i.name]) if i.name in problems and not i.problem else i for i in items
    ]


def _inventory(run: RunFolder, path: Path | None, refs: list[JobRef], *, decide: bool = True) -> Inventory:
    """Items, protection, history and scores of a contained folder.

    The prefixes come from the run's jobs, its folder's name and what its saves
    recorded, one set for the row, the detail and the apply alike. A state folder whose
    resume check hit a lock is kept with that problem under every preset.
    Without ``decide`` no payload is read and nothing is sized, protected or
    scored: such an inventory is for display, never for a delete.
    Raises ``InventoryError`` when the folder exists but can't be listed.
    """
    if path is None or not path.is_dir():
        return Inventory([], {}, None, {}, run_prefixes(run), Recorded(None, set()), [])
    # One listing: the state folders give the recorded prefixes, then the
    # weights are classified by every prefix.
    entries = list_run_folder(path)
    recorded = read_recorded(path, items_of(entries, (), sizes=False))
    prefixes = run_prefixes(run, recorded.prefixes | folder_prefixes(run))
    items = _with_problems(items_of(entries, prefixes, sizes=decide), recorded.problems)
    protected = protected_folders(path, items, refs) if decide else {}
    items = _with_problems(items, {name: why for name, why in protected.items() if why != RESUME})
    protected = {name: why for name, why in protected.items() if why == RESUME}
    history = read_validation_records(path) if decide else None
    usable = history.records if history and not history.problem else []
    scores = nearest_scores([i.step for i in items if i.step is not None], usable)
    return Inventory(items, protected, history, scores, prefixes, recorded, entries)


def _blocked(manager, run: RunFolder, refs: list[JobRef], trainers: Trainers) -> str | None:  # noqa: ANN001
    return (manager.unreadable_active_reason(refs) or manager.acting_job_reason(run, refs)
            or manager.run_folder_block(run, trainers, refs))


Located = tuple[Path | None, str | None, Inventory | None]  # folder, refusal, inventory


def _located(manager, run: RunFolder, refs: list[JobRef]) -> Located:  # noqa: ANN001
    """The contained folder, why it is refused, and its inventory for display, unsized."""
    path, refusal = manager.contained_run_dir(run.run_dir, run.root)
    if path is None or not path.is_dir():
        return path, refusal, None
    try:
        return path, refusal, _inventory(run, path, refs, decide=False)
    except InventoryError as exc:
        return path, refusal or str(exc), None


def _measured(inv: Inventory) -> int | None:
    """The bytes of the items of ``inv``'s listing; None when one can't be read (a problem and no bytes)."""
    items = _with_problems(items_of(inv.entries, inv.prefixes), inv.recorded.problems)
    return None if any(i.problem and not i.bytes for i in items) else sum(i.bytes for i in items)


def _datasets(run: RunFolder, inv: Inventory | None) -> list[str]:
    return run_datasets(run, inv.recorded.datasets if inv else None)


def _row(
    manager, run: RunFolder, refs: list[JobRef], trainers: Trainers, located: Located, size: int | None  # noqa: ANN001
) -> dict[str, Any]:
    """The run's row from its ``located`` folder; ``size`` is None when not asked for or unknown."""
    newest = run.jobs[0]
    path, refusal, inv = located
    exists = path is not None and path.is_dir()
    items = inv.items if inv else []
    return {
        "run_id": run.run_id,
        "run_dir": run.run_dir,
        "job_id": newest.id,
        "run_name": run.run_name,
        "lora_name": str(newest.config.get("lora_name") or ""),
        "definition_id": str(newest.config.get("definition_id") or ""),
        "jobs": [{"id": j.id, "status": j.status, "created_at": j.created_at} for j in run.jobs],
        "datasets": _datasets(run, inv),
        "exists": exists,
        "blocked": refusal or _blocked(manager, run, refs, trainers),
        "state_count": sum(1 for i in items if i.kind == "state"),
        "weights_count": sum(1 for i in items if i.kind == "weights"),
        "has_final": any(i.is_final for i in items),
        "bytes": size,
    }


def list_runs(dataset: str | None = None, *, manager, sizes: bool = False) -> list[dict[str, Any]]:  # noqa: ANN001
    """One row per run folder any job resolves to, newest job first.

    ``dataset`` keeps the runs trained on it (see ``run_datasets``).
    ``sizes`` measures the items of each run kept; an unread size is None, never 0.
    """
    refs = manager.storage_job_refs()
    runs = sorted(manager.storage_runs(refs), key=lambda r: r.jobs[0].created_at, reverse=True)
    trainers = scan_trainers()
    rows = []
    for run in runs:
        located = _located(manager, run, refs)
        inv = located[2]
        if dataset is not None and dataset not in _datasets(run, inv):
            continue
        rows.append(_row(manager, run, refs, trainers, located, _measured(inv) if sizes and inv else None))
    return rows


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
    path, refusal = manager.contained_run_dir(run.run_dir, run.root)
    inv = _inventory(run, path, refs)
    row = _row(manager, run, refs, trainers, (path, refusal, inv), sum(i.bytes for i in inv.items))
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
    row["presets"] = _presets(inv.items, inv.scores, inv.history)
    return row


IDENTITY = ("st_dev", "st_ino")  # which folder it is
STAMP = ("st_ino", "st_size", "st_mtime_ns")  # which item, unchanged since


def _lstat(path: Path | None, fields: tuple[str, ...]) -> tuple[int, ...] | None:
    """The ``fields`` of the path's own lstat; None when it can't be read."""
    try:
        st = os.lstat(path) if path is not None else None
    except OSError:
        return None
    return tuple(getattr(st, f) for f in fields) if st else None


def _token(
    key: str, ident, preset: str, every_n: int | None, run_dir: Path | None, plan: CleanupPlan,  # noqa: ANN001
    resume: Collection[str], names: Collection[str] | None,
) -> tuple[str, dict[str, tuple[int, ...] | None]]:
    """The plan's token, and each delete item's ``STAMP`` it hashed.

    A state folder's own stamp says nothing of a file rewritten inside it, so
    the digest of its files is covered too.
    ``resume`` names the items a job would resume from; the token covers the
    mark, so one that appears after the preview's warning voids it. It covers
    the selection's ``names`` too: an apply asks for exactly what was previewed.
    """
    parts: list[Any] = [key, ident, preset, every_n, sorted(set(names or ()))]
    stamps: dict[str, tuple[int, ...] | None] = {}
    for item in sorted(plan.delete, key=lambda i: i.name):
        stamps[item.name] = _lstat(run_dir / item.name, STAMP) if run_dir is not None else None
        parts.append((item.name, item.kind, item.bytes, stamps[item.name], item.digest, item.name in resume))
    return hashlib.sha256(json.dumps(parts, default=list).encode()).hexdigest(), stamps


def _plan(inv: Inventory, preset: str, every_n: int | None, names: Collection[str] | None) -> CleanupPlan:
    if preset == SELECTED:
        known = {i.name for i in inv.items}
        gone = [n for n in names or () if n not in known]
        if gone:
            raise PlanChanged(f"not a checkpoint of this run any more: {gone[0]}; reload the list")
    if not inv.items:
        return CleanupPlan((), (), 0)
    if preset == "keep_best_validation" and inv.history is not None and inv.history.problem:
        raise PresetUnavailable(inv.history.problem)
    return plan_cleanup(inv.items, preset, every_n=every_n, protected=inv.protected, scores=inv.scores,
                        names=names)


def _response(
    plan: CleanupPlan, dry_run: bool, blocked, token: str, resume: Collection[str], results=None, freed=None  # noqa: ANN001
) -> dict[str, Any]:
    return {
        "dry_run": dry_run,
        "blocked": blocked,
        "delete": [{"name": i.name, "bytes": i.bytes, "resume": i.name in resume} for i in plan.delete],
        "keep": [{"name": i.name, "reason": reason} for i, reason in plan.keep],
        "bytes_freed": plan.bytes_freed if freed is None else freed,
        "plan_token": token,
        "results": results or [],
    }


def _open_each_file(folder: Path) -> None:
    """Open every regular file under ``folder``; a link is never followed or opened."""
    for entry in os.scandir(folder):
        mode = os.lstat(entry.path).st_mode
        if stat.S_ISLNK(mode) or entry.is_junction():
            continue
        if stat.S_ISDIR(mode):
            _open_each_file(Path(entry.path))
        elif stat.S_ISREG(mode):
            with open(entry.path, "rb"):
                pass


def _lock_problem(folder: Path) -> str | None:
    """Why a file in the folder is locked, or None.

    Called only once the folder is shown to hold no link. The preview reads
    only the saves down to the newest intact one, so an older one is read
    here, right before its removal: its payloads
    (``_checkpoint_content_intact``) and every file opened, so that a lock
    stops the removal before any file of the folder is gone.
    """
    from app.engine.components import checkpoints

    try:
        checkpoints._checkpoint_content_intact(str(folder))
        _open_each_file(folder)
    except PermissionError as exc:
        return f"a file in it is locked ({exc})"
    return None


def _remove_save(target: Path, item: RunItem, stamp) -> tuple[bool, str | None]:  # noqa: ANN001
    """Remove a save folder whole, or leave it whole.

    A file another process holds open can still be read, yet on Windows it
    can't be deleted: the folder is first renamed to a staging name, which
    the OS refuses while any file in it is in use, and only then removed, when
    it is still the one previewed: the check for locks before can take long.
    """
    staged = aside(target)
    try:
        os.rename(target, staged)
    except OSError as exc:
        return False, f"skipped: a file in it is in use ({exc})"
    if _lstat(staged, STAMP) != stamp or tree_bytes(staged).digest != item.digest:
        left = moved_back(target, staged)
        return False, "skipped: the item changed since the preview" + (f"; {left}" if left else "")
    removed, error = remove_tree_verified(staged)
    if removed:
        return True, None
    return False, f"{error}; what is left of it is in {staged.name}"


def _changed(run_dir: Path, item: RunItem, weights: Weights, stamp) -> str | None:  # noqa: ANN001
    """Why a planned item is not, at this moment, the one previewed, or can't go; None when it can.

    Same file system object (``STAMP``) as at the token check, not a link, still an item of its kind, and for a folder: the same
    files, all readable, holding no link and no manifest name that leaves it.
    """
    target = run_dir / item.name
    if stamp is None or _lstat(target, STAMP) != tuple(stamp):
        return "skipped: the item changed since the preview"
    try:
        if is_link(target):
            return "skipped: the item is now a link"
        is_dir = target.is_dir()
        if classify(item.name, is_dir, weights) is None or (item.kind == "state") != is_dir:
            return "skipped: the item is no longer what was planned"
        if is_dir:
            tree = tree_bytes(target)
            leaves, problem = manifest_check(target)
            problem = tree.error or problem or read_state(target)[1]
            if problem:
                return f"skipped: the item can't be read ({problem})"
            if tree.linked or leaves:
                return "skipped: the item now holds a link"
            if tree.digest != item.digest:
                return "skipped: the item changed since the preview"
            problem = _lock_problem(target)
            if problem:
                return f"skipped: the item can't be read ({problem})"
    except OSError as exc:
        return f"skipped: {exc}"
    return None


def _delete_item(run_dir: Path, item: RunItem, weights: Weights, stamp) -> tuple[bool, str | None]:  # noqa: ANN001
    """Delete one planned item, once shown to be still the one previewed."""
    if why := _changed(run_dir, item, weights, stamp):
        return False, why
    target = run_dir / item.name
    return _remove_save(target, item, stamp) if item.kind == "state" else remove_file_verified(target)


def _groups(doomed: Collection[RunItem]) -> list[list[RunItem]]:
    """What is deleted as one: each state folder, and all the weights of a step."""
    groups: dict[Any, list[RunItem]] = {}
    for item in doomed:
        key = (item.step, item.is_final) if item.kind == "weights" else item.name
        groups.setdefault(key, []).append(item)
    return list(groups.values())


def _delete_group(run_dir: Path, items: list[RunItem], weights: Weights, stamps) -> list[tuple[bool, str | None]]:  # noqa: ANN001
    """``(deleted, error)`` of each item: the weights of one step go or stay together."""
    if len(items) == 1:
        return [_delete_item(run_dir, items[0], weights, stamps.get(items[0].name))]
    for item in items:
        if why := _changed(run_dir, item, weights, stamps.get(item.name)):
            return [(False, why if i is item else f"skipped: {item.name} of its step stays ({why})") for i in items]
    return remove_files_together(
        [run_dir / i.name for i in items], [stamps.get(i.name) for i in items], lambda path: _lstat(path, STAMP),
    )


def cleanup_run(
    run_id: str,
    preset: str,
    *,
    manager,  # noqa: ANN001
    every_n: int | None = None,
    dry_run: bool = True,
    confirm_delete: list[str] | None = None,
    plan_token: str | None = None,
    names: list[str] | None = None,
) -> dict[str, Any]:
    """Preview (``dry_run``) or apply a preset, or the selection ``names``, on the run ``run_id``."""
    from app.core.job_manager import JobConflictError

    refs = manager.storage_job_refs()
    run = _find(manager, run_id, refs)
    trainers = scan_trainers()
    path, refusal = manager.contained_run_dir(run.run_dir, run.root)
    key, ident = run_key(run.run_dir), _lstat(path, IDENTITY)
    if dry_run:
        inv = _inventory(run, path, refs)
        plan = _plan(inv, preset, every_n, names)
        blocked = refusal or _blocked(manager, run, refs, trainers)
        token = _token(key, ident, preset, every_n, path, plan, inv.protected, names)[0]
        return _response(plan, True, blocked, token, inv.protected)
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
        plan = _plan(inv, preset, every_n, names)
        token, stamps = _token(key, ident, preset, every_n, path, plan, inv.protected, names)
        doomed = {i.name for i in plan.delete}
        if plan_token != token or confirm_delete is None or set(confirm_delete) != doomed:
            raise PlanChanged("the run folder changed since the preview; preview again")
        results, freed, broken = [], 0, None
        weights = weights_pattern(inv.prefixes)
        for group in _groups(plan.delete):
            if broken is None:
                again, why = manager.contained_run_dir(run.run_dir, run.root)
                if again != path or _lstat(again, IDENTITY) != ident:
                    broken = why or "refused: the run folder changed during the cleanup"
            outcomes = (_delete_group(path, group, weights, stamps) if broken is None
                        else [(False, broken)] * len(group))
            for item, (deleted, error) in zip(group, outcomes, strict=True):
                results.append({"name": item.name, "deleted": deleted, "error": error})
                freed += item.bytes if deleted else 0
    return _response(plan, False, None, token, inv.protected, results, freed)
