"""What a run folder holds, read from job records and from the disk.

Several jobs can write into one folder ``{output_dir}/{lora_name}_{model_part}``
(a restart, a resume, a re-run under the same name), so a run is keyed by its
folder, not by a job. These functions take plain refs and a path and know
nothing of where they came from: the service feeds them from the job manager,
and an orphan sweep can feed them from anything else.

Nothing here writes. In particular, nothing here calls
``select_resumable_checkpoint``: it restores ``.replaced-*`` backups as a side
effect, which must never happen on a folder a trainer may be using.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from app.core.run_storage.planner import RunItem
from app.engine.components.run_history import is_step

METRICS_FILE = "validation_metrics.jsonl"
MANIFEST_FILE = "checkpoint_manifest.json"


@dataclass(frozen=True)
class JobRef:
    id: str
    status: str
    config: dict
    created_at: float
    pids: tuple[int, ...] = ()
    stored_status: str | None = None
    stored_output_dir: str | None = None


@dataclass(frozen=True)
class RunFolder:
    run_dir: str
    run_name: str
    jobs: tuple[JobRef, ...]  # newest first


@dataclass(frozen=True)
class ValidationHistory:
    records: list[tuple[int, float]]
    problem: str | None


def run_key(path: str) -> str:
    """The identity of a run folder: its real path, case-normalised.

    Two paths to one folder (a root reached through a link, a run folder
    that is a link to another) are one run, one hold, one block.
    """
    return os.path.normcase(os.path.realpath(path))


def group_runs(jobs: Iterable[JobRef], resolve: Callable[[JobRef], Sequence[str]]) -> list[RunFolder]:
    """One ``RunFolder`` per folder the jobs resolve to, jobs newest first.

    ``resolve`` gives every folder a job belongs to (its config's, and the
    one its record persisted when that differs); the job is in each.
    """
    groups: dict[str, tuple[str, list[JobRef]]] = {}
    for job in jobs:
        seen: set[str] = set()
        for path in resolve(job):
            run_dir = os.path.abspath(path)
            key = run_key(run_dir)
            if key in seen:
                continue
            seen.add(key)
            groups.setdefault(key, (run_dir, []))[1].append(job)
    runs = []
    for run_dir, refs in groups.values():
        refs.sort(key=lambda j: j.created_at, reverse=True)
        runs.append(RunFolder(run_dir, os.path.basename(run_dir), tuple(refs)))
    return runs


def weight_prefixes(jobs: Iterable[JobRef]) -> set[str]:
    """The weight-file name prefixes the run's jobs write (resolved lora names)."""
    from app.engine.components.checkpoints import resolve_lora_name

    return {resolve_lora_name(j.config) for j in jobs}


def is_link(path: Path) -> bool:
    """A symlink or a Windows junction: never followed, sized or deleted."""
    return path.is_symlink() or path.is_junction()


def tree_bytes(path: Path) -> tuple[int, bool]:
    """``(bytes, met_a_link)`` of the files under ``path``; links are never followed."""
    total, linked = 0, False
    try:
        entries = list(os.scandir(path))
    except OSError:
        return 0, False
    for entry in entries:
        try:
            if entry.is_symlink() or entry.is_junction():
                linked = True
            elif entry.is_dir(follow_symlinks=False):
                size, inner = tree_bytes(Path(entry.path))
                total, linked = total + size, linked or inner
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total, linked


def manifest_leaves(folder: Path) -> bool:
    """True when the folder's manifest names a file outside it (absolute or ``..``)."""
    path = folder / MANIFEST_FILE
    try:
        if is_link(path) or not path.is_file():
            return False
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return False
    for rel in files:
        text = str(rel).replace("\\", "/")
        if text.startswith("/") or os.path.isabs(str(rel)) or ".." in text.split("/"):
            return True
    return False


def _weights_re(prefixes: Collection[str]) -> re.Pattern[str] | None:
    if not prefixes:
        return None
    alts = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True))
    return re.compile(rf"^(?:{alts})_(final|\d{{6,}})\.safetensors$")


def classify(name: str, is_dir: bool, prefixes: Collection[str]) -> tuple[str, int | None, bool] | None:
    """``(kind, step, is_final)`` for an item name, or None when it is not one."""
    if is_dir:
        from app.engine.components.checkpoints import _RESUMABLE_NAME_RE, _checkpoint_rank

        if not _RESUMABLE_NAME_RE.match(name):
            return None
        return ("state", None, True) if name == "final" else ("state", _checkpoint_rank(name), False)
    pattern = _weights_re(prefixes)
    m = pattern.match(name) if pattern else None
    if not m:
        return None
    return ("weights", None, True) if m.group(1) == "final" else ("weights", int(m.group(1)), False)


def _item(entry: os.DirEntry, prefixes: Collection[str], sizes: bool) -> RunItem | None:
    path = Path(entry.path)
    link = is_link(path)
    is_dir = path.is_dir() if link else entry.is_dir(follow_symlinks=False)
    found = classify(entry.name, is_dir, prefixes)
    if found is None:
        return None
    kind, step, is_final = found
    size = 0
    if sizes and not link:
        if is_dir:
            size, inner = tree_bytes(path)
            # A state folder holding a link, or whose manifest points outside it,
            # is treated as a link: never sized, validated or deleted.
            link = inner or manifest_leaves(path)
            size = 0 if link else size
        else:
            size = entry.stat(follow_symlinks=False).st_size
    return RunItem(entry.name, kind, step, is_final, size, link)


def scan_run_folder(run_dir: Path, prefixes: Collection[str], *, sizes: bool = True) -> list[RunItem]:
    """The state folders and this run's weight files directly in ``run_dir``."""
    try:
        entries = sorted(os.scandir(run_dir), key=lambda e: e.name)
    except OSError:
        return []
    items = []
    for entry in entries:
        try:
            item = _item(entry, prefixes, sizes)
        except OSError:
            continue
        if item is not None:
            items.append(item)
    return items


def _score(line: str) -> tuple[int, float] | None:
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict) or "event" in rec:
        return None
    step, mean = rec.get("step"), rec.get("mean")
    if not is_step(step):
        return None
    if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(mean):
        return None
    return step, float(mean)


def read_validation_records(run_dir: Path) -> ValidationHistory | None:
    """The run's scored validation passes; None when there is no file or it is a link.

    Marker lines (an ``event`` key), a null or non-finite mean, a step that is
    not an integer and a line cut short are not scores. Scored steps that
    repeat or go back mean the history is mixed (a trim that failed): the
    records are returned with a ``problem``, never trusted silently.
    """
    path = Path(run_dir) / METRICS_FILE
    try:
        if is_link(path):
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError as exc:
        return ValidationHistory([], f"{METRICS_FILE} is unreadable ({exc})")
    records = [s for s in map(_score, text.splitlines()) if s is not None]
    for (prev, _), (step, _) in zip(records, records[1:]):
        if step <= prev:
            problem = f"{METRICS_FILE} is mixed: step {step} follows step {prev}"
            return ValidationHistory(records, problem)
    return ValidationHistory(records, None)


def _rank(item: RunItem) -> int:
    return 10**12 if item.is_final else (item.step or 0)


def protected_folders(run_dir: Path, items: Sequence[RunItem], all_jobs: Sequence[JobRef]) -> dict[str, str]:
    """State folders that must stay: the newest resumable one, and any a job resumes from.

    ``all_jobs`` is every job record, not only this run's: a job on another
    folder may resume from a checkpoint in this one.
    """
    from app.engine.components.checkpoints import checkpoint_resumable

    out: dict[str, str] = {}
    states = sorted((i for i in items if i.kind == "state" and not i.link), key=_rank, reverse=True)
    for item in states:
        if checkpoint_resumable(Path(run_dir) / item.name)[0]:
            out[item.name] = "resume"
            break
    names = {i.name for i in items if i.kind == "state"}
    here = run_key(str(run_dir))
    for job in all_jobs:
        target = job.config.get("resume_from_checkpoint")
        if not isinstance(target, str) or not target:
            continue
        name = os.path.basename(os.path.normpath(target))
        if name in names and run_key(os.path.dirname(os.path.normpath(target))) == here:
            out[name] = "resume"
    return out
