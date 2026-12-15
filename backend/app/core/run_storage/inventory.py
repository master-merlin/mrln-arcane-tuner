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

STATE_RE = re.compile(r"^(final|checkpoint-(\d{3,}))$")
METRICS_FILE = "validation_metrics.jsonl"


@dataclass(frozen=True)
class JobRef:
    id: str
    status: str
    config: dict
    created_at: float
    pid: int | None


@dataclass(frozen=True)
class RunFolder:
    run_dir: str
    run_name: str
    jobs: tuple[JobRef, ...]  # newest first


def run_key(path: str) -> str:
    """The identity of a run folder: its resolved parent plus its own name.

    The parent is resolved, so a root reached through a link or written two
    ways is one folder; the name is not, so a run folder that is itself a
    link keeps its own identity instead of taking its target's.
    """
    p = Path(os.path.abspath(path))
    try:
        parent = p.parent.resolve()
    except (OSError, RuntimeError):
        parent = p.parent
    return os.path.normcase(str(parent / p.name))


def group_runs(jobs: Iterable[JobRef], resolve: Callable[[dict], str]) -> list[RunFolder]:
    """One ``RunFolder`` per folder the jobs resolve to, jobs newest first."""
    groups: dict[str, tuple[str, list[JobRef]]] = {}
    for job in jobs:
        run_dir = os.path.abspath(resolve(job.config))
        groups.setdefault(run_key(run_dir), (run_dir, []))[1].append(job)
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


def tree_bytes(path: Path) -> int:
    """Bytes of the files under ``path``; links are neither followed nor counted."""
    total = 0
    try:
        entries = list(os.scandir(path))
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_symlink() or entry.is_junction():
                continue
            if entry.is_dir(follow_symlinks=False):
                total += tree_bytes(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


def weights_re(prefixes: Collection[str]) -> re.Pattern[str] | None:
    if not prefixes:
        return None
    alts = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True))
    return re.compile(rf"^(?:{alts})_(final|\d{{6,}})\.safetensors$")


def classify(name: str, is_dir: bool, prefixes: Collection[str]) -> tuple[str, int | None, bool] | None:
    """``(kind, step, is_final)`` for an item name, or None when it is not one."""
    if is_dir:
        m = STATE_RE.match(name)
        if m:
            return ("state", None, True) if m.group(1) == "final" else ("state", int(m.group(2)), False)
        return None
    pattern = weights_re(prefixes)
    m = pattern.match(name) if pattern else None
    if not m:
        return None
    return ("weights", None, True) if m.group(1) == "final" else ("weights", int(m.group(1)), False)


def scan_run_folder(run_dir: Path, prefixes: Collection[str], *, sizes: bool = True) -> list[RunItem]:
    """The state folders and this run's weight files directly in ``run_dir``."""
    try:
        entries = sorted(os.scandir(run_dir), key=lambda e: e.name)
    except OSError:
        return []
    items: list[RunItem] = []
    for entry in entries:
        path = Path(entry.path)
        link = is_link(path)
        is_dir = path.is_dir() if link else entry.is_dir(follow_symlinks=False)
        found = classify(entry.name, is_dir, prefixes)
        if found is None:
            continue
        kind, step, is_final = found
        size = 0
        if sizes and not link:
            size = tree_bytes(path) if is_dir else entry.stat(follow_symlinks=False).st_size
        items.append(RunItem(entry.name, kind, step, is_final, size, link))
    return items


def read_validation_records(run_dir: Path) -> list[tuple[int, float]] | None:
    """``(step, mean)`` of each scored validation pass; None when no file.

    Marker lines (an ``event`` key), a null or non-finite mean, a step that is
    not an integer and a line cut short are not scores.
    """
    path = Path(run_dir) / METRICS_FILE
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError:
        return []
    out: list[tuple[int, float]] = []
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or "event" in rec:
            continue
        step, mean = rec.get("step"), rec.get("mean")
        if not isinstance(step, int) or isinstance(step, bool):
            continue
        if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(mean):
            continue
        out.append((step, float(mean)))
    return out


def _rank(item: RunItem) -> int:
    return 10**12 if item.is_final else (item.step or 0)


def protected_folders(run_dir: Path, items: Sequence[RunItem], jobs: Sequence[JobRef]) -> dict[str, str]:
    """State folders that must stay: the newest resumable one, and any a job resumes from."""
    from app.engine.components.checkpoints import checkpoint_resumable

    out: dict[str, str] = {}
    states = sorted((i for i in items if i.kind == "state" and not i.link), key=_rank, reverse=True)
    for item in states:
        if checkpoint_resumable(Path(run_dir) / item.name)[0]:
            out[item.name] = "resume"
            break
    names = {i.name for i in states}
    here = run_key(str(run_dir))
    for job in jobs:
        target = job.config.get("resume_from_checkpoint")
        if not isinstance(target, str) or not target:
            continue
        name = os.path.basename(os.path.normpath(target))
        if name in names and run_key(os.path.dirname(os.path.normpath(target))) == here:
            out[name] = "resume"
    return out
