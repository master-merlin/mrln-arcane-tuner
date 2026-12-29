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

import dataclasses
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.core.naming import model_part_from_definition_id
from app.core.run_storage.cleanup import original_name
from app.core.run_storage.planner import EXPERTS, RunItem, is_leftover
from app.engine.components import run_history
from app.engine.components.run_history import is_step
from app.engine.core.validation_compare import METRICS_FILE

STATE_FILE = "training_state.json"
# The trainer runs with the backend root as its working directory: a relative
# path in a record (a resume target, a weights file) is relative to it.
BACKEND_ROOT = Path(__file__).resolve().parents[3]
# Whether the OS collapses ``..`` lexically before following a link (Windows).
# On POSIX a ``..`` after a link steps out of the link's target, so only the
# filesystem (``run_key``) may resolve it: a path is never normalised there.
LEXICAL_PARENT = os.name == "nt"


def anchored(path: str) -> str:
    """A recorded path as the trainer meant it: a relative one joins the backend root.

    Normalised lexically only where the OS does the same (``LEXICAL_PARENT``).
    """
    joined = path if os.path.isabs(path) else os.path.join(str(BACKEND_ROOT), path)
    return os.path.normpath(joined) if LEXICAL_PARENT else joined


def absolute(path: str) -> str:
    """``path`` made absolute against the CWD, normalised only where the OS
    does the same (``LEXICAL_PARENT``)."""
    if LEXICAL_PARENT:
        return os.path.abspath(path)
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


def parent_of(path: str) -> str:
    """The folder holding ``path``, by the OS's own reading of ``..``."""
    if LEXICAL_PARENT:
        return os.path.dirname(os.path.normpath(path))
    return os.path.dirname(path.rstrip(os.sep) or path)


def real_child(path: str, parent: str) -> tuple[Path | None, str | None]:
    """``path``'s real path when it is one real folder directly in ``parent``, or a refusal.

    Both sides are resolved strictly by the filesystem, so ``..`` is read as
    the OS reads it. ``path`` itself must not be a link or junction (even one
    pointing back into ``parent``), and its name must be a plain segment;
    ``parent`` may be reached through a link. A path that cannot be resolved
    is refused, never passed, and the refusal names the error. The returned
    path is the one to use, on read and on store: never the unresolved input.
    The resolved path is checked again (same name, still no link), so a
    folder swapped for a link between the check and the resolve is refused.
    """
    try:
        target = Path(path)
        if target.name in ("", ".", "..") or is_link(target):
            return None, "it is a link or not a plain folder name"
        real = target.resolve(strict=True)
        if _comparable(real.name) != _comparable(target.name) or is_link(real):
            return None, "it changed into a link or another folder while it was read"
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"it cannot be resolved ({type(exc).__name__}: {exc})"
    try:
        real_parent = Path(parent).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"its folder cannot be resolved ({type(exc).__name__}: {exc})"
    if _comparable(str(real.parent)) != _comparable(str(real_parent)):
        return None, "its real path is not directly in its folder's"
    return real, None


def _comparable(path: str) -> str:
    """``path`` as Windows compares it: no extended-length prefix, case folded.

    A long path can resolve with the ``\\\\?\\`` prefix while a shorter one
    (its parent) does not; both name the same folder.
    """
    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\UNC\\"):
        path = "\\\\" + path[len("\\\\?\\UNC\\"):]
    elif path.startswith("\\\\?\\"):
        path = path[len("\\\\?\\"):]
    return os.path.normcase(path)


@dataclass(frozen=True)
class JobRef:
    id: str
    status: str
    config: dict
    created_at: float
    pids: tuple[int, ...] = ()
    stored_status: str | None = None
    stored_output_dir: str | None = None
    lora_files: tuple[str, ...] = ()  # the weights its record lists (checkpoints rows)
    dataset_names: tuple[str, ...] = ()  # the datasets its record lists (job_datasets rows)
    config_error: str | None = None  # the stored config could not be read
    finished_at: float | None = None  # when its last run ended; None: unknown or not over
    folder_keys: frozenset[str] | None = None  # the folders its config acts on, read once; None: not read yet


@dataclass(frozen=True)
class RunFolder:
    run_dir: str
    run_name: str
    jobs: tuple[JobRef, ...]  # newest first
    root: str = ""  # the output root the folder must stay inside
    run_id: str = ""  # what a client addresses the run by: never a path
    config_jobs: frozenset[str] = frozenset()  # jobs whose config names this folder


class InventoryError(OSError):
    """A run folder that exists could not be listed: never read as empty."""


@dataclass(frozen=True)
class TreeSize:
    bytes: int
    linked: bool
    error: str | None
    digest: str | None = None  # of every file's path, identity, size and times; None with an error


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


def run_id_of(key: str) -> str:
    """The id a client addresses a run by: 16 hex of the sha256 of its key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def group_runs(
    jobs: Iterable[JobRef], resolve: Callable[[JobRef], Sequence[tuple[str, str, bool]]]
) -> list[RunFolder]:
    """One ``RunFolder`` per folder the jobs resolve to, jobs newest first.

    ``resolve`` gives every folder a job belongs to as ``(dir, root,
    from_config)``: its config's, and the one its record persisted when that
    differs; the job is in each.
    """
    groups: dict[str, tuple[str, str, list[JobRef], set[str]]] = {}
    for job in jobs:
        seen: set[str] = set()
        for path, root, from_config in resolve(job):
            # Never a lexical ``..`` collapse the OS doesn't make (``absolute``):
            # every later ``run_key`` of the run's folder, and its containment
            # in the root, must match the filesystem's reading.
            run_dir = absolute(path)
            key = run_key(run_dir)
            group = groups.setdefault(key, (run_dir, absolute(root), [], set()))
            if from_config:
                group[3].add(job.id)
            if key not in seen:
                seen.add(key)
                group[2].append(job)
    runs = []
    for key, (run_dir, root, refs, config_jobs) in groups.items():
        refs.sort(key=lambda j: j.created_at, reverse=True)
        runs.append(RunFolder(run_dir, os.path.basename(run_dir), tuple(refs), root,
                              run_id_of(key), frozenset(config_jobs)))
    return runs


_EXPERT = f"(?:{'|'.join(EXPERTS)})?"
_LORA_FILE_RE = re.compile(rf"^(.+)_(?:final|\d{{6,}}){_EXPERT}\.safetensors$")


def run_prefixes(run: RunFolder, recorded: Collection[str] = ()) -> set[str]:
    """The weight-file name prefixes written into this folder.

    The resolved lora names of the jobs whose config names the folder, the
    prefixes of the weights any of its jobs' records list inside it, and the
    ones its saves recorded (``read_recorded``): a job whose config was
    renamed since keeps its old files.
    """
    from app.engine.components.checkpoints import resolve_lora_name

    out = {resolve_lora_name(j.config) for j in run.jobs if j.id in run.config_jobs}
    out.update(recorded)
    here = run_key(run.run_dir)
    for job in run.jobs:
        for path in job.lora_files:
            m = _LORA_FILE_RE.match(os.path.basename(path))
            if m and run_key(os.path.dirname(anchored(path))) == here:
                out.add(m.group(1))
    return out


def folder_prefixes(run: RunFolder) -> set[str]:
    """The LoRA name in the folder's own name, ``{lora_name}_{model}``, for each
    model of its jobs: a job renamed since keeps its old weights even when no
    save that recorded the old name is left."""
    out = set()
    for job in run.jobs:
        model = model_part_from_definition_id(str(job.config.get("definition_id") or ""))
        lora = run.run_name.removesuffix(f"_{model}") if model else ""
        if lora and lora != run.run_name:
            out.add(lora)
    return out


def _config_datasets(config: object) -> set[str]:
    datasets = config.get("datasets") if isinstance(config, dict) else None
    if not isinstance(datasets, list):
        return set()
    return {str(d["dataset_name"]) for d in datasets if isinstance(d, dict) and d.get("dataset_name")}


@dataclass(frozen=True)
class Recorded:
    """What the run's saves recorded of their training: datasets (None when no
    record could be read) and the weight prefixes their configs name."""

    datasets: set[str] | None
    prefixes: set[str]
    problems: dict[str, str] = dataclasses.field(default_factory=dict)  # state folder -> why unreadable


def read_state(folder: Path) -> tuple[object, str | None]:
    """``(record, problem)`` of the folder's ``training_state.json``.

    No record (missing, a link) is ``(None, None)``. One that is there but
    can't be read (locked, access denied) is a problem: such a folder may be
    in use and is never deleted. So is one ``load_checkpoint`` can't use (not
    JSON, not an object, no step number, a config that is no object): such a
    save is kept, and never counts as the newest resumable one, so the newest
    save the trainer could really load is kept beside it.
    """
    path = Path(folder) / STATE_FILE
    try:
        if is_link(path):
            return None, None
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"unreadable: {STATE_FILE} ({exc})"
    except ValueError as exc:
        return None, f"unreadable: {STATE_FILE} is not JSON ({type(exc).__name__})"
    if not isinstance(state, dict):
        return None, f"unreadable: {STATE_FILE} is not a JSON object"
    if not is_step(state.get("global_step", 0)):
        return None, f"unreadable: {STATE_FILE} has global_step {state.get('global_step')!r}"
    if not isinstance(state.get("config") or {}, dict):
        return None, f"unreadable: {STATE_FILE} has a config that is no object"
    return state, None


def read_recorded(run_dir: Path, items: Sequence[RunItem]) -> Recorded:
    """The training config each state folder recorded (``training_state.json``).

    A state folder that is (or holds) a link, has a problem, or whose record
    is itself a link is never read. One whose record can't be read is named
    in ``problems``.
    """
    from app.engine.components.checkpoints import resolve_lora_name

    datasets: set[str] | None = None
    prefixes: set[str] = set()
    problems: dict[str, str] = {}
    for item in items:
        if item.kind != "state" or item.link or item.problem:
            continue
        state, problem = read_state(Path(run_dir) / item.name)
        if problem:
            problems[item.name] = problem
        config = state.get("config") if isinstance(state, dict) else None
        if isinstance(config, dict):
            datasets = (datasets or set()) | _config_datasets(config)
            prefixes.add(resolve_lora_name(config))
    return Recorded(datasets, prefixes, problems)


def run_datasets(run: RunFolder, recorded: Collection[str] | None = None) -> list[str]:
    """Datasets the run trained on.

    The ones its saves recorded (``read_recorded``) when there are any; else,
    as a fallback, each job's own record (``job_datasets`` rows) when it has
    one, its current config's datasets otherwise (a config can be edited
    after the training).
    """
    if recorded:
        return sorted(recorded)
    names: set[str] = set()
    for job in run.jobs:
        rows = {n for n in job.dataset_names if n}
        names |= rows or _config_datasets(job.config)
    return sorted(names)


def is_link(path: Path) -> bool:
    """A symlink or a Windows junction: never followed, sized or deleted."""
    return path.is_symlink() or path.is_junction()


def tree_bytes(path: Path) -> TreeSize:
    """The bytes of the files under ``path``, whether it holds a link, the
    first entry that could not be read, and a digest that changes with any
    file's path, identity, size or change time; links are never followed.

    Sizes and times come from ``os.lstat``: on Windows a directory listing can
    still give the old ones for a file rewritten in place.
    """
    total, linked = 0, False
    seen: list[tuple] = []
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except OSError as exc:
        return TreeSize(0, False, str(exc))
    for entry in entries:
        try:
            if entry.is_symlink() or entry.is_junction():
                linked = True
            elif entry.is_dir(follow_symlinks=False):
                inner = tree_bytes(Path(entry.path))
                if inner.error:
                    return TreeSize(0, linked or inner.linked, inner.error)
                total, linked = total + inner.bytes, linked or inner.linked
                seen.append((entry.name, inner.digest))
            elif entry.is_file(follow_symlinks=False):
                st = os.lstat(entry.path)
                total += st.st_size
                # A file put in its place can carry the old time; only on
                # Windows is ``st_ctime`` the creation, not the last change.
                changed = None if os.name == "nt" else st.st_ctime_ns
                seen.append((entry.name, st.st_ino, st.st_size, st.st_mtime_ns, changed))
        except OSError as exc:
            return TreeSize(0, linked, str(exc))
    return TreeSize(total, linked, None, hashlib.sha256(json.dumps(seen).encode()).hexdigest())


def _name_leaves(rel: object) -> bool:
    text = str(rel)
    if not text:
        return True
    win, posix = PureWindowsPath(text), PurePosixPath(text)
    if win.drive or win.root or posix.is_absolute() or ".." in win.parts or ".." in posix.parts:
        return True
    # The resume check joins the name's ``/`` parts one by one: a part that
    # holds a drive (``adapter/D:/x.bin``) or is rooted (``adapter/\\x.pt``)
    # would restart the path there.
    return any(PureWindowsPath(part).drive or PureWindowsPath(part).root for part in text.split("/"))


def manifest_check(folder: Path) -> tuple[bool, str | None]:
    """``(leaves, problem)`` of the folder's manifest.

    ``leaves``: it names a file that may lie outside the folder (an empty
    name, a drive or root in Windows form, an absolute POSIX path, a ``..``
    part in either form, a part holding a drive). ``problem``: it exists but
    cannot be read; a missing manifest is neither.
    """
    from app.engine.components.checkpoints import MANIFEST_NAME

    path = folder / MANIFEST_NAME
    try:
        if not os.path.lexists(path):
            return False, None
        if is_link(path):
            return True, None
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable: {MANIFEST_NAME} ({exc})"
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return False, None
    return any(_name_leaves(rel) for rel in files), None


Weights = re.Pattern[str] | None  # the run's weight-file names; None matches none


def weights_pattern(prefixes: Collection[str]) -> Weights:
    """The weight-file names of these prefixes, compiled once per scan."""
    if not prefixes:
        return None
    alts = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True))
    return re.compile(rf"^(?:{alts})_(final|\d{{6,}}){_EXPERT}\.safetensors$")


def classify(name: str, is_dir: bool, weights: Weights) -> tuple[str, int | None, bool] | None:
    """``(kind, step, is_final)`` for an item name, or None when it is not one.

    One a cleanup moved aside and never removed (a crash) is still an item of its step.
    """
    name = original_name(name)
    if is_dir:
        from app.engine.components.checkpoints import _RESUMABLE_NAME_RE, _checkpoint_rank

        if not _RESUMABLE_NAME_RE.match(name):
            return None
        return ("state", None, True) if name == "final" else ("state", _checkpoint_rank(name), False)
    m = weights.match(name) if weights else None
    if not m:
        return None
    return ("weights", None, True) if m.group(1) == "final" else ("weights", int(m.group(1)), False)


def _by_name(name: str, weights: Weights) -> tuple[str, int | None, bool] | None:
    """What an entry is by its name alone (a link, or one whose type can't be read)."""
    return classify(name, True, weights) or classify(name, False, weights)


def _unreadable(name: str, weights: Weights, exc: OSError) -> RunItem | None:
    found = _by_name(name, weights)
    if found is None:
        return None
    return RunItem(name, *found, 0, problem=f"unreadable: {exc}")


def _item(entry: os.DirEntry, weights: Weights, sizes: bool) -> RunItem | None:
    path = Path(entry.path)
    try:
        link = is_link(path)
        found = _by_name(entry.name, weights) if link else classify(
            entry.name, entry.is_dir(follow_symlinks=False), weights
        )
    except OSError as exc:
        return _unreadable(entry.name, weights, exc)
    if found is None:
        return None
    kind, step, is_final = found
    if link or not sizes:
        return RunItem(entry.name, kind, step, is_final, 0, link)
    if kind == "state":
        tree = tree_bytes(path)
        if tree.error:
            return RunItem(entry.name, kind, step, is_final, 0, problem=f"unreadable: {tree.error}")
        # A state folder holding a link, or whose manifest points outside it,
        # is treated as a link: never sized, validated or deleted.
        leaves, problem = manifest_check(path)
        linked = tree.linked or leaves
        if problem and not linked:
            return RunItem(entry.name, kind, step, is_final, 0, problem=problem)
        return RunItem(entry.name, kind, step, is_final, 0 if linked else tree.bytes, linked, digest=tree.digest)
    try:
        size = entry.stat(follow_symlinks=False).st_size
    except OSError as exc:
        return _unreadable(entry.name, weights, exc)
    return RunItem(entry.name, kind, step, is_final, size)


def list_run_folder(run_dir: Path) -> list[os.DirEntry]:
    """The entries directly in ``run_dir``, by name: none for a missing folder;
    ``InventoryError`` for one that can't be listed."""
    try:
        return sorted(os.scandir(run_dir), key=lambda e: e.name)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise InventoryError(f"the run folder cannot be listed ({exc})") from exc


def items_of(entries: Iterable[os.DirEntry], prefixes: Collection[str], *, sizes: bool = True) -> list[RunItem]:
    """The state folders and this run's weight files among ``entries``.

    An entry that can't be read is an item with a ``problem`` and no bytes,
    never left out.
    """
    weights = weights_pattern(prefixes)
    return [item for entry in entries if (item := _item(entry, weights, sizes)) is not None]


def scan_run_folder(run_dir: Path, prefixes: Collection[str], *, sizes: bool = True) -> list[RunItem]:
    """The state folders and this run's weight files directly in ``run_dir``
    (``list_run_folder``, then ``items_of``)."""
    return items_of(list_run_folder(run_dir), prefixes, sizes=sizes)


def _record(line: str) -> dict | None:
    """A validation pass of the file: a JSON object with an integer step, no marker."""
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict) or "event" in rec or not is_step(rec.get("step")):
        return None
    return rec


def _score(rec: dict) -> tuple[int, float] | None:
    mean = rec.get("mean")
    if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(mean):
        return None
    return rec["step"], float(mean)


def _lineage_problem(records: Sequence[dict]) -> str | None:
    """Why the passes are not one training's branch (as ``validation_compare`` checks), or None."""
    tagged = False
    for rec in records:
        if rec.get("segment") is not None:
            tagged = True
        elif tagged:
            return f"{METRICS_FILE} is mixed: an untagged record at step {rec['step']} follows tagged ones"
    newest = next((r for r in reversed(records) if "lineage" in r), None)
    if newest is None:
        return None
    lineage, why = run_history.checked_lineage(newest["lineage"])
    if lineage is None:
        return f"{METRICS_FILE} is mixed: the last lineage is unreadable ({why})"
    for rec in records:
        if not run_history.admits(lineage, None, rec):
            return f"{METRICS_FILE} is mixed: step {rec['step']} was not written on the branch of the last record"
    return None


def read_validation_records(run_dir: Path) -> ValidationHistory | None:
    """The run's scored validation passes; None when there is no file or it is a link.

    Marker lines (an ``event`` key), a null or non-finite mean, a step that is
    not an integer and a line cut short are not scores. Scored steps that
    repeat or go back, an untagged pass after a tagged one, or a pass off the
    newest pass's lineage mean the history is mixed (a trim that failed, or
    another branch): the records are returned with a ``problem``, never
    trusted silently.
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
    passes = [r for r in map(_record, text.splitlines()) if r is not None]
    records = [s for s in map(_score, passes) if s is not None]
    # Every pass counts for the order, an unscored one (a null mean) too.
    steps = [r["step"] for r in passes]
    for prev, step in zip(steps, steps[1:]):
        if step <= prev:
            problem = f"{METRICS_FILE} is mixed: step {step} follows step {prev}"
            return ValidationHistory(records, problem)
    return ValidationHistory(records, _lineage_problem(passes))


def protected_folders(run_dir: Path, items: Sequence[RunItem], all_jobs: Sequence[JobRef]) -> dict[str, str]:
    """State folders that must stay: the newest resumable one, and any a job resumes from.

    ``all_jobs`` is every job record, not only this run's: a job on another
    folder may resume from a checkpoint in this one.
    """
    from app.engine.components.checkpoints import _checkpoint_content_intact, _resume_order

    out: dict[str, str] = {}
    states = sorted(
        (i for i in items if i.kind == "state" and not (i.link or i.problem) and not is_leftover(i)),
        key=lambda i: _resume_order(i.name), reverse=True,
    )
    for item in states:
        try:
            intact = _checkpoint_content_intact(str(Path(run_dir) / item.name))[0]
        except PermissionError as exc:
            # A lock proves nothing: it may be the resume target. Kept, named.
            out[item.name] = f"unreadable: a file in it is locked ({exc})"
            continue
        if intact:
            out[item.name] = "resume"
            break
    # A link item is never resolved (that would read its target); it stays anyway.
    by_key = {run_key(str(Path(run_dir) / i.name)): i.name for i in items if i.kind == "state" and not i.link}
    for job in all_jobs:
        target = job.config.get("resume_from_checkpoint")
        if not isinstance(target, str) or not target:
            continue
        name = by_key.get(run_key(anchored(target)))
        if name is not None:
            out.setdefault(name, "resume")  # a lock found above stays the folder's problem
    return out
