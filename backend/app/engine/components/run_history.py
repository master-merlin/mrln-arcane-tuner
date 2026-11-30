"""One history per training: the run's append files keep only the lines of the branch now training.

Every start of a training mints a segment id. A checkpoint stores its lineage, the
ordered ``(segment, first step)`` pairs of the starts that led to its weights; a
resume inherits its checkpoint's lineage and appends its own pair. On every start
each history file keeps only the lines that inherited lineage admits, one per step:

1. Admission. A line with a ``segment`` is admitted when that segment is on the
   lineage and its step is inside the segment's span (``first_i <= step <
   first_(i+1)``, the last span ending at ``end``; a marker, a line with an
   ``event`` key, from ``first_i - 1``). A line without a segment, written before
   lines named their start, is admitted when its step is below the lineage's first
   ``first`` (below ``end`` when the lineage is empty). A line that is not a JSON
   object with an integer ``step``, or the last line cut short, is not admitted.
2. One per step. Read from the end with a bound starting at ``end``: a record
   survives when ``step < bound`` and sets the bound to its step; a marker survives
   when ``step < bound`` and sets the bound to ``min(bound, step + 1)``.

Dropped lines are set aside byte for byte in a sibling file before the history is
replaced; nothing measured is deleted.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

HISTORY_FILES: tuple[str, ...] = ("validation_metrics.jsonl", "radc_controller.jsonl")
STATE_NAME = "training_state.json"

# The most a trim reads; a larger history is left as it is and reported.
MAX_HISTORY_BYTES = 256 * 1024 * 1024

Lineage = list[tuple[str, int]]


def new_segment() -> str:
    """A fresh id for one start of a training."""
    return uuid.uuid4().hex


def _is_step(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def checked_lineage(value: Any) -> tuple[Lineage | None, str | None]:
    """``(lineage, None)`` for a well-formed stored lineage, else ``(None, why)``."""
    if not isinstance(value, list):
        return None, f"not a list: {type(value).__name__}"
    lineage: Lineage = []
    for i, entry in enumerate(value):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return None, f"entry {i} is not a [segment, first step] pair"
        segment, first = entry
        if not isinstance(segment, str) or not segment:
            return None, f"entry {i} has no segment"
        if not _is_step(first) or first < 0:
            return None, f"entry {i} has no first step of 0 or more"
        if lineage and first < lineage[-1][1]:
            return None, f"entry {i} starts before the entry before it"
        lineage.append((segment, first))
    return lineage, None


def read_lineage(checkpoint_dir: str) -> tuple[Lineage, str | None]:
    """The lineage a checkpoint stores: ``([], None)`` for one saved without it,
    ``([], "<state path>: <why>")`` for one whose lineage can't be read."""
    state_path = os.path.join(checkpoint_dir, STATE_NAME)
    try:
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError) as e:
        return [], f"{state_path}: {type(e).__name__}: {e}"
    if not isinstance(state, dict):
        return [], f"{state_path}: not a JSON object"
    if "lineage" not in state:
        return [], None
    lineage, why = checked_lineage(state["lineage"])
    if lineage is None:
        return [], f"{state_path}: lineage {why}"
    return lineage, None


def _segment_of(line: dict) -> Any:
    return line.get("segment")


def admits(lineage: Lineage, end: int | None, line: dict) -> bool:
    """Step 1 of the rule for one parsed line; ``end=None`` leaves the last span open."""
    step = line.get("step")
    if not _is_step(step):
        return False
    segment = _segment_of(line)
    if segment is None:
        bound = lineage[0][1] if lineage else end
        return bound is None or step < bound
    is_marker = "event" in line
    for i, (name, first) in enumerate(lineage):
        if name != segment:
            continue
        upper = lineage[i + 1][1] if i + 1 < len(lineage) else end
        lower = first - 1 if is_marker else first
        if step >= lower and (upper is None or step < upper):
            return True
    return False


@dataclass(frozen=True)
class Trim:
    path: str
    kept: int
    dropped: int
    unchecked: int  # kept lines without a segment: their ancestry can't be checked
    set_aside: str | None
    error: str | None


def _parse(raw: bytes) -> dict | None:
    if not raw.endswith((b"\n", b"\r")):
        return None  # cut short
    try:
        line = json.loads(raw.decode("utf-8"))
    except ValueError:  # UnicodeDecodeError is a ValueError
        return None
    if not isinstance(line, dict) or not _is_step(line.get("step")):
        return None
    return line


def _keep_flags(lines: list[bytes], first_step: int, lineage: Lineage) -> tuple[list[bool], int]:
    parsed = [_parse(raw) for raw in lines]
    keep = [False] * len(lines)
    unchecked = 0
    bound = first_step
    for i in range(len(lines) - 1, -1, -1):
        line = parsed[i]
        if line is None or not admits(lineage, first_step, line):
            continue
        step = line["step"]
        if step >= bound:
            continue
        keep[i] = True
        if _segment_of(line) is None:
            unchecked += 1
        bound = min(bound, step + 1) if "event" in line else step
    return keep, unchecked


def _set_aside_path(path: str, now: float) -> str:
    folder, name = os.path.split(path)
    stem = name[: -len(".jsonl")] if name.endswith(".jsonl") else name
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    candidate = os.path.join(folder, f"{stem}.superseded-{stamp}.jsonl")
    n = 2
    while os.path.lexists(candidate):
        candidate = os.path.join(folder, f"{stem}.superseded-{stamp}-{n}.jsonl")
        n += 1
    return candidate


def _bytes_writer(data: bytes) -> Callable[[str], None]:
    def write(tmp: str) -> None:
        with open(tmp, "wb") as f:
            f.write(data)

    return write


def _error(path: str, e: BaseException) -> str:
    return f"{path}: {type(e).__name__}: {e}"


def trim_history(
    path: str,
    first_step: int,
    lineage: Lineage,
    *,
    clock: Callable[[], float] = time.time,
) -> Trim:
    """Keep the lines of ``path`` the rule admits; set the rest aside beside it.

    Never raises ``OSError``: a failure leaves the old file whole and is returned
    in ``Trim.error``.
    """
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_HISTORY_BYTES + 1)
    except FileNotFoundError:
        return Trim(path, 0, 0, 0, None, None)
    except OSError as e:
        return Trim(path, 0, 0, 0, None, _error(path, e))
    if len(data) > MAX_HISTORY_BYTES:
        return Trim(
            path, 0, 0, 0, None, f"{path}: larger than {MAX_HISTORY_BYTES} bytes: not trimmed",
        )

    lines = data.splitlines(keepends=True)
    keep, unchecked = _keep_flags(lines, first_step, lineage)
    kept = sum(keep)
    dropped = len(lines) - kept
    if dropped == 0:
        return Trim(path, kept, 0, unchecked, None, None)

    from app.engine.components.checkpoints import _atomic_write_bytes_file

    kept_bytes = b"".join(raw for raw, k in zip(lines, keep) if k)
    dropped_bytes = b"".join(raw for raw, k in zip(lines, keep) if not k)
    try:
        set_aside = _set_aside_path(path, clock())
        _atomic_write_bytes_file(set_aside, _bytes_writer(dropped_bytes))
    except OSError as e:
        return Trim(path, 0, 0, 0, None, _error(path, e))
    try:
        _atomic_write_bytes_file(path, _bytes_writer(kept_bytes))
    except OSError as e:
        # The history stands whole, so its set-aside copy would only repeat it.
        try:
            os.remove(set_aside)
        except OSError:
            pass
        return Trim(path, 0, 0, 0, None, _error(path, e))
    return Trim(path, kept, dropped, unchecked, set_aside, None)
