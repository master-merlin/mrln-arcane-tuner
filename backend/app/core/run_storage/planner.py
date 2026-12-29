"""Checkpoint retention presets for one run folder: a pure planner.

A run folder holds two kinds of items: *state* folders (``checkpoint-NNNNNN``
and ``final``, the trainer's resumable state) and *weights* files (the LoRA
saved at a step, ``{name}_NNNNNN.safetensors`` / ``{name}_final.safetensors``).
Given the items, a preset id and what must stay, ``plan_cleanup`` splits them
into a delete set and a keep set with a reason per kept item. It reads nothing
and deletes nothing; the inventory and the service do that.

The preset ids are part of the public API (requests and the UI name them):
never rename one once shipped.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from app.core.run_storage.cleanup import original_name

PRESETS = (
    "keep_last",
    "keep_weights_last_state",
    "keep_final",
    "delete_all",
    "keep_every_nth",
    "keep_best_validation",
)

# A request mode beside the presets, never one of them: the caller names the items.
SELECTED = "delete_selected"

# Why a selected weights file stays when another of its step was not selected.
UNPAIRED = "its pair is not selected"

EVERY_N_MIN = 2
EVERY_N_MAX = 1000


@dataclass(frozen=True)
class RunItem:
    name: str
    kind: Literal["state", "weights"]
    step: int | None
    is_final: bool
    bytes: int
    link: bool = False
    problem: str | None = None
    digest: str | None = None  # of the files in a sized state folder (``tree_bytes``)


@dataclass(frozen=True)
class Score:
    """A validation score: the mean loss measured at ``step`` (lower is better)."""

    value: float
    step: int


@dataclass(frozen=True)
class CleanupPlan:
    delete: tuple[RunItem, ...]
    keep: tuple[tuple[RunItem, str], ...]
    bytes_freed: int


class PresetUnavailable(ValueError):
    """The preset cannot apply to this run (no final, no validation score)."""


def nearest_scores(
    steps: Iterable[int], records: Sequence[tuple[int, float]]
) -> dict[int, Score]:
    """Score each step by the newest record measured at or before it.

    Records come in file order; of several at the same step the last one wins
    (a resumed run measures again). A step before every record has no score.
    """
    by_step: dict[int, float] = {}
    for step, value in records:
        by_step[step] = value
    ordered = sorted(by_step)
    out: dict[int, Score] = {}
    for step in steps:
        pos = bisect_right(ordered, step)
        if pos:
            best = ordered[pos - 1]
            out[step] = Score(by_step[best], best)
    return out


def _saves(items: Sequence[RunItem]) -> list[RunItem]:
    """The items that count as a save of their step when a preset looks for one.

    Not a link, nor weights an interrupted removal left under another name,
    nor the rest of their step: such weights are no longer complete. A step
    saved again since has all its names back and counts.
    """
    names = {i.name for i in items}
    left = {i.name for i in items if original_name(i.name) != i.name}
    broken = {(i.step, i.is_final) for i in items if i.name in left and original_name(i.name) not in names}
    return [i for i in items if not i.link and i.name not in left
            and not (i.kind == "weights" and (i.step, i.is_final) in broken)]


def _has_final(items: Sequence[RunItem]) -> bool:
    return any(i.is_final for i in _saves(items))


def _numbered_steps(items: Sequence[RunItem]) -> list[int]:
    return sorted({i.step for i in _saves(items) if i.step is not None})


def _best_step(items: Sequence[RunItem], scores: Mapping[int, Score]) -> int | None:
    scored = [(scores[s].value, s) for s in _numbered_steps(items) if s in scores]
    return min(scored)[1] if scored else None


def preset_availability(
    items: Sequence[RunItem], scores: Mapping[int, Score]
) -> dict[str, str | None]:
    """Each preset id mapped to None (available) or the reason it is not."""
    out: dict[str, str | None] = {p: None for p in PRESETS}
    if not _has_final(items):
        out["keep_final"] = "this run has no final save"
    if _best_step(items, scores) is None:
        out["keep_best_validation"] = "no checkpoint has a validation score at or before its step"
    return out


def _last_marker(items: Sequence[RunItem]) -> tuple[str, int | None]:
    """The newest save: ("final", None) when one exists, else ("step", max step)."""
    if _has_final(items):
        return ("final", None)
    steps = _numbered_steps(items)
    return ("step", steps[-1] if steps else None)


def _is_last(item: RunItem, marker: tuple[str, int | None]) -> bool:
    kind, step = marker
    if kind == "final":
        return item.is_final
    return item.step is not None and item.step == step


def _every_nth_steps(items: Sequence[RunItem], every_n: int | None) -> set[int]:
    if every_n is None or isinstance(every_n, bool) or not (
        EVERY_N_MIN <= every_n <= EVERY_N_MAX
    ):
        raise ValueError(f"every_n must be {EVERY_N_MIN} to {EVERY_N_MAX}")
    steps = _numbered_steps(items)
    kept = {s for pos, s in enumerate(steps, start=1) if pos % every_n == 0}
    if steps:
        kept.add(steps[-1])
    return kept


def _preset_keeps(
    items: Sequence[RunItem],
    preset: str,
    every_n: int | None,
    scores: Mapping[int, Score],
):
    """A predicate: does the preset itself keep this item?"""
    if preset == "delete_all":
        return lambda i: False
    if preset == "keep_last":
        marker = _last_marker(items)
        if marker == ("step", None):
            return lambda i: True  # only leftovers: there is no last save to keep instead
        return lambda i: _is_last(i, marker)
    if preset == "keep_weights_last_state":
        marker = _last_marker(items)
        return lambda i: i.kind == "weights" or _is_last(i, marker)
    if preset == "keep_final":
        if not _has_final(items):
            raise PresetUnavailable("this run has no final save")
        return lambda i: i.is_final
    if preset == "keep_every_nth":
        kept = _every_nth_steps(items, every_n)
        if not kept and not _has_final(items):
            return lambda i: True
        return lambda i: i.is_final or i.step in kept
    if preset == "keep_best_validation":
        best = _best_step(items, scores)
        if best is None:
            raise PresetUnavailable("no checkpoint has a validation score")
        return lambda i: i.is_final or i.step == best
    raise ValueError(f"unknown preset: {preset}")


def _selection_keeps(names: Collection[str] | None):
    """A predicate: is this item outside the selection?"""
    if not names:
        raise ValueError(f"names is required for {SELECTED}")
    chosen = frozenset(names)
    return lambda i: i.name not in chosen


def _held(item: RunItem) -> str | None:
    return "link" if item.link else item.problem


def _group_holds(
    items: Sequence[RunItem], chosen: Collection[str] | None
) -> dict[tuple[int | None, bool], str]:
    """Weights of one step go or stay together: a held member keeps the group,
    and so does one left out of the selection ``chosen``."""
    holds: dict[tuple[int | None, bool], str] = {}
    for item in items:
        reason = _held(item)
        if item.kind == "weights" and reason:
            holds.setdefault((item.step, item.is_final), reason)
    for item in items:
        if chosen is not None and item.kind == "weights" and item.name not in chosen:
            holds.setdefault((item.step, item.is_final), UNPAIRED)
    return holds


def _hold(item: RunItem, groups: Mapping[tuple[int | None, bool], str]) -> str | None:
    if reason := _held(item):
        return reason
    return groups.get((item.step, item.is_final)) if item.kind == "weights" else None


def plan_cleanup(
    items: Sequence[RunItem],
    preset: str,
    *,
    every_n: int | None = None,
    protected: Mapping[str, str] | None = None,
    scores: Mapping[int, Score] | None = None,
    names: Collection[str] | None = None,
) -> CleanupPlan:
    """Split ``items`` into what ``preset`` deletes and what stays, with why.

    A link is never deleted (reason ``"link"``), nor an item with a ``problem``
    (reason the problem); either keeps every weights file of its step. A
    ``protected`` name keeps its given reason under every preset except
    ``delete_all``. ``final`` (folder and file) goes only under ``delete_all``.

    ``SELECTED`` deletes the items in ``names`` and, like ``delete_all``,
    takes a protected or final one too: the user named it. A weights file
    named without the others of its step stays (``UNPAIRED``).
    """
    protected = {} if preset in ("delete_all", SELECTED) else protected or {}
    keeps = _selection_keeps(names) if preset == SELECTED else _preset_keeps(items, preset, every_n, scores or {})
    groups = _group_holds(items, names if preset == SELECTED else None)
    delete: list[RunItem] = []
    keep: list[tuple[RunItem, str]] = []
    for item in items:
        reason = _hold(item, groups)
        if reason == UNPAIRED and keeps(item):
            reason = "preset"  # the one not selected: nobody asked for it
        if reason:
            keep.append((item, reason))
        elif item.name in protected:
            keep.append((item, protected[item.name]))
        elif keeps(item):
            keep.append((item, "preset"))
        else:
            delete.append(item)
    return CleanupPlan(tuple(delete), tuple(keep), sum(i.bytes for i in delete))
