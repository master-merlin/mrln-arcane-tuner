"""Proposals for the band table and the bounds every emitted table meets at once.

Four bounds, each a convex set the (feasible) base lies in: ``floor`` (every band at least the
larger of ``exploration_mass / K`` and the sampler's own floor, held exactly), ``change`` (at most ``max_change`` in total variation from the anchor),
``smoothness`` (no band boosted more than ``max_step`` times its neighbour, relative to the base)
and, when given, ``cap`` (at most ``cap`` in total variation from the base). They are never
applied one after another: :func:`constrain` moves along one line inside their common set.
Pure functions; no torch.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.engine.components.radc_controller.estimate import Estimate

SLACK = 1e-12
BISECTIONS = 60
SMOOTHING = (0.25, 0.5, 0.25)
FLOOR, CHANGE, SMOOTHNESS, CAP = "floor", "change", "smoothness", "cap"
REPAIRED, REFUSED = "repaired", "refused"


@dataclass(frozen=True)
class Limits:
    exploration_mass: float = 0.08
    max_change: float = 0.10
    feedback_weight: float = 0.5
    max_step: float = 2.0
    sampler_floor: float = 0.0  # the band-table sampler's band_table_floor, which it holds exactly

    def floor(self, bands: int) -> float:
        return max(self.exploration_mass / bands, self.sampler_floor)


def total_variation(a: Sequence[float], b: Sequence[float]) -> float:
    """Half the L1 distance between two tables."""
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b, strict=True))


def roughness(table: Sequence[float], base: Sequence[float]) -> float:
    """The largest ratio between two neighbouring bands' ``table[b] / base[b]`` (1.0 for the base)."""
    ratios = [t / b if b > 0 else math.inf for t, b in zip(table, base, strict=True)]
    worst = 1.0
    for a, b in zip(ratios, ratios[1:]):
        if a <= 0 or b <= 0 or math.isinf(a) or math.isinf(b):
            if a != b:
                return math.inf
            continue
        worst = max(worst, a / b, b / a)
    return worst


def broken_bounds(table, anchor, base, limits: Limits, cap: float | None) -> tuple[str, ...]:
    """The bounds ``table`` breaks: the floor exactly (the sampler refuses a band a hair under
    it), the others with a slack of 1e-12."""
    broken = []
    if min(table) < limits.floor(len(table)):
        broken.append(FLOOR)
    if total_variation(table, anchor) > limits.max_change + SLACK:
        broken.append(CHANGE)
    if roughness(table, base) > limits.max_step + SLACK:
        broken.append(SMOOTHNESS)
    if cap is not None and total_variation(table, base) > cap + SLACK:
        broken.append(CAP)
    return tuple(broken)


def _valid(table, bands: int) -> bool:
    try:
        values = [float(v) for v in table]
    except (TypeError, ValueError):
        return False
    return len(values) == bands and all(math.isfinite(v) and v >= 0 for v in values) and sum(values) > 0


def _normalised(table) -> tuple[float, ...]:
    """``table`` divided by its sum; one that already sums to 1 within 1e-12 is kept bit for bit,
    so a table this module emitted passes again unchanged."""
    values = [float(v) for v in table]
    total = sum(values)
    if abs(total - 1.0) <= SLACK:
        return tuple(values)
    return tuple(v / total for v in values)


def _toward(start, end, share: float) -> tuple[float, ...]:
    """The point ``share`` of the way from ``start`` to ``end``; the whole way is ``end`` exactly."""
    if share >= 1.0:
        return tuple(float(b) for b in end)
    return tuple(a + share * (b - a) for a, b in zip(start, end, strict=True))


def _smallest_share(start, end, feasible) -> float:
    """The smallest share of the way from ``start`` to ``end`` (feasible) at which ``feasible``
    holds, by bisection keeping the feasible end."""
    low, high = 0.0, 1.0
    for _ in range(BISECTIONS):
        middle = (low + high) / 2.0
        if feasible(_toward(start, end, middle)):
            high = middle
        else:
            low = middle
    return high


def _largest_share(start, end, feasible) -> float:
    """The largest share of the way from ``start`` (feasible) to ``end`` at which ``feasible`` holds."""
    low, high = 0.0, 1.0
    for _ in range(BISECTIONS):
        middle = (low + high) / 2.0
        if feasible(_toward(start, end, middle)):
            low = middle
        else:
            high = middle
    return low


def feasible_base(base: Sequence[float], limits: Limits) -> tuple[float, ...]:
    """``base`` normalised and, where a band lies under the floor, moved toward the uniform table
    by the smallest share that lifts every band to it."""
    bands = len(base)
    if bands < 1 or not _valid(base, bands):
        raise ValueError(f"the base table {list(base)} is no table of probabilities")
    table = _normalised(base)
    floor = limits.floor(bands)
    if min(table) >= floor:
        return table
    uniform = tuple([1.0 / bands] * bands)
    share = _smallest_share(table, uniform, lambda t: min(t) >= floor)
    return _toward(table, uniform, share)


def _smoothed(weights: list[float]) -> list[float]:
    bands = len(weights)
    if bands < 2:
        return list(weights)

    def at(i: int) -> float:
        if i < 0:
            i = -i
        if i >= bands:
            i = 2 * (bands - 1) - i
        return weights[i]

    left, middle, right = SMOOTHING
    return [left * at(b - 1) + middle * at(b) + right * at(b + 1) for b in range(bands)]


def propose(base: Sequence[float], estimate: Estimate, limits: Limits) -> tuple[float, ...] | None:
    """The base leaned toward the bands still learning; ``None`` with fewer than 2 known bands or
    no positive value. An unknown band takes the known bands' mean."""
    known = [max(b.value, 0.0) for b in estimate.bands if b.value is not None]
    if len(known) < 2 or not any(w > 0 for w in known):
        return None
    mean = sum(known) / len(known)
    weights = [max(b.value, 0.0) if b.value is not None else mean for b in estimate.bands]
    weighted = [p * w for p, w in zip(base, _smoothed(weights), strict=True)]
    total = sum(weighted)
    if not total > 0:
        return None
    feedback = [w / total for w in weighted]
    keep = 1.0 - limits.feedback_weight
    return tuple(keep * p + limits.feedback_weight * f for p, f in zip(base, feedback, strict=True))


def _anchor(previous, base, limits: Limits, cap: float | None) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """``previous`` when it breaks no bound, else moved toward ``base`` just far enough."""
    bands = len(base)
    if not _valid(previous, bands):
        return tuple(base), (REPAIRED,)
    previous = tuple(float(v) for v in previous)
    if not broken_bounds(previous, previous, base, limits, cap):
        return previous, ()
    share = _smallest_share(previous, base, lambda t: not broken_bounds(t, t, base, limits, cap))
    return _toward(previous, base, share), (REPAIRED,)


def constrain(candidate, previous, base, limits: Limits,
              cap: float | None = None) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """The table to emit for ``candidate`` and the limits it met: within every bound at once.

    The change bound is measured from the anchor (``previous``, repaired if it breaks a bound).
    A broken candidate gives the anchor; a feasible one is returned as it is; any other is moved
    from the anchor toward it as far as every bound allows.
    """
    base = tuple(float(v) for v in base)
    anchor, limits_hit = _anchor(previous, base, limits, cap)
    if not _valid(candidate, len(base)):
        result, limits_hit = anchor, (*limits_hit, REFUSED)
    else:
        target = _normalised(candidate)
        broken = broken_bounds(target, anchor, base, limits, cap)
        if not broken:
            result = target
        else:
            share = _largest_share(anchor, target, lambda t: not broken_bounds(t, anchor, base, limits, cap))
            result = _toward(anchor, target, share)
            limits_hit = (*limits_hit, *broken)
    if still := broken_bounds(result, anchor, base, limits, cap):
        raise ValueError(f"the constrained table {list(result)} still breaks {', '.join(still)}")
    return result, limits_hit
