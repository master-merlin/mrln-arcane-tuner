"""Whether each arm is a candidate to replace the family default, and what the controller decided.

The verdict quotes ``validation_compare``'s pair verdict against the baseline arm (the family
default); the noise floor rule is that module's, never recomputed here. One rule order on every
path: an unaccepted run first, then no comparison, then the pair's own ``no verdict``, then
within the floor, then the direction of a gap that beats it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from app.engine.core import validation_compare as vc

CANDIDATE = "candidate"
NOT_CANDIDATE = "not a candidate"
NO_VERDICT = "no verdict"
WORSE = "worse than the family default by more than the noise floor"
_NO_VERDICT_PREFIX = "no verdict"


def _pair(result: dict, baseline: str, arm: str) -> tuple[dict, float] | None:
    """The pair of ``arm`` and the baseline, and the sign that turns its gap into the arm's loss
    minus the baseline's (the pair's gap reads its first arm minus its second)."""
    for pair in result.get("pairs") or []:
        if (pair["a"], pair["b"]) == (arm, baseline):
            return pair, 1.0
        if (pair["a"], pair["b"]) == (baseline, arm):
            return pair, -1.0
    return None


def _verdict(verdict: str, reason: str, gap: float | None = None) -> dict:
    return {"verdict": verdict, "reason": reason, "gap": gap}


def _arm_verdict(result: dict, baseline: str, arm: str) -> dict:
    found = _pair(result, baseline, arm)
    if found is None:
        return _verdict(NO_VERDICT, f"no pair of {arm} and {baseline} was compared")
    pair, sign = found
    overall = pair["overall"]
    verdict = str(overall["verdict"])
    gap = None if overall.get("gap") is None else sign * float(overall["gap"])
    if verdict.startswith(_NO_VERDICT_PREFIX):
        return _verdict(NO_VERDICT, verdict[len(_NO_VERDICT_PREFIX):].lstrip(": ") or verdict, gap)
    if verdict == vc.WITHIN:
        return _verdict(NOT_CANDIDATE, vc.WITHIN, gap)
    if verdict == vc.BEATS:
        if gap is not None and gap < 0:
            return _verdict(CANDIDATE, vc.BEATS, gap)
        return _verdict(NOT_CANDIDATE, WORSE, gap)
    return _verdict(NO_VERDICT, f"the pair's verdict {verdict!r} is none this rule knows", gap)


def promotion(baseline: str | None, arms: Sequence[str], rows: list[dict], result: dict | None,
              compare_error: str | None) -> dict | None:
    """``{"baseline", "floor", "arms": {arm: {"verdict", "reason", "gap"}}}`` for every arm but the
    baseline, or None without a baseline. ``gap`` is the arm's held-out loss minus the baseline's."""
    if baseline is None:
        return None
    others = [arm for arm in arms if arm != baseline]
    floor = ((result or {}).get("floor") or {}).get("overall")
    unaccepted = [row["label"] for row in rows if not row.get("accepted")]
    if unaccepted:
        why = "not every run was accepted: " + ", ".join(unaccepted)
        verdicts = {arm: _verdict(NO_VERDICT, why) for arm in others}
    elif result is None:
        verdicts = {arm: _verdict(NO_VERDICT, compare_error or "nothing was compared") for arm in others}
    else:
        verdicts = {arm: _arm_verdict(result, baseline, arm) for arm in others}
    return {"baseline": baseline, "floor": floor, "arms": verdicts}


def decisions(folder: Path) -> dict | None:
    """The controller's decision log summed up: each action's count, the event lines, the lines
    skipped (cut short, or of another schema) and the last table version; None when it has no line.
    Reads only ``action``, ``event`` and ``version``, so a log with more fields reads the same."""
    from app.engine.components.radc_controller.log import read_decisions

    lines, skipped = read_decisions(str(folder))
    if not lines and not skipped:
        return None
    actions = Counter(str(line["action"]) for line in lines if line.get("action") is not None)
    versions = [line.get("version") for line in lines if line.get("version") is not None]
    return {
        "actions": dict(actions),
        "events": sum(1 for line in lines if line.get("event") is not None),
        "skipped": skipped,
        "last_version": int(versions[-1]) if versions else None,
    }
