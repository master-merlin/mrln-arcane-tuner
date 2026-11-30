"""Whether each arm is a candidate to replace the family default.

The verdict quotes ``validation_compare``'s pair verdict against the baseline arm (the family
default); the noise floor rule is that module's, never recomputed here. One rule order on every
path: an unaccepted run first, then no comparison, then the pair's own ``no verdict``, then
within the floor, then the direction of a gap that beats it.
"""
from __future__ import annotations

from collections.abc import Sequence

from app.engine.core import validation_compare as vc

CANDIDATE = "candidate"
NOT_CANDIDATE = "not a candidate"
NO_VERDICT = "no verdict"
DEFAULT_KEPT = "default kept"  # ``overall``: no arm is a candidate and every arm has its verdict
WORSE = "worse than the family default by more than the noise floor"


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
    if verdict.startswith(NO_VERDICT):
        return _verdict(NO_VERDICT, verdict[len(NO_VERDICT):].lstrip(": ") or verdict, gap)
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


def overall(found: dict | None) -> tuple[str, str, list[str]]:
    """(verdict, reason, candidate arms) of a whole ``promotion`` result: a candidate arm, else an
    arm without a verdict, else the default kept. No arm's verdict is never the default kept."""
    arms = (found or {}).get("arms") or {}
    if not arms:
        return NO_VERDICT, "the report holds no arm's promotion verdict", []
    candidates = [arm for arm, verdict in arms.items() if verdict["verdict"] == CANDIDATE]
    if candidates:
        return CANDIDATE, f"{', '.join(candidates)} beat the family default by more than the noise floor", candidates
    for arm, verdict in arms.items():
        if verdict["verdict"] != NOT_CANDIDATE:
            return NO_VERDICT, f"{arm}: {verdict['reason']}", []
    return DEFAULT_KEPT, "no arm beats the family default by more than the noise floor", []
