"""The promotion verdict against the family default, quoted from the pair verdict."""
import pytest

from app.core.sampler_compare import promotion
from app.engine.core import validation_compare as vc

FLOOR = 0.005


def _result(a="family", b="ctrl", gap=0.02, interval=(0.01, 0.03), verdict=vc.BEATS, floor=FLOOR):
    return {"floor": {"overall": floor},
            "pairs": [{"a": a, "b": b, "overall": {"gap": gap, "interval": list(interval) if interval else None,
                                                   "verdict": verdict}}]}


def _rows(arms=("family", "ctrl"), seeds=(42, 43), refused=()):
    return [{"label": f"{arm}_s{seed}", "arm": arm, "seed": seed, "accepted": f"{arm}_s{seed}" not in refused}
            for seed in seeds for arm in arms]


NO_FLOOR = "no verdict: no noise floor: every arm needs two seeds"


def _candidate(out, verdict):
    return verdict["gap"] == pytest.approx(-0.02) and out["floor"] == FLOOR


# Each case: the inputs, the ctrl arm's expected verdict, and a check on (the promotion, its verdict).
CASES = {
    "beats": (dict(rows=_rows(), result=_result()), promotion.CANDIDATE, _candidate),
    "beats, reversed order": (dict(rows=_rows(), result=_result(a="ctrl", b="family", gap=-0.02,
                                                                interval=(-0.03, -0.01))),
                              promotion.CANDIDATE, _candidate),
    "worse": (dict(rows=_rows(), result=_result(gap=-0.02, interval=(-0.03, -0.01))), promotion.NOT_CANDIDATE,
              lambda out, v: v["reason"] == "worse than the family default by more than the noise floor"),
    "within": (dict(rows=_rows(), result=_result(gap=0.001, interval=(-0.001, 0.003), verdict=vc.WITHIN)),
               promotion.NOT_CANDIDATE, lambda out, v: v["reason"] == vc.WITHIN),
    "three seeds": (dict(rows=_rows(seeds=(42, 43, 44)), result=_result()), promotion.CANDIDATE, _candidate),
    "a refused run": (dict(rows=_rows(refused=("ctrl_s43",)), result=_result()), promotion.NO_VERDICT,
                      lambda out, v: "ctrl_s43" in v["reason"] and v["reason"].startswith("not every run was accepted")),
    "another arm unfinished": (dict(rows=_rows(arms=("family", "ctrl", "other"), refused=("other_s42",)),
                                    result=_result()), promotion.NO_VERDICT,
                               lambda out, v: "other_s42" in v["reason"]
                               and out["arms"]["other"]["verdict"] == promotion.NO_VERDICT),
    "no result": (dict(rows=_rows(), result=None, compare_error="not compared: 1 arm(s) finished"),
                  promotion.NO_VERDICT, lambda out, v: v["reason"] == "not compared: 1 arm(s) finished"),
    "no floor": (dict(rows=_rows(), result=_result(interval=None, verdict=NO_FLOOR, floor=None)),
                 promotion.NO_VERDICT,
                 lambda out, v: v["reason"] == NO_FLOOR[len("no verdict: "):] and out["floor"] is None),
}


@pytest.mark.parametrize("case", list(CASES))
def test_fallback_path_skips_a_guard_every_path_to_a_verdict(case):
    given, expected, check = CASES[case]
    arms = sorted({row["arm"] for row in given["rows"]}, key=["family", "ctrl", "other"].index)
    out = promotion.promotion("family", arms, given["rows"], given["result"], given.get("compare_error"))
    assert out["baseline"] == "family"
    assert set(out["arms"]) == set(arms) - {"family"}
    verdict = out["arms"]["ctrl"]
    assert verdict["verdict"] == expected, verdict
    assert check(out, verdict), (out, verdict)


def test_a_report_without_a_baseline_has_no_promotion():
    assert promotion.promotion(None, ["family", "ctrl"], _rows(), _result(), None) is None
