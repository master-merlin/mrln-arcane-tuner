"""The promotion verdict against the family default, quoted from the pair verdict, and the
controller's decisions summed from its log."""
import json

import pytest

from app.core.sampler_compare import promotion
from app.engine.components.radc_controller import log as decision_log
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
CASES = {
    "beats": (dict(rows=_rows(), result=_result()), promotion.CANDIDATE),
    "beats, reversed order": (dict(rows=_rows(), result=_result(a="ctrl", b="family", gap=-0.02,
                                                                interval=(-0.03, -0.01))), promotion.CANDIDATE),
    "worse": (dict(rows=_rows(), result=_result(gap=-0.02, interval=(-0.03, -0.01))), promotion.NOT_CANDIDATE),
    "within": (dict(rows=_rows(), result=_result(gap=0.001, interval=(-0.001, 0.003), verdict=vc.WITHIN)),
               promotion.NOT_CANDIDATE),
    "three seeds": (dict(rows=_rows(seeds=(42, 43, 44)), result=_result()), promotion.CANDIDATE),
    "a refused run": (dict(rows=_rows(refused=("ctrl_s43",)), result=_result()), promotion.NO_VERDICT),
    "another arm unfinished": (dict(rows=_rows(arms=("family", "ctrl", "other"), refused=("other_s42",)),
                                    result=_result()), promotion.NO_VERDICT),
    "no result": (dict(rows=_rows(), result=None, compare_error="not compared: 1 arm(s) finished"),
                  promotion.NO_VERDICT),
    "no floor": (dict(rows=_rows(), result=_result(interval=None, verdict=NO_FLOOR, floor=None)),
                 promotion.NO_VERDICT),
}


@pytest.mark.parametrize("case", list(CASES))
def test_fallback_path_skips_a_guard_every_path_to_a_verdict(case):
    given, expected = CASES[case]
    arms = sorted({row["arm"] for row in given["rows"]}, key=["family", "ctrl", "other"].index)
    out = promotion.promotion("family", arms, given["rows"], given["result"], given.get("compare_error"))
    assert out["baseline"] == "family"
    assert set(out["arms"]) == set(arms) - {"family"}
    verdict = out["arms"]["ctrl"]
    assert verdict["verdict"] == expected, verdict
    if case == "a refused run":
        assert "ctrl_s43" in verdict["reason"] and verdict["reason"].startswith("not every run was accepted")
    if case == "another arm unfinished":
        assert "other_s42" in verdict["reason"]
        assert out["arms"]["other"]["verdict"] == promotion.NO_VERDICT
    if case == "no result":
        assert verdict["reason"] == "not compared: 1 arm(s) finished"
    if case == "no floor":
        assert verdict["reason"] == NO_FLOOR[len("no verdict: "):]
        assert out["floor"] is None
    if case == "within":
        assert verdict["reason"] == vc.WITHIN
    if case == "worse":
        assert verdict["reason"] == "worse than the family default by more than the noise floor"
    if expected == promotion.CANDIDATE:
        assert verdict["gap"] == pytest.approx(-0.02) and out["floor"] == FLOOR


def test_a_report_without_a_baseline_has_no_promotion():
    assert promotion.promotion(None, ["family", "ctrl"], _rows(), _result(), None) is None


def test_the_decision_summary_reads_either_log_shape(tmp_path):
    assert promotion.decisions(tmp_path) is None
    schema = decision_log.LOG_SCHEMA
    lines = [
        {"schema": schema, "step": 500, "action": "apply", "version": 1, "reasons": []},
        {"schema": schema, "step": 1000, "action": "accept", "version": 1, "reasons": [], "segment": 0,
         "lineage": ["a"]},
        {"schema": schema, "event": "resume", "step": 1000},
        {"schema": schema, "step": 1500, "action": "hold", "version": 1},
        {"schema": schema, "step": 2000, "action": "revert", "version": 3, "segment": 1, "lineage": ["a", "b"]},
        {"schema": schema, "step": 2500, "action": "hold", "version": 4},
    ]
    text = "\n".join(json.dumps(line) for line in lines) + '\n{"schema": 1, "step": 30'
    (tmp_path / decision_log.LOG_NAME).write_text(text, encoding="utf-8")
    assert promotion.decisions(tmp_path) == {"actions": {"apply": 1, "accept": 1, "revert": 1, "hold": 2},
                                             "events": 1, "skipped": 1, "last_version": 4}
