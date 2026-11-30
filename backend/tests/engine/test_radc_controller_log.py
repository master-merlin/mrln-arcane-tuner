"""The decision log: one JSON line per decision, read back by schema, and never a reason to stop."""
from __future__ import annotations

import builtins
import json
import math

from app.engine.components.radc_controller.controller import ACCEPT, APPLY, HOLD, REVERT, Decision, RadcController
from app.engine.components.radc_controller.log import (
    ACTIONS,
    ADVICE_LINE,
    LOG_NAME,
    LOG_SCHEMA,
    append_decision,
    append_event,
    line_for_job_log,
    ordered_actions,
    read_decisions,
    summarise_decisions,
)
from app.engine.strategies.band_policy import BandPolicy
from tests.engine.radc_controller_support import stream

K = 8
POLICY = BandPolicy(3, tuple([1.0 / K] * K))


def _real_decision() -> tuple[Decision, BandPolicy]:
    controller = RadcController(tuple([1.0 / K] * K), 100, 0)
    decision = None
    for record, flush in stream(lambda n, i, d, b: 1.0 - 0.01 * (b + 1) * n, count=3):
        decision = controller.on_validation(record, flush, record["step"])
    assert decision.action == "apply"
    return decision, controller.policy


def test_a_decision_line_reloads_to_the_same_decision(tmp_path):
    decision, policy = _real_decision()
    assert append_decision(str(tmp_path), decision, policy) is None
    lines, skipped = read_decisions(str(tmp_path))
    assert skipped == 0 and len(lines) == 1
    line = lines[0]
    assert line["schema"] == LOG_SCHEMA
    assert line["probabilities"] == list(policy.probabilities)
    assert Decision.from_dict(line) == decision


def test_a_non_finite_evidence_value_is_written_as_null(tmp_path):
    decision = Decision(100, "hold", 3, ("stale validation",),
                        {"estimate": {"value": math.nan, "interval": [-math.inf, math.inf]}}, None)
    assert append_decision(str(tmp_path), decision, POLICY) is None
    text = (tmp_path / LOG_NAME).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    line = json.loads(text)
    assert line["evidence"]["estimate"] == {"value": None, "interval": [None, None]}


def test_each_action_has_its_job_log_line():
    def decision(action, reasons=(), advice=None, version=3, evidence=None):
        return Decision(100, action, version, tuple(reasons), evidence or {}, advice)
    assert line_for_job_log(decision("hold", ["stale validation"])) == "RADC controller: hold (stale validation)"
    assert line_for_job_log(decision("apply")) == "RADC controller: applied table v3"
    assert line_for_job_log(decision("accept")) == "RADC controller: accepted table v3"
    assert line_for_job_log(decision("revert", ["unproven"], version=5)) == \
        "RADC controller: reverted to table v5 (unproven)"
    # A revert names the accepted table it returns to, and the version that table now runs as.
    assert line_for_job_log(decision("revert", ["worse than its baseline"], version=5, evidence={"parent": 1})) == \
        "RADC controller: reverted to table v1 (as v5) (worse than its baseline)"
    assert ADVICE_LINE == \
        "RADC controller: advice: validation is getting worse while training improves; consider stopping"
    assert line_for_job_log(decision("hold", ["cooldown"], advice="stop")) == "RADC controller: hold (cooldown)"


def test_a_failed_write_returns_its_reason_and_raises_nothing(tmp_path, monkeypatch):
    def refused(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(builtins, "open", refused)
    reason = append_decision(str(tmp_path), Decision(100, "hold", 3, ("cooldown",), {}, None), POLICY)
    monkeypatch.undo()
    assert reason is not None
    assert str(tmp_path / LOG_NAME) in reason and "PermissionError" in reason


def test_a_value_json_cannot_hold_returns_its_reason(tmp_path):
    reason = append_decision(str(tmp_path), Decision(100, "hold", 3, (), {"x": object()}, None), POLICY)
    assert reason is not None and LOG_NAME in reason
    assert not (tmp_path / LOG_NAME).exists() or (tmp_path / LOG_NAME).read_text(encoding="utf-8") == ""


def test_a_truncated_or_newer_line_is_skipped_and_counted(tmp_path):
    for step in (100, 200, 300):
        assert append_decision(str(tmp_path), Decision(step, "hold", 3, ("cooldown",), {}, None), POLICY) is None
    path = tmp_path / LOG_NAME
    good = path.read_text(encoding="utf-8")
    newer = json.dumps({"schema": 2, "step": 400})
    cut = good.splitlines()[0][: len(good.splitlines()[0]) // 2]
    path.write_text(good + newer + "\n" + cut, encoding="utf-8")
    lines, skipped = read_decisions(str(tmp_path))
    assert [line["step"] for line in lines] == [100, 200, 300]
    assert skipped == 2


def test_an_event_line_is_stored_beside_the_decisions(tmp_path):
    assert append_decision(str(tmp_path), Decision(100, "hold", 3, ("cooldown",), {}, None), POLICY) is None
    assert append_event(str(tmp_path), {"event": "resume", "step": 100}) is None
    lines, skipped = read_decisions(str(tmp_path))
    assert skipped == 0
    assert lines[1] == {"schema": LOG_SCHEMA, "event": "resume", "step": 100}


def test_a_line_names_the_start_that_wrote_it_when_given(tmp_path):
    decision = Decision(100, "hold", 3, ("cooldown",), {}, None)
    assert append_decision(str(tmp_path), decision, POLICY, segment="abc") is None
    assert append_event(str(tmp_path), {"event": "resume", "step": 100}, segment="abc") is None
    assert append_decision(str(tmp_path), decision, POLICY) is None
    lines, _ = read_decisions(str(tmp_path))
    assert [line.get("segment") for line in lines] == ["abc", "abc", None]
    assert "segment" not in lines[2]
    assert Decision.from_dict(lines[0]) == decision


def test_a_trainer_that_never_named_its_start_stores_its_decision_without_a_segment(tmp_path):
    from tests.engine.radc_controller_support import record_at
    from tests.engine.test_radc_controller_lifecycle import ON, _RadcLoop, improving

    trainer = _RadcLoop(tmp_path, ON)
    assert not hasattr(trainer, "_lineage") and trainer._segment is None
    trainer._radc_after_validation(record_at(0, lambda image, draw, band: improving(0, image, draw, band)))
    lines, skipped = read_decisions(str(tmp_path))
    assert skipped == 0 and len(lines) == 1
    assert lines[0]["step"] == 0 and "segment" not in lines[0]


def test_a_missing_log_reads_as_empty(tmp_path):
    assert read_decisions(str(tmp_path / "nowhere")) == ([], 0)


def test_the_decision_summary_reads_either_log_shape(tmp_path):
    empty = summarise_decisions(str(tmp_path))
    assert empty.empty and not empty.decided
    lines = [
        {"schema": LOG_SCHEMA, "step": 500, "action": "apply", "version": 1, "reasons": []},
        {"schema": LOG_SCHEMA, "step": 1000, "action": "accept", "version": 1, "reasons": [], "segment": 0,
         "lineage": ["a"]},
        {"schema": LOG_SCHEMA, "event": "resume", "step": 1000},
        {"schema": LOG_SCHEMA, "step": 1500, "action": "hold", "version": 1},
        {"schema": LOG_SCHEMA, "step": 2000, "action": "revert", "version": 3, "segment": 1, "lineage": ["a", "b"]},
        {"schema": LOG_SCHEMA, "step": 2500, "action": "hold", "version": 4},
    ]
    text = "\n".join(json.dumps(line) for line in lines) + '\n{"schema": 1, "step": 30'
    (tmp_path / LOG_NAME).write_text(text, encoding="utf-8")
    summary = summarise_decisions(str(tmp_path))
    assert summary.counts() == {"actions": {"apply": 1, "accept": 1, "revert": 1, "hold": 2},
                                "events": 1, "skipped": 1, "last_version": 4}
    assert summary.decided and not summary.empty


def test_an_event_alone_is_no_decision(tmp_path):
    assert append_event(str(tmp_path), {"event": "resume", "step": 100}) is None
    summary = summarise_decisions(str(tmp_path))
    assert not summary.decided and not summary.empty and summary.events == 1


def test_a_line_with_a_null_action_is_no_decision(tmp_path):
    (tmp_path / LOG_NAME).write_text(json.dumps({"schema": 1, "step": 500, "action": None}) + "\n", encoding="utf-8")
    summary = summarise_decisions(str(tmp_path))
    assert not summary.decided and summary.actions == {}


def test_the_summary_lists_the_controllers_actions_in_order_then_any_other_by_name():
    counts = {"zeta": 1, HOLD: 2, "beta": 3, REVERT: 1, APPLY: 4}
    assert ordered_actions(counts) == [(APPLY, 4), (REVERT, 1), (HOLD, 2), ("beta", 3), ("zeta", 1)]
    assert ACTIONS == (APPLY, ACCEPT, REVERT, HOLD)
