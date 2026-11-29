"""Whole 60-pass streams through the controller: a domain shift, missing bands, stale validation,
outliers and an oscillating trend; replay and restore give the same decisions."""
from __future__ import annotations

import json
import math

import pytest

from app.engine.components.radc_controller.constraints import Limits, total_variation
from app.engine.components.radc_controller.controller import RadcController
from app.engine.components.radc_controller.estimate import STALE
from app.engine.strategies.band_policy import BandPolicy
from tests.engine.radc_controller_support import flush_of, stream

K, EVERY, SEED = 8, 100, 11
BASE = tuple([1.0 / K] * K)
FLOOR = Limits().exploration_mass / K
EVIDENCE_KEYS = {"stages", "estimate", "flush", "candidate", "limits", "cap", "guard", "parent", "baseline_step", "change"}


def _improving(n, i, d, b):
    return math.exp(-0.002 * (b + 1) * n) * (1 + 0.01 * i) * (1 + 0.001 * d)


def _shifted(n, i, d, b):
    return _improving(n, i, d, b) * (3.0 if n >= 20 else 1.0)


def _missing(n, i, d, b):
    return None if b >= 6 else _improving(n, i, d, b)


def _missing_flush(n):
    return flush_of([1.0] * 6 + [0.0, 0.0], counts=[10] * 6 + [0, 0])


def _outliers(n, i, d, b):
    return 100.0 if (i == 0 and n % 5 == 0 and n) else 1.0


def _oscillating(n, i, d, b):
    """A triangle wave of period 4 (the three-pass trend changes sign every two passes)."""
    wave = (0.0, -1.0, -2.0, -1.0)[n % 4]
    return 1.0 + 0.02 * (b + 1) * wave


def _stale_keys(n):
    # The first pass measures other images, so the trials fall where the gap opens one.
    return [f"first{i}" for i in range(6)] if n == 0 else [f"img{i}" for i in range(6)]


STREAMS = {
    "improving": lambda: stream(_improving),
    "shift": lambda: stream(_shifted),
    "missing": lambda: stream(_missing, flush=_missing_flush),
    "stale": lambda: stream(_improving, skip={20, 21, 22}, keys=_stale_keys),
    "outliers": lambda: stream(_outliers),
    "oscillating": lambda: stream(_oscillating),
}


def _run(passes, controller=None):
    controller = controller or RadcController(BASE, EVERY, SEED)
    out = []
    for record, flush in passes:
        decision = controller.on_validation(record, flush, record["step"])
        out.append((decision, controller.policy))
    return controller, out


def test_a_domain_shift_reverts_or_holds_and_never_escalates():
    _, run = _run(STREAMS["shift"]())
    before = total_variation(run[19][1].probabilities, BASE)
    assert run[20][0].action in ("revert", "hold")
    # Passes 20 and 21 have the shift inside their three-pass window; pass 22's lies wholly after it.
    assert all(run[n][0].action != "apply" for n in (20, 21))
    assert total_variation(run[21][1].probabilities, BASE) <= before + 1e-12
    assert all(decision.advice is None for decision, _ in run)


def test_missing_bands_hold_those_bands():
    _, run = _run(STREAMS["missing"]())
    assert any(decision.action == "apply" for decision, _ in run), "nothing applied: the check would be vacuous"
    for decision, policy in run:
        assert all(math.isfinite(p) for p in policy.probabilities)
        assert min(policy.probabilities[6:]) >= FLOOR - 1e-12
        bands = decision.evidence["estimate"]["bands"]
        assert bands[6]["value"] is None and bands[7]["value"] is None


def test_stale_validation_holds():
    passes = STREAMS["stale"]()
    controller = RadcController(BASE, EVERY, SEED)
    _, head = _run(passes[:19], controller)  # passes 0 to 18
    assert head[-1][0].action == "apply", "no trial open before the gap: the check would be vacuous"
    _, tail = _run(passes[19:24], controller)  # passes 19, 23, 24, 25, 26
    steps = [d.step for d, _ in tail]
    assert steps == [1900, 2300, 2400, 2500, 2600]
    after_gap = tail[1][0]
    assert after_gap.action == "hold" and STALE in after_gap.reasons
    assert tail[2][0].action not in ("apply",)
    assert tail[2][0].evidence["estimate"]["hold"] == STALE
    assert tail[3][0].evidence["estimate"]["hold"] is None  # passes 23, 24, 25: no gap in the window


def test_outliers_move_nothing():
    _, run = _run(STREAMS["outliers"]())
    assert all(decision.action == "hold" for decision, _ in run)
    assert all(policy.version == 0 for _, policy in run)


def test_oscillation_is_bounded():
    _, run = _run(STREAMS["oscillating"]())
    applies = [n for n, (decision, _) in enumerate(run) if decision.action == "apply"]
    assert applies, "nothing applied: the check would be vacuous"
    for n in range(len(run) - 3):
        assert sum(1 for a in applies if n <= a < n + 4) <= 1
    moved = sum(total_variation(run[n][1].probabilities, run[n - 1][1].probabilities if n else BASE)
                for n in applies)
    assert moved <= len(applies) * 0.10 + 1e-9


@pytest.mark.parametrize("name", sorted(STREAMS))
def test_a_replay_gives_the_same_decisions(name):
    _, first = _run(STREAMS[name]())
    _, second = _run(STREAMS[name]())
    assert [d for d, _ in first] == [d for d, _ in second]
    assert [p for _, p in first] == [p for _, p in second]


TAIL = 6


@pytest.mark.parametrize("name", ["improving", "oscillating"])
def test_a_restore_at_every_pass_gives_the_same_tail(name):
    passes = STREAMS[name]()
    controller = RadcController(BASE, EVERY, SEED)
    reference = []
    states = []
    for record, flush in passes:
        states.append(json.loads(json.dumps(controller.get_state())))
        reference.append(controller.on_validation(record, flush, record["step"]).outcome())
    for index, state in enumerate(states):
        restored = RadcController.from_state(state)
        tail = [restored.on_validation(record, flush, record["step"]).outcome()
                for record, flush in passes[index:index + TAIL]]
        assert tail == reference[index:index + TAIL], f"restored before pass {index}"


@pytest.mark.parametrize("name", sorted(STREAMS))
def test_every_decision_carries_its_evidence(name):
    _, run = _run(STREAMS[name]())
    for decision, policy in run:
        assert set(decision.evidence) >= EVIDENCE_KEYS, decision.step
        assert decision.evidence["stages"][0] == "observe"
        assert decision.version == policy.version
        BandPolicy(policy.version, policy.probabilities).validate(K, FLOOR - 1e-12)
        json.dumps(decision.evidence, allow_nan=False)
