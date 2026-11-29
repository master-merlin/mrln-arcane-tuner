"""The controller's state machine: observe, propose, constrain, apply, validate, accept or revert,
and the generalization guard that caps the distance from the base and only advises a stop."""
from __future__ import annotations

import json
import math

import pytest

from app.engine.components.radc_controller import constraints
from app.engine.components.radc_controller.constraints import Limits, feasible_base, total_variation
from app.engine.components.radc_controller.controller import RadcController
from app.engine.components.radc_controller.estimate import FEW_PASSES, STALE
from app.engine.strategies.band_policy import BandPolicy

K, IMAGES, DRAWS, EVERY, SEED = 8, 6, 2, 100, 3
BASE = tuple([1.0 / K] * K)
CENTRES = [(b + 0.5) / K for b in range(K)]


def rec(step, loss, images=IMAGES, draws=DRAWS):
    """A pass record; ``loss(image, draw, band)`` gives each loss."""
    keys = [f"img{i}" for i in range(images)]
    return {
        "step": step, "band_centres": list(CENTRES), "image_keys": keys, "noise_draws": draws, "seconds": 1.5,
        "image_band_loss": [[[loss(i, d, b) for b in range(K)] for d in range(draws)] for i in range(images)],
    }


def bands(values, step):
    """A pass whose band ``b`` loss is ``values[b]`` for every image and draw."""
    return rec(step, lambda i, d, b: values[b])


def flush_of(means, counts=None, kind="mse", seconds=0.25):
    counts = counts or [10] * K
    return {"bands": K, "outside": 0, "loss_kind": kind,
            "buckets": {"512x512x1": {"count": list(counts), "loss_sum": [m * c for m, c in zip(means, counts)],
                                      "seconds": [seconds] * K}}}


FLAT_FLUSH = flush_of([1.0] * K)


def _improving(n):
    """Before the trial: band b falls by 0.02 * (b + 1) per pass and every band is 1.0 at pass 2."""
    return [1.0 + (2 - n) * 0.02 * (b + 1) for b in range(K)]


def _controller():
    return RadcController(BASE, EVERY, SEED)


def _feed(controller, passes, flushes=None):
    decisions = []
    for n, record in enumerate(passes):
        flush = FLAT_FLUSH if flushes is None else flushes[n]
        decisions.append(controller.on_validation(record, flush, record["step"]))
    return decisions


def _applied():
    controller = _controller()
    decisions = _feed(controller, [bands(_improving(n), 100 * n) for n in range(3)])
    assert decisions[-1].action == "apply", decisions[-1]
    return controller, decisions


def test_a_first_pass_only_holds():
    controller = _controller()
    decision = controller.on_validation(bands([1.0] * K, 0), FLAT_FLUSH, 0)
    assert decision.action == "hold" and decision.reasons == (FEW_PASSES,)
    assert decision.version == 0 and controller.policy == BandPolicy(0, feasible_base(BASE, Limits()))


def test_a_known_trend_applies_one_bounded_update():
    controller, decisions = _applied()
    decision = decisions[-1]
    assert [d.action for d in decisions] == ["hold", "hold", "apply"]
    assert decision.evidence["stages"] == ["observe", "propose", "constrain", "apply"]
    assert decision.version == 1 and controller.policy.version == 1
    moved = total_variation(controller.policy.probabilities, BASE)
    assert 0 < moved <= 0.10 + 1e-9
    assert controller.policy.probabilities[-1] > controller.policy.probabilities[0]
    assert decision.evidence["parent"] == 0


def test_a_worsened_trial_reverts_to_the_accepted_table_exactly():
    controller, _ = _applied()
    accepted = controller.get_state()["accepted"][-1]["probabilities"]
    tail = _feed(controller, [bands([level] * K, 300 + 100 * n) for n, level in enumerate((1.4, 1.3, 1.2))])
    assert tail[0].action == "revert" and tail[0].evidence["stages"] == ["observe", "validate", "revert"]
    assert tail[0].evidence["baseline_step"] == 200
    assert tail[0].evidence["change"]["value"] == pytest.approx(-0.4, abs=1e-12)
    assert list(controller.policy.probabilities) == accepted
    assert tail[0].version == 2
    assert [d.action for d in tail[1:]] == ["hold", "hold"]
    assert all(d.reasons == ("cooldown",) for d in tail[1:])
    assert "accept" not in [d.action for d in tail]


def test_a_trial_keeps_its_baseline_through_a_state_round_trip():
    controller, _ = _applied()
    restored = RadcController.from_state(json.loads(json.dumps(controller.get_state())))
    worse = bands([1.4] * K, 300)
    a = controller.on_validation(worse, FLAT_FLUSH, 300)
    b = restored.on_validation(worse, FLAT_FLUSH, 300)
    assert a.action == "revert" and a.evidence["baseline_step"] == 200
    assert a.outcome() == b.outcome()


def test_a_gap_of_three_intervals_holds_through_on_validation():
    controller = _controller()
    decisions = _feed(controller, [bands(_improving(n), step) for n, step in enumerate((0, 100, 400))])
    assert decisions[-1].action == "hold" and decisions[-1].reasons == (STALE,)


def _long_stream(count):
    """Every band keeps falling, band b at its own rate: applies, then accepts, over and over."""
    def loss(n):
        return [math.exp(-0.002 * (b + 1) * n) for b in range(K)]
    passes = [rec(100 * n, lambda i, d, b, n=n: loss(n)[b] * (1 + 0.01 * i) * (1 + 0.001 * d)) for n in range(count)]
    flushes = [flush_of([2.0 - 0.001 * n] * K) for n in range(count)]
    return passes, flushes


def test_seconds_change_no_decision():
    passes, flushes = _long_stream(20)
    other = [{**f, "buckets": {k: {**row, "seconds": [9.0] * K} for k, row in f["buckets"].items()}} for f in flushes]
    first = [d.outcome() for d in _feed(_controller(), passes, flushes)]
    second = [d.outcome() for d in _feed(_controller(), passes, other)]
    assert first == second
    assert "seconds" not in json.dumps(first)


def test_an_unproven_trial_reverts_after_4_passes():
    controller, _ = _applied()

    def unclear(n):
        return rec(300 + 100 * n, lambda i, d, b: 0.9 if d == 0 else 1.1)
    tail = _feed(controller, [unclear(n) for n in range(4)])
    assert [d.action for d in tail] == ["hold", "hold", "hold", "revert"]
    assert tail[-1].reasons == ("unproven",)


def test_a_steady_trial_is_accepted_after_2_passes():
    controller, _ = _applied()
    trial = controller.policy
    tail = _feed(controller, [bands([level] * K, 300 + 100 * n) for n, level in enumerate((0.99, 0.98))])
    assert [d.action for d in tail] == ["hold", "accept"]
    assert tail[-1].evidence["stages"] == ["observe", "validate", "accept"]
    assert controller.policy == trial
    assert controller.get_state()["accepted"][-1] == {"version": 1, "probabilities": list(trial.probabilities)}


def _guarded_stream(count, start=0):
    """Held-out loss worsens overall (bands 4-7 strongly) while bands 0-3 still improve and the
    training loss falls."""
    def loss(n, b):
        return 1.0 - 0.01 * (b + 1) * n if b < 4 else 1.0 + 0.05 * n
    passes = [rec(100 * (start + n), lambda i, d, b, n=n: loss(n, b)) for n in range(count)]
    flushes = [flush_of([2.0 - 0.05 * n] * K) for n in range(count)]
    return passes, flushes


def test_training_better_and_held_out_worse_cannot_move_further_from_base():
    passes, flushes = _long_stream(12)
    controller = _controller()
    _feed(controller, passes, flushes)
    assert total_variation(controller.policy.probabilities, BASE) > 0, "nothing moved: the check would be vacuous"
    g_passes, g_flushes = _guarded_stream(12, start=12)
    guarded = 0
    for record, flush in zip(g_passes, g_flushes):
        accepted = controller.get_state()["accepted"][-1]["probabilities"]
        decision = controller.on_validation(record, flush, record["step"])
        if decision.evidence["guard"]:
            guarded += 1
            assert decision.evidence["cap"] == pytest.approx(total_variation(accepted, BASE), abs=1e-15)
            assert total_variation(controller.policy.probabilities, BASE) <= total_variation(accepted, BASE) + 1e-9
    assert guarded >= 2


def test_one_noisy_pass_gives_no_stop_advice():
    passes, flushes = _guarded_stream(3)
    calm = rec(300, lambda i, d, b: 0.9 if d == 0 else 1.1)  # overall unknown: no guarded pass
    decisions = _feed(_controller(), [*passes, calm], [*flushes, flush_of([1.8] * K)])
    assert decisions[2].evidence["guard"] and decisions[2].advice is None
    assert decisions[3].advice is None


def test_two_guarded_passes_advise_a_stop():
    passes, flushes = _guarded_stream(4)
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    assert [d.advice for d in decisions] == [None, None, None, "stop"]
    for name in ("stop", "request_stop", "on_stop", "stop_callback", "should_stop"):
        assert not hasattr(controller, name)


def test_a_changed_band_mix_alone_is_no_training_improvement():
    passes, _ = _guarded_stream(4)
    flushes = [flush_of([1.0] * K, counts=[10 + 5 * n * (b % 2) for b in range(K)]) for n in range(4)]
    decisions = _feed(_controller(), passes, flushes)
    assert not any(d.evidence["guard"] for d in decisions)
    assert decisions[2].evidence["estimate"]["overall"]["value"] < 0


def test_every_path_that_sets_a_policy_goes_through_the_constraints(monkeypatch):
    calls = []
    real = constraints.constrain

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(constraints, "constrain", counting)
    controller = _controller()
    assert len(calls) == 1
    _feed(controller, [bands(_improving(n), 100 * n) for n in range(3)])
    assert len(calls) == 2 and controller.policy.version == 1
    controller.on_validation(bands([1.4] * K, 300), FLAT_FLUSH, 300)
    assert len(calls) == 3 and controller.policy.version == 2
    state = controller.get_state()
    RadcController.from_state(state)
    assert len(calls) == 4

    state["policy"] = {"version": state["policy"]["version"], "probabilities": [0.3, 0.0, *([0.7 / 6] * 6)]}
    restored = RadcController.from_state(state)
    assert len(calls) == 5
    floor = Limits().exploration_mass / K
    assert min(restored.policy.probabilities) >= floor - 1e-12
    assert isinstance(restored.policy, BandPolicy)
    restored.policy.validate(K, floor - 1e-12)


def test_the_sampler_floor_holds_on_every_emit_path():
    limits = Limits(sampler_floor=0.01)
    base = (*([0.995 / 15] * 15), 0.005)
    controller = RadcController(base, EVERY, SEED, limits)
    controller.policy.validate(16, 0.01)
    state = controller.get_state()
    state["policy"] = {"version": 0, "probabilities": [0.3, 0.001, *([0.699 / 14] * 14)]}
    RadcController.from_state(state).policy.validate(16, 0.01)


def test_the_state_round_trips_through_json():
    passes, flushes = _long_stream(10)
    controller = _controller()
    _feed(controller, passes, flushes)
    state = controller.get_state()
    assert state["schema"] == 1
    text = json.dumps(state, allow_nan=False)
    restored = RadcController.from_state(json.loads(text))
    assert restored.get_state() == json.loads(text)
    with pytest.raises(ValueError, match="schema"):
        RadcController.from_state({**state, "schema": 2})


def test_histories_are_bounded():
    passes, flushes = _long_stream(200)
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    assert sum(d.action == "accept" for d in decisions) > 32
    state = controller.get_state()
    assert len(state["accepted"]) == 32
    assert len(state["decisions"]) == 64
    assert len(state["records"]) <= 4
