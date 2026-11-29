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
from tests.engine.radc_controller_support import flush_of, record_at

K, IMAGES, DRAWS, EVERY, SEED = 8, 6, 2, 100, 3
BASE = tuple([1.0 / K] * K)


def rec(step, loss):
    """A pass record; ``loss(image, draw, band)`` gives each loss."""
    return record_at(step, loss, IMAGES, DRAWS, K, seconds=1.5)


def bands(values, step):
    """A pass whose band ``b`` loss is ``values[b]`` for every image and draw."""
    return rec(step, lambda i, d, b: values[b])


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
    assert tail[-1].reasons == ("better than its baseline",)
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


def test_an_open_trial_beyond_the_guard_cap_is_never_accepted():
    """A noisy pass delays the acceptance; the pass that would accept turns the guard on with the
    accepted table at the base: the trial lies beyond the cap and goes back to the accepted table."""
    passes = [bands(_improving(n), 100 * n) for n in range(3)]
    passes += [bands([0.8] * K, 300), rec(400, lambda i, d, b: 0.6 if d == 0 else 1.05), bands([0.85] * K, 500)]
    flushes = [flush_of([2.0 - 0.05 * n] * K) for n in range(len(passes))]
    controller = _controller()
    decisions = []
    for record, flush in zip(passes, flushes):
        accepted = controller.get_state()["accepted"][-1]["probabilities"]
        decision = controller.on_validation(record, flush, record["step"])
        decisions.append(decision)
        if decision.evidence["guard"]:
            assert decision.evidence["cap"] == pytest.approx(total_variation(accepted, BASE), abs=1e-15)
            assert total_variation(controller.policy.probabilities, BASE) <= total_variation(accepted, BASE) + 1e-9
            assert total_variation(controller.get_state()["accepted"][-1]["probabilities"], BASE) \
                <= total_variation(accepted, BASE) + 1e-9
    assert [d.action for d in decisions[:3]] == ["hold", "hold", "apply"]
    assert decisions[-1].evidence["guard"] and decisions[-1].evidence["cap"] == 0.0, "no guarded pass: vacuous"
    assert decisions[-1].action == "revert" and decisions[-1].reasons == ("cap",)
    assert controller.policy.probabilities == feasible_base(BASE, Limits())
    assert controller.get_state()["trial"] is None


def test_an_open_trial_beyond_the_guard_cap_is_not_held():
    """The guard turns on at the trial's first pass, whose change from the baseline is unknown
    (draw spread): the trial does not stay open beyond the cap."""
    passes, _ = _guarded_stream(4)
    passes[3] = rec(300, lambda i, d, b: (1.0 - 0.03 * (b + 1) if b < 4 else 1.15) + (0.01 if d else -0.01))
    flushes = [FLAT_FLUSH, FLAT_FLUSH, FLAT_FLUSH, flush_of([0.9] * K)]
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    assert decisions[2].action == "apply"
    assert decisions[-1].evidence["change"]["value"] is None, "a known change: not the open-trial path"
    assert decisions[-1].evidence["guard"] and decisions[-1].evidence["cap"] == 0.0, "no guarded pass: vacuous"
    assert decisions[-1].action == "revert" and decisions[-1].reasons == ("cap",)
    assert total_variation(controller.policy.probabilities, BASE) <= 1e-12


def test_every_revert_restores_the_accepted_table_exactly():
    """After several accepted updates (so the cap is not zero), a revert goes back to the
    accepted table itself, not to a mixture the change bound clips on the way."""
    passes, flushes = _long_stream(12)
    controller = _controller()
    _feed(controller, passes, flushes)
    assert len(controller.get_state()["accepted"]) >= 2, "no accepted update: the cap would be zero"
    g_passes, g_flushes = _guarded_stream(12, start=12)
    reverts = 0
    for record, flush in zip(g_passes, g_flushes):
        accepted = controller.get_state()["accepted"][-1]["probabilities"]
        decision = controller.on_validation(record, flush, record["step"])
        if decision.action == "revert":
            reverts += 1
            assert list(controller.policy.probabilities) == accepted
    assert reverts >= 1, "no revert: the check would be vacuous"


def test_a_capped_revert_from_a_trial_far_from_base_lands_on_the_accepted_table():
    """Accepted table well away from the base, the trial a little further: the cap (the accepted
    table's distance) puts the trial out of bounds, and the revert must not first pull the trial
    toward the base and then clip the way back by the change bound."""
    accepted = [0.13656719728147967, 0.1963628893428531, 0.21643296896139888, 0.14217900070102382,
                0.07737631925712114, 0.10601405810302776, 0.060837101977936334, 0.06423046437515935]
    trial = [0.2188849535284762, 0.19911905850797065, 0.17417471746717517, 0.11425868996427296,
             0.07801280800011341, 0.07966828794592934, 0.06722745300688193, 0.06865403157918039]
    cap = total_variation(accepted, BASE)
    assert total_variation(trial, BASE) > cap, "the trial is within the cap: vacuous"
    assert total_variation(trial, accepted) <= Limits().max_change, "the trial broke the change bound"
    state = _controller().get_state()
    state.update(version=4, policy={"version": 4, "probabilities": trial},
                 accepted=[{"version": 3, "probabilities": accepted}],
                 trial={"version": 4, "parent": 3, "baseline": None, "passes": 1}, guard=True)
    controller = RadcController.from_state(state)
    action, reasons = controller._revert([], {}, "cap")
    assert (action, reasons) == ("revert", ("cap",))
    assert list(controller.policy.probabilities) == accepted
    assert controller.policy.version == 5


def test_the_one_emit_path_takes_the_guard_s_cap_itself():
    """No caller can install a table past the guard's cap by leaving the cap out: the emit step
    reads it from the controller's own guard state. Only a restore of a saved table is exempt."""
    accepted = [0.13656719728147967, 0.1963628893428531, 0.21643296896139888, 0.14217900070102382,
                0.07737631925712114, 0.10601405810302776, 0.060837101977936334, 0.06423046437515935]
    trial = [0.2188849535284762, 0.19911905850797065, 0.17417471746717517, 0.11425868996427296,
             0.07801280800011341, 0.07966828794592934, 0.06722745300688193, 0.06865403157918039]
    cap = total_variation(accepted, BASE)
    state = _controller().get_state()
    state.update(version=4, policy={"version": 4, "probabilities": trial},
                 accepted=[{"version": 3, "probabilities": accepted}],
                 trial={"version": 4, "parent": 3, "baseline": None, "passes": 1}, guard=True)
    controller = RadcController.from_state(state)
    assert list(controller.policy.probabilities) == trial, "a restore is not capped: the saved trial comes back"
    policy, limits_hit = controller._emit(trial, accepted)
    assert total_variation(policy.probabilities, BASE) <= cap + 1e-12
    assert "cap" in limits_hit


def test_a_proposal_the_guard_caps_to_the_current_table_holds():
    passes, flushes = _guarded_stream(3)
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    decision = decisions[2]
    assert decision.evidence["guard"] and decision.evidence["cap"] == 0.0
    assert decision.evidence["candidate"] is not None, "nothing proposed: vacuous"
    assert decision.action == "hold" and "cap" in decision.reasons
    assert decision.evidence["stages"] == ["observe", "propose", "constrain"]
    assert decision.version == 0 and controller.policy.version == 0
    assert controller.get_state()["trial"] is None


def test_a_lifted_base_is_a_new_version():
    limits = Limits(sampler_floor=0.01)
    base = (*([0.995 / 15] * 15), 0.005)
    lifted = RadcController(base, EVERY, SEED, limits)
    assert lifted.policy.probabilities != base
    assert lifted.policy.version == 1
    assert lifted.get_state()["accepted"] == [lifted.policy.to_dict()]
    assert _controller().policy.version == 0  # a base the bounds take as it is keeps version 0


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


def _alternating_stream(count, period=6):
    """Every band keeps falling; every ``period`` passes the fastest band swaps ends, so the
    proposed table keeps moving: applies and accepts, over and over."""
    def rate(n, b):
        return 0.002 * (b + 1) if (n // period) % 2 == 0 else 0.002 * (K - b)
    losses = [[math.exp(-sum(rate(j, b) for j in range(n))) for b in range(K)] for n in range(count)]
    passes = [rec(100 * n, lambda i, d, b, n=n: losses[n][b] * (1 + 0.01 * i) * (1 + 0.001 * d))
              for n in range(count)]
    flushes = [flush_of([2.0 - 0.001 * n] * K) for n in range(count)]
    return passes, flushes


def test_a_steady_target_once_reached_holds_without_new_versions():
    passes, flushes = _long_stream(30)
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    assert "accept" in [d.action for d in decisions], "nothing accepted: vacuous"
    last = max(n for n, d in enumerate(decisions) if d.action != "hold")
    assert last < 20
    assert all(d.reasons == ("no change",) and d.version == decisions[last].version for d in decisions[last + 1:])


def test_histories_are_bounded():
    passes, flushes = _alternating_stream(200)
    controller = _controller()
    decisions = _feed(controller, passes, flushes)
    assert sum(d.action == "accept" for d in decisions) > 32
    state = controller.get_state()
    assert len(state["accepted"]) == 32
    assert len(state["decisions"]) == 64
    assert state["decisions"][-1] == decisions[-1].summary()  # the evidence is in the decision log
    assert len(state["records"]) <= 4
