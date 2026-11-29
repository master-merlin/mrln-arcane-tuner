"""A band-table update meets every bound at once: the exploration floor, the change per update,
the smoothness against the base and, when set, the cap on the distance from the base."""
from __future__ import annotations

import math
import random

import pytest

from app.engine.components.radc_controller.constraints import (
    Limits,
    broken_bounds,
    constrain,
    feasible_base,
    propose,
    roughness,
    total_variation,
)
from app.engine.components.radc_controller.estimate import BandEstimate, Estimate
from app.engine.strategies.band_policy import BandPolicy

LIMITS = Limits()


def _uniform(k):
    return tuple([1.0 / k] * k)


def _one_sided(k):
    return tuple([1.0] + [0.0] * (k - 1))


def _estimate(values):
    bands = tuple(BandEstimate(v, None if v is not None else "unknown", None, None) for v in values)
    return Estimate(200, bands, BandEstimate(None, "unknown", None, None), None)


def test_a_one_sided_candidate_meets_every_bound_at_once():
    base = _uniform(8)
    table, limits = constrain(_one_sided(8), base, base, LIMITS)
    assert table[0] == pytest.approx(2 / 9, abs=1e-9)
    assert all(p == pytest.approx(1 / 9, abs=1e-9) for p in table[1:])
    assert limits == ("floor", "change", "smoothness")
    assert broken_bounds(table, base, base, LIMITS, None) == ()


def test_no_band_is_starved_after_100_one_sided_intervals():
    base = previous = _uniform(8)
    for _ in range(100):
        previous, _ = constrain(_one_sided(8), previous, base, LIMITS)
        assert min(previous) >= 0.01
    assert previous[0] == pytest.approx(2 / 9, abs=1e-9)
    assert all(p == pytest.approx(1 / 9, abs=1e-9) for p in previous[1:])


def test_a_feasible_table_passes_unchanged():
    base = _uniform(4)
    candidate = (0.27, 0.25, 0.25, 0.23)
    assert constrain(candidate, base, base, LIMITS) == (candidate, ())


@pytest.mark.parametrize("candidate", [
    (float("nan"), 0.25, 0.25, 0.5), (float("inf"), 0.0, 0.0, 0.0), (-0.1, 0.4, 0.4, 0.3),
    (0.5, 0.5), (0.0, 0.0, 0.0, 0.0),
], ids=["nan", "inf", "negative", "wrong-length", "all-zero"])
def test_a_broken_candidate_gives_the_anchor(candidate):
    base = _uniform(4)
    previous = (0.28, 0.25, 0.24, 0.23)
    assert constrain(candidate, previous, base, LIMITS) == (previous, ("refused",))


def test_the_floor_cannot_undo_the_cap():
    base = (0.8, 13 / 75, 2 / 75)
    previous = (58 / 75, 0.2, 2 / 75)
    cap = 2 / 75
    table, _ = constrain((0.8, 0.2, 0.0), previous, base, LIMITS, cap)
    assert total_variation(table, base) <= cap + 1e-9
    assert min(table) >= 2 / 75 - 1e-12
    assert total_variation(table, previous) <= 0.10 + 1e-9


def test_a_candidate_is_normalised_before_its_distance_is_taken():
    base = _uniform(8)
    third = (0.5, *([0.5 / 7] * 7))
    tripled = tuple(3 * p for p in third)
    got, want = constrain(tripled, base, base, LIMITS), constrain(third, base, base, LIMITS)
    assert got[0] == pytest.approx(want[0], abs=1e-15)
    assert got[1] == want[1] and got[1]


def test_a_rough_table_is_smoothed_against_a_nonuniform_base():
    base = (0.4, 0.3, 0.2, 0.1)
    table, limits = constrain((0.7, 0.1, 0.1, 0.1), base, base, LIMITS)
    assert roughness(table, base) <= 2.0 + 1e-9
    assert roughness(base, base) == 1.0
    assert "smoothness" in limits


def test_a_saved_table_that_breaks_a_bound_is_repaired_toward_base():
    base = _uniform(4)
    previous = (0.5, 0.25, 0.25, 0.0)
    table, limits = constrain(previous, previous, base, LIMITS)
    assert "repaired" in limits
    assert min(table) >= LIMITS.exploration_mass / 4 - 1e-12
    assert broken_bounds(table, table, base, LIMITS, None) == ()


def _random_table(rng, k):
    values = [rng.random() ** 3 for _ in range(k)]
    total = sum(values) or 1.0
    return [v / total for v in values]


def test_random_candidates_always_give_a_table_that_meets_every_bound():
    rng = random.Random(0)
    cases = 0
    while cases < 2000:
        k = rng.randint(2, 32)
        limits = Limits(sampler_floor=rng.uniform(0.0, 1.0 / k)) if rng.random() < 0.5 else LIMITS
        floor = limits.floor(k)
        base = feasible_base(_random_table(rng, k), limits)
        mix = rng.random() * 0.2
        previous = tuple((1 - mix) * b + mix * r for b, r in zip(base, _random_table(rng, k)))
        if broken_bounds(previous, previous, base, limits, None):
            continue
        cap = total_variation(previous, base) * (1 + rng.random()) if rng.random() < 0.5 else None
        candidate = [rng.random() ** 4 * (0 if rng.random() < 0.2 else 1) for _ in range(k)]
        table, _ = constrain(candidate, previous, base, limits, cap)
        assert broken_bounds(table, previous, base, limits, cap) == (), (k, candidate)
        assert sum(table) == pytest.approx(1.0, abs=1e-9)
        BandPolicy(1, table).validate(k, floor)
        cases += 1


def test_an_unknown_band_is_neither_promoted_nor_dropped():
    base = _uniform(4)
    with_unknown = propose(base, _estimate([0.1, None, 0.3, 0.2]), LIMITS)
    filled = propose(base, _estimate([0.1, 0.2, 0.3, 0.2]), LIMITS)
    assert with_unknown == pytest.approx(filled, abs=1e-15)
    assert all(p > 0 for p in with_unknown)
    assert sum(with_unknown) == pytest.approx(1.0, abs=1e-12)


def test_a_proposal_leans_toward_the_bands_still_learning():
    base = _uniform(4)
    proposal = propose(base, _estimate([0.4, 0.1, 0.0, 0.0]), LIMITS)
    assert proposal[0] > proposal[1] > proposal[2] >= proposal[3]
    assert all(math.isfinite(p) and p > 0 for p in proposal)


def test_fewer_than_two_known_bands_propose_nothing():
    base = _uniform(4)
    assert propose(base, _estimate([0.3, None, None, None]), LIMITS) is None
    assert propose(base, _estimate([None] * 4), LIMITS) is None
    assert propose(base, _estimate([0.0, -0.1, None, None]), LIMITS) is None


def _with_a_low_last_band(k, last):
    """A base whose last band is ``last``, the one before it twice that, the rest even."""
    rest = (1.0 - 3 * last) / (k - 2)
    return (*([rest] * (k - 2)), 2 * last, last)


def test_a_floor_bound_table_never_lands_under_the_sampler_floor():
    base = _with_a_low_last_band(8, 0.0105)
    table, limits = constrain((*base[:-1], 0.0), base, base, LIMITS)
    assert "floor" in limits
    assert min(table) == pytest.approx(0.01, abs=1e-9)
    BandPolicy(1, table).validate(8, 0.01)


def test_the_sampler_floor_lifts_the_controller_floor():
    limits = Limits(sampler_floor=0.01)
    assert limits.floor(16) == 0.01 and limits.floor(4) == LIMITS.exploration_mass / 4
    base = _with_a_low_last_band(16, 0.012)
    previous, hit = base, ()
    for _ in range(20):
        previous, hit = constrain((*base[:-1], 0.0), previous, base, limits)
        assert min(previous) >= 0.01
        BandPolicy(1, previous).validate(16, 0.01)
    assert "floor" in hit
    lifted = feasible_base((*([0.995 / 15] * 15), 0.005), limits)
    BandPolicy(0, lifted).validate(16, 0.01)


def test_a_base_with_an_empty_band_is_lifted_to_the_floor():
    base = feasible_base((0.5, 0.5, 0.0, 0.0), LIMITS)
    assert min(base) >= LIMITS.exploration_mass / 4 - 1e-12
    assert sum(base) == pytest.approx(1.0, abs=1e-12)
    assert feasible_base(_uniform(4), LIMITS) == _uniform(4)
