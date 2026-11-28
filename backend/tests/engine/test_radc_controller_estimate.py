"""The per-band learning value from the last three held-out validation passes, and when it holds."""
from __future__ import annotations

import inspect
import random

import pytest
import torch

from app.engine.components.radc_controller import estimate as estimate_module
from app.engine.components.radc_controller.estimate import (
    FEW_PASSES,
    INTERVAL_HAS_ZERO,
    NO_KNOWN_BAND,
    NOISY,
    NON_FINITE,
    OTHER_MEASUREMENT,
    STALE,
    UNSTEADY,
    change_since,
    estimate,
    few_images,
)
from app.engine.core.validation_compare import ONE_DRAW

IMAGES, DRAWS, BANDS = 6, 2, 8
CENTRES = [(b + 0.5) / BANDS for b in range(BANDS)]
EVERY = 100
SEED = 7


def _record(step, loss, images=IMAGES, draws=DRAWS, keys=None):
    """A pass's record; ``loss(image, draw, band)`` gives each loss."""
    keys = keys or [f"img{i}" for i in range(images)]
    return {
        "step": step,
        "band_centres": list(CENTRES),
        "image_keys": list(keys),
        "noise_draws": draws,
        "image_band_loss": [[[loss(i, d, b) for b in range(BANDS)] for d in range(draws)] for i in range(len(keys))],
    }


def _band2(values, **kwargs):
    """Passes at steps 0, 100, 200 where band 2 takes ``values`` and every other band stays 1.0."""
    return [_record(100 * n, lambda i, d, b, v=v: v if b == 2 else 1.0, **kwargs) for n, v in enumerate(values)]


def test_a_steady_improvement_is_known():
    result = estimate(_band2([1.00, 0.90, 0.80]), 200, EVERY, SEED)
    band = result.bands[2]
    assert result.hold is None and result.step == 200
    assert band.reason is None
    assert band.value == pytest.approx(0.10, abs=1e-12)
    assert band.interval[0] > 0
    assert band.draw_sd == pytest.approx(0.0, abs=1e-12)
    assert all(b.value is None for k, b in enumerate(result.bands) if k != 2)


def _draws_disagree():
    def loss(i, d, b, n):
        return 1.0 + (0.2 * n if d else -0.2 * n) if b == 2 else 1.0
    return [_record(100 * n, lambda i, d, b, n=n: loss(i, d, b, n)) for n in range(3)]


def _null_loss():
    records = _band2([1.00, 0.90, 0.80])
    records[1]["image_band_loss"][3][0][2] = None
    return records


def _changed_keys():
    records = _band2([1.00, 0.90, 0.80])
    records[2] = _record(200, lambda i, d, b: 0.8 if b == 2 else 1.0, keys=[f"other{i}" for i in range(IMAGES)])
    return records


def _at_steps(steps):
    records = _band2([1.00, 0.90, 0.80])
    for record, step in zip(records, steps, strict=True):
        record["step"] = step
    return records


HOLDS = [
    pytest.param(_band2([1.00, 0.90]), 100, "hold", FEW_PASSES, id="two-passes"),
    pytest.param(_band2([1.00, 0.90, 0.80], images=4), 200, "band", few_images(4), id="four-images"),
    pytest.param(_band2([1.00, 0.90, 0.80], draws=1), 200, "band", ONE_DRAW, id="one-draw"),
    pytest.param(_draws_disagree(), 200, "band", NOISY, id="draws-disagree"),
    pytest.param(_band2([1.00, 0.80, 0.90]), 200, "band", UNSTEADY, id="unsteady"),
    pytest.param(_null_loss(), 200, "band", NON_FINITE, id="null-loss"),
    pytest.param(_changed_keys(), 200, "hold", OTHER_MEASUREMENT, id="changed-keys"),
    pytest.param(_band2([1.00, 0.90, 0.80]), 401, "hold", STALE, id="old-latest-pass"),
    pytest.param(_at_steps([0, 100, 400]), 400, "hold", STALE, id="gap-inside-the-window"),
]


@pytest.mark.parametrize(("records", "current", "where", "reason"), HOLDS)
def test_too_little_or_noisy_data_holds(records, current, where, reason):
    result = estimate(records, current, EVERY, SEED)
    band = result.bands[2]
    assert band.value is None and band.interval is None
    assert band.reason == reason
    if where == "hold":
        assert result.hold == reason
    else:
        assert result.hold == NO_KNOWN_BAND


def test_a_gap_of_exactly_two_intervals_is_not_stale():
    result = estimate(_at_steps([0, 100, 300]), 300, EVERY, SEED)
    assert result.hold is None and result.bands[2].value == pytest.approx(0.10, abs=1e-12)


def test_an_interval_that_includes_zero_holds():
    def loss(i, d, b, n):
        if b != 2:
            return 1.0
        return 1.0 - (0.1 * n if i < 3 else -0.08 * n) + 0.001 * d * n
    records = [_record(100 * n, lambda i, d, b, n=n: loss(i, d, b, n)) for n in range(3)]
    band = estimate(records, 200, EVERY, SEED).bands[2]
    assert band.reason == INTERVAL_HAS_ZERO


def _flat(step, value, **kwargs):
    return _record(step, lambda i, d, b: value, **kwargs)


def test_a_change_since_a_baseline_is_signed_and_known():
    worse = change_since(_flat(0, 1.0), _flat(100, 1.2), SEED)
    assert worse.reason is None and worse.value == pytest.approx(-0.2, abs=1e-12)
    better = change_since(_flat(0, 1.0), _flat(100, 0.9), SEED)
    assert better.reason is None and better.value == pytest.approx(0.1, abs=1e-12)
    few = change_since(_flat(0, 1.0, images=4), _flat(100, 1.2, images=4), SEED)
    assert few.value is None and few.reason == few_images(4)
    one = change_since(_flat(0, 1.0, draws=1), _flat(100, 1.2, draws=1), SEED)
    assert one.value is None and one.reason == ONE_DRAW
    other = change_since(_flat(0, 1.0), _flat(100, 1.2, keys=[f"x{i}" for i in range(IMAGES)]), SEED)
    assert other.value is None and other.reason == OTHER_MEASUREMENT


def test_one_outlier_image_does_not_make_a_trend():
    def loss(i, d, b, n):
        return 100.0 if (i == 0 and n == 2) else 1.0
    records = [_record(100 * n, lambda i, d, b, n=n: loss(i, d, b, n)) for n in range(3)]
    result = estimate(records, 200, EVERY, SEED)
    assert result.hold == NO_KNOWN_BAND
    assert all(b.value is None for b in result.bands) and result.overall.value is None


def test_training_loss_is_no_input():
    assert "flush" not in inspect.signature(estimate).parameters
    source = inspect.getsource(estimate_module)
    assert "flush" not in source and "loss_sum" not in source


def test_the_estimate_is_the_same_twice_and_leaves_random_untouched():
    records = _band2([1.00, 0.90, 0.80])
    python_state, torch_state = random.getstate(), torch.random.get_rng_state()
    first = estimate(records, 200, EVERY, SEED)
    second = estimate(records, 200, EVERY, SEED)
    assert first == second
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
