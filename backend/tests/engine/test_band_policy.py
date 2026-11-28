"""The band policy: the per-band draw probabilities a band-table sampler reads."""
from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from app.engine.strategies.band_policy import BandPolicy


def test_a_policy_of_the_wrong_length_is_refused():
    policy = BandPolicy(1, tuple([1 / 7] * 7))
    with pytest.raises(ValueError, match="8"):
        policy.validate(8, 0.01)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_probability_is_refused(bad):
    policy = BandPolicy(1, (bad,) + tuple([0.1] * 7))
    with pytest.raises(ValueError, match="finite"):
        policy.validate(8, 0.01)


def test_a_probability_below_the_floor_is_refused():
    policy = BandPolicy(1, (0.005,) + tuple([0.995 / 7] * 7))
    with pytest.raises(ValueError, match="floor"):
        policy.validate(8, 0.01)


def test_a_sum_off_one_is_refused():
    over = BandPolicy(1, (0.125 + 0.00001,) + tuple([0.125] * 7))
    with pytest.raises(ValueError, match="sum"):
        over.validate(8, 0.01)
    near = BandPolicy(1, (0.125 + 5e-7,) + tuple([0.125] * 7))
    near.validate(8, 0.01)


def test_a_policy_round_trips_through_its_dict():
    policy = BandPolicy(3, tuple([0.02] * 7 + [0.86]))
    data = policy.to_dict()
    assert data == {"version": 3, "probabilities": [0.02] * 7 + [0.86]}
    assert BandPolicy.from_dict(json.loads(json.dumps(data))) == policy


@pytest.mark.parametrize("data", [
    {"probabilities": [0.5, 0.5]},
    {"version": 1},
    {"version": "1", "probabilities": [0.5, 0.5]},
    {"version": True, "probabilities": [0.5, 0.5]},
    {"version": 1, "probabilities": (0.5, 0.5)},
    {"version": 1, "probabilities": "0.5"},
])
def test_a_malformed_policy_dict_is_refused(data):
    with pytest.raises(ValueError):
        BandPolicy.from_dict(data)


def test_a_policy_is_frozen_and_hashable():
    policy = BandPolicy(0, (0.5, 0.5))
    with pytest.raises(AttributeError):
        policy.version = 2  # type: ignore[misc]
    assert hash(policy) == hash(BandPolicy(0, (0.5, 0.5)))
    assert {policy, BandPolicy(0, (0.5, 0.5))} == {policy}


def test_the_module_imports_without_torch():
    code = (
        "import sys; import app.engine.strategies.band_policy; "
        "print('torch' in sys.modules)"
    )
    from pathlib import Path

    backend = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=backend, capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "False"
