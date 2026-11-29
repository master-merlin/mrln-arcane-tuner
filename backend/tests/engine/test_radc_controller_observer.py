"""The band observer sums training loss, item counts and seconds per noise band and bucket on the
device, and reads nothing back until a flush."""
from __future__ import annotations

import json
import math
import random

import pytest
import torch

from app.engine.components.radc_controller import observer as observer_module
from app.engine.components.radc_controller.observer import BandObserver, band_index
from tests.engine.radc_controller_support import LinearFamily, count_host_reads

K = 8
CPU = torch.device("cpu")
FAMILY = LinearFamily(1000.0)
BUCKETS = ((512, 512, 1), (768, 512, 1))
BATCH_SIZES = (1, 3, 2, 4)


def _key(bucket) -> str:
    return "x".join(str(v) for v in bucket)


def _batch(generator, size: int):
    fractions = torch.rand(size, generator=generator)
    timesteps = fractions * FAMILY.scale
    like = torch.zeros(size, 4, 2, 2)
    pred = torch.randn(size, 4, 2, 2, generator=generator)
    target = torch.randn(size, 4, 2, 2, generator=generator)
    return timesteps, like, pred, target


def _reference_band(fraction: float) -> int:
    return min(math.floor(fraction * K), K - 1)


@pytest.mark.parametrize("accumulation", [1, 4, 16])
def test_a_window_of_mixed_batches_counts_every_item_once(accumulation):
    generator = torch.Generator().manual_seed(accumulation)
    observer = BandObserver(FAMILY, K, CPU)
    want = {_key(b): {"count": [0] * K, "loss_sum": [0.0] * K, "seconds": [0.0] * K} for b in BUCKETS}
    fed = 0
    for i in range(accumulation):
        size = BATCH_SIZES[i % len(BATCH_SIZES)]
        bucket = BUCKETS[i % len(BUCKETS)]
        seconds = 0.25 * (i + 1)
        timesteps, like, pred, target = _batch(generator, size)
        observer.observe(timesteps, like, pred, target, torch.tensor(9.0), bucket, seconds)
        fed += size
        row = want[_key(bucket)]
        for item in range(size):
            band = _reference_band(float(timesteps[item]) / FAMILY.scale)
            row["count"][band] += 1
            row["loss_sum"][band] += float(((pred[item].double() - target[item].double()) ** 2).mean())
            row["seconds"][band] += seconds / size
    got = observer.flush()
    assert got["bands"] == K and got["outside"] == 0 and got["loss_kind"] == "mse"
    assert sum(sum(row["count"]) for row in got["buckets"].values()) == fed
    seen = {key: row for key, row in want.items() if sum(row["count"])}
    assert set(got["buckets"]) == set(seen)
    for key, row in seen.items():
        assert got["buckets"][key]["count"] == row["count"]
        assert got["buckets"][key]["loss_sum"] == pytest.approx(row["loss_sum"], rel=1e-6, abs=1e-9)
        assert got["buckets"][key]["seconds"] == pytest.approx(row["seconds"], rel=1e-12, abs=1e-15)


def test_an_edge_fraction_lands_in_the_band_above():
    assert band_index(torch.tensor([0.125, 0.5, 1.0]), K).tolist() == [1, 4, 7]
    observer = BandObserver(FAMILY, K, CPU)
    timesteps = torch.tensor([125.0, 500.0, 1000.0])
    observer.observe(timesteps, torch.zeros(3, 1), None, None, torch.tensor(1.0), (64, 64, 1), 0.0)
    counts = observer.flush()["buckets"]["64x64x1"]["count"]
    assert counts == [0, 1, 0, 0, 1, 0, 0, 1]


def test_bf16_latents_bin_as_validation_measures_in_float32():
    # 124.9 rounds to 125.0 in bf16: a fraction just under the first edge, measured in the latents'
    # own dtype, would land on the edge and in the band above.
    observer = BandObserver(FAMILY, K, CPU)
    like = torch.zeros(2, 4, dtype=torch.bfloat16)
    observer.observe(torch.tensor([124.9, 500.0]), like, None, None, torch.tensor(1.0), (64, 64, 1), 0.0)
    counts = observer.flush()["buckets"]["64x64x1"]["count"]
    assert counts == [1, 0, 0, 0, 1, 0, 0, 0]


def test_a_reversed_and_a_unit_clock_bin_alike():
    fractions = [0.0, 0.05, 0.3, 0.49, 0.51, 0.8, 0.99, 1.0]
    results = []
    for family in (LinearFamily(1000.0, False), LinearFamily(1.0, True)):
        observer = BandObserver(family, K, CPU)
        timesteps = torch.tensor([family.timestep_of(f) for f in fractions])
        observer.observe(timesteps, torch.zeros(len(fractions), 1), None, None, torch.tensor(1.0), (64, 64, 1), 0.0)
        results.append(observer.flush()["buckets"]["64x64x1"]["count"])
    assert results[0] == results[1]
    assert sum(results[0]) == len(fractions)


def test_observe_reads_nothing_from_the_device():
    generator = torch.Generator().manual_seed(3)
    observer = BandObserver(FAMILY, K, CPU)
    batches = [_batch(generator, BATCH_SIZES[i % 4]) for i in range(64)]
    with count_host_reads() as reads:
        for i, (timesteps, like, pred, target) in enumerate(batches):
            observer.observe(timesteps, like, pred, target, torch.tensor(1.0), BUCKETS[i % 2], 0.1)
    assert reads.count == 0
    with count_host_reads() as reads:
        observer.flush()
    assert reads.count >= 1, "the counter saw no read in flush: it counts nothing"


def test_observe_leaves_the_random_streams_untouched():
    generator = torch.Generator().manual_seed(4)
    batches = [_batch(generator, 3) for _ in range(4)]
    observer = BandObserver(FAMILY, K, CPU)
    torch_state, python_state = torch.random.get_rng_state(), random.getstate()
    for timesteps, like, pred, target in batches:
        observer.observe(timesteps, like, pred, target, torch.tensor(1.0), BUCKETS[0], 0.1)
    observer.flush()
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert random.getstate() == python_state


def test_a_bad_fraction_is_counted_outside():
    observer = BandObserver(FAMILY, K, CPU)
    timesteps = torch.tensor([float("nan"), -100.0, 1500.0, 500.0])
    observer.observe(timesteps, torch.zeros(4, 1), None, None, torch.tensor(2.0), (64, 64, 1), 1.0)
    got = observer.flush()
    assert got["outside"] == 3
    row = got["buckets"]["64x64x1"]
    assert row["count"] == [0, 0, 0, 0, 1, 0, 0, 0]
    assert row["loss_sum"][4] == 2.0 and all(math.isfinite(v) for v in row["loss_sum"])


def test_more_buckets_than_the_bound_share_the_last_row():
    observer = BandObserver(FAMILY, K, CPU, max_buckets=64)
    for i in range(66):
        observer.observe(torch.tensor([500.0]), torch.zeros(1, 1), None, None, torch.tensor(1.0), (64 + i, 64, 1), 0.0)
    got = observer.flush()
    assert len(got["buckets"]) == 65
    assert sum(got["buckets"]["other"]["count"]) == 2
    assert observer._sums.shape == (65, K, 3)


def test_a_loss_the_observer_cannot_split_is_shared_and_named():
    observer = BandObserver(FAMILY, K, CPU)
    timesteps = torch.tensor([100.0, 600.0])
    observer.observe(timesteps, torch.zeros(2, 3, 4), torch.zeros(1, 3), torch.zeros(2, 3), torch.tensor(1.5),
                     (64, 64, 1), 0.0)
    got = observer.flush()
    row = got["buckets"]["64x64x1"]
    assert got["loss_kind"] == "step_loss"
    assert row["loss_sum"][0] == 1.5 and row["loss_sum"][4] == 1.5
    observer.observe(timesteps, torch.zeros(2, 3), torch.zeros(2, 3), torch.ones(2, 3), torch.tensor(1.5),
                     (64, 64, 1), 0.0)
    observer.observe(timesteps, torch.zeros(2, 3), None, None, torch.tensor(1.5), (64, 64, 1), 0.0)
    assert observer.flush()["loss_kind"] == "mixed"


def test_expanded_timesteps_keep_the_per_item_loss():
    observer = BandObserver(FAMILY, K, CPU)
    timesteps = torch.tensor([100.0, 300.0, 0.0, 800.0, 200.0, 700.0])
    pred = torch.stack([torch.full((2, 2), 0.5), torch.full((2, 2), 2.0)])
    target = torch.zeros(2, 2, 2)
    observer.observe(timesteps, torch.zeros(2, 2, 2), pred, target, torch.tensor(9.0), (64, 64, 1), 0.0)
    got = observer.flush()
    row = got["buckets"]["64x64x1"]
    assert got["loss_kind"] == "mse" and got["outside"] == 0
    assert row["count"] == [0, 0, 1, 0, 0, 0, 1, 0]
    assert row["loss_sum"][2] == 0.25 and row["loss_sum"][6] == 4.0


def test_timesteps_that_fit_no_item_count_are_counted_outside():
    observer = BandObserver(FAMILY, K, CPU)
    observer.observe(torch.tensor([100.0, 200.0, 300.0, 400.0, 500.0]), torch.zeros(2, 1), None, None,
                     torch.tensor(1.0), (64, 64, 1), 0.0)
    got = observer.flush()
    assert got["outside"] == 2
    assert all(sum(row["count"]) == 0 for row in got["buckets"].values())


def test_a_snapshot_restores_the_open_sums_exactly():
    generator = torch.Generator().manual_seed(5)
    observer = BandObserver(FAMILY, K, CPU)
    for i in range(7):
        timesteps, like, pred, target = _batch(generator, BATCH_SIZES[i % 4])
        observer.observe(timesteps, like, pred, target, torch.tensor(1.0), BUCKETS[i % 2], 0.1 * (i + 1))
    observer.observe(torch.tensor([500.0]), torch.zeros(1, 1), None, None, torch.tensor(1.0), BUCKETS[0], 0.3)
    observer.observe(torch.tensor([float("nan")]), torch.zeros(1, 1), None, None, torch.tensor(1.0), BUCKETS[0], 0.3)
    saved = json.loads(json.dumps(observer.snapshot()))
    restored = BandObserver(FAMILY, K, CPU)
    restored.restore(saved)
    assert restored.flush() == observer.flush()


def test_flush_empties_the_sums():
    observer = BandObserver(FAMILY, K, CPU)
    observer.observe(torch.tensor([500.0]), torch.zeros(1, 1), None, None, torch.tensor(1.0), BUCKETS[0], 0.3)
    assert observer.flush()["buckets"]
    empty = observer.flush()
    assert empty["buckets"] == {} and empty["outside"] == 0
    assert observer_module.band_index is band_index
