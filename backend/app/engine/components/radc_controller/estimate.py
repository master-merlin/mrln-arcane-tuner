"""How much each noise band is still learning, from the last three held-out validation passes.

Pure functions over the records a validation pass writes (``validation_pass._record``); no torch.
A value is given only when the passes measure the same images the same way, are recent and
evenly spaced, and the trend is larger than the noise of the measurement; otherwise it holds,
with its reason.
"""
from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from app.engine.core.validation_compare import MIN_IMAGES, ONE_DRAW, _percentile_interval

PASSES = 3
FEW_PASSES = f"fewer than {PASSES} validation passes"
OTHER_MEASUREMENT = "the passes measure other images or bands"
STALE = "stale validation"
NO_KNOWN_BAND = "no band is known"
NOISY = "measurement noise alone is as large as the trend"
UNSTEADY = "no steady trend"
INTERVAL_HAS_ZERO = "the interval includes 0"
NON_FINITE = "a loss is missing or not finite"
OVERALL = "overall"


def few_images(images: int) -> str:
    return f"too few held-out images ({images}); at least {MIN_IMAGES}"


@dataclass(frozen=True)
class BandEstimate:
    value: float | None
    reason: str | None
    interval: tuple[float, float] | None
    draw_sd: float | None


@dataclass(frozen=True)
class Estimate:
    step: int
    bands: tuple[BandEstimate, ...]
    overall: BandEstimate
    hold: str | None


def _unknown(reason: str) -> BandEstimate:
    return BandEstimate(None, reason, None, None)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _measured(record: dict) -> bool:
    losses = record.get("image_band_loss")
    return isinstance(losses, list) and isinstance(record.get("image_keys"), list) and bool(record.get("band_centres"))


def same_measurement(a: dict, b: dict) -> bool:
    """Whether two pass records measure the same images on the same band grid."""
    return (
        _measured(a) and _measured(b)
        and a["band_centres"] == b["band_centres"]
        and a["image_keys"] == b["image_keys"]
    )


def _draws(records: Sequence[dict]) -> int:
    return min(min(int(r.get("noise_draws", 1)), *(len(image) for image in r["image_band_loss"])) for r in records)


def _series(record: dict, draws: int, band: int | None) -> list[list[float | None]]:
    """``[image][draw]``: one band's loss, or (``band`` None) each image's mean over bands."""
    out = []
    for image in record["image_band_loss"]:
        row = []
        for draw in image[:draws]:
            if band is not None:
                row.append(draw[band])
            else:
                row.append(_mean(draw) if all(_finite(v) for v in draw) else None)
        out.append(row)
    return out


def _known(per: list[list[float]], images: int, draws: int, rng: random.Random, resamples: int,
           extra_check=None) -> BandEstimate:
    """The rule shared by a trend and a change: ``per[image][draw]`` values, known only when the
    draws agree more than the value's size and the bootstrap interval over images excludes 0."""
    value = _mean([v for row in per for v in row])
    per_draw = [_mean([row[d] for row in per]) for d in range(draws)]
    deviation = statistics.stdev(per_draw)
    if not deviation < abs(value):
        return BandEstimate(None, NOISY, None, deviation)
    if extra_check is not None and (why := extra_check()):
        return BandEstimate(None, why, None, deviation)
    per_image = [_mean(row) for row in per]
    samples = [_mean([per_image[rng.randrange(images)] for _ in range(images)]) for _ in range(resamples)]
    low, high = _percentile_interval(samples)
    if not (low > 0 or high < 0):
        return BandEstimate(None, INTERVAL_HAS_ZERO, None, deviation)
    return BandEstimate(value, None, (low, high), deviation)


def _size_reason(images: int, draws: int) -> str | None:
    if images < MIN_IMAGES:
        return few_images(images)
    if draws < 2:
        return ONE_DRAW
    return None


def _rng(seed: int, step: int, band: int | None) -> random.Random:
    return random.Random(f"{seed}/{step}/{OVERALL if band is None else band}")


def _trend(passes: Sequence[dict], draws: int, band: int | None, seed: int, resamples: int) -> BandEstimate:
    first, middle, last = (_series(r, draws, band) for r in passes)
    images = len(first)
    if any(not _finite(v) for series in (first, middle, last) for row in series for v in row):
        return _unknown(NON_FINITE)
    if any(v <= 0 for row in first for v in row):
        return _unknown(NON_FINITE)
    if why := _size_reason(images, draws):
        return _unknown(why)
    per = [[(first[i][d] - last[i][d]) / (2.0 * first[i][d]) for d in range(draws)] for i in range(images)]

    def unsteady() -> str | None:
        early = _mean([first[i][d] - middle[i][d] for i in range(images) for d in range(draws)])
        late = _mean([middle[i][d] - last[i][d] for i in range(images) for d in range(draws)])
        return None if early * late > 0 else UNSTEADY

    return _known(per, images, draws, _rng(seed, passes[-1]["step"], band), resamples, unsteady)


def _stale(passes: Sequence[dict], current_step: int, every: int) -> bool:
    steps = [int(r["step"]) for r in passes]
    gaps = [b - a for a, b in zip(steps, steps[1:])] + [int(current_step) - steps[-1]]
    return any(gap > 2 * every for gap in gaps)


def estimate(records: Sequence[dict], current_step: int, every: int, seed: int, resamples: int = 2000) -> Estimate:
    """Each band's learning value over the last three passes: ``(L0 - L2) / (2 * L0)`` per image and
    draw, averaged; positive means the held-out loss is still falling."""
    records = list(records)
    step = int(records[-1]["step"]) if records else int(current_step)

    def held(reason: str, bands: int) -> Estimate:
        return Estimate(step, tuple(_unknown(reason) for _ in range(bands)), _unknown(reason), reason)

    bands = len(records[-1].get("band_centres") or []) if records else 0
    if len(records) < PASSES:
        return held(FEW_PASSES, bands)
    passes = records[-PASSES:]
    if not all(same_measurement(passes[0], r) for r in passes[1:]):
        return held(OTHER_MEASUREMENT, bands)
    if _stale(passes, current_step, every):
        return held(STALE, bands)
    draws = _draws(passes)
    per_band = tuple(_trend(passes, draws, b, seed, resamples) for b in range(bands))
    overall = _trend(passes, draws, None, seed, resamples)
    hold = None if any(b.value is not None for b in per_band) else NO_KNOWN_BAND
    return Estimate(step, per_band, overall, hold)


def change_since(baseline: dict, latest: dict, seed: int, resamples: int = 2000) -> BandEstimate:
    """The held-out change since ``baseline``: ``(B - L) / B`` per image and draw on each image's
    mean over bands; positive is better than the baseline, negative worse."""
    if not same_measurement(baseline, latest):
        return _unknown(OTHER_MEASUREMENT)
    draws = _draws([baseline, latest])
    before, after = _series(baseline, draws, None), _series(latest, draws, None)
    images = len(before)
    if any(not _finite(v) for series in (before, after) for row in series for v in row):
        return _unknown(NON_FINITE)
    if any(v <= 0 for row in before for v in row):
        return _unknown(NON_FINITE)
    if why := _size_reason(images, draws):
        return _unknown(why)
    per = [[(before[i][d] - after[i][d]) / before[i][d] for d in range(draws)] for i in range(images)]
    return _known(per, images, draws, _rng(seed, int(latest["step"]), None), resamples)
