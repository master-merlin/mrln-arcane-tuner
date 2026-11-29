"""Every registered definition's training draws land in the band observer's bands as the shared
noise fraction puts them.

Each definition's own trainer is built as a job builds it (``noise_map.sampling_shell``), asked for
its own draws (a dual-expert definition through its router, per optimizer step), and the draws are
fed to the observer batch by batch. The observer's share per band must equal
``band_shares(noise_fraction_of(...))`` of the same draws. A definition either passes that check
or is shown to offer no validation; anything else fails by name. No family is named in a check.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import pytest
import torch

from app.engine.components.radc_controller import observer as observer_module
from app.engine.components.radc_controller.observer import BandObserver
from app.engine.core import noise_map
from app.engine.core.pipeline.noise_bands import band_edges, band_shares, noise_fraction_of, timesteps_for_bands
from app.engine.models.registry import registry
from tests.engine.test_radc_focus_registry import (
    BATCH,
    ROUTED_CALLS,
    ROUTED_STEPS,
    STEPS,
    SMALL_GRID,
    _definitions,
    _latent_shape,
    _name,
    _reference,
    _routed,
    _router,
)

pytestmark = pytest.mark.xdist_group("radc_controller_registry")

K = 8
CALLS = 2048 // BATCH  # 2048 draws of a single model
PROGRESS = 0.5
TOLERANCE = 1e-12
CPU = torch.device("cpu")
UNAVAILABLE = "Validation is unavailable"


@dataclass
class Outcome:
    kind: str  # "binned", "declared" or "undrawable"
    problems: list[str] = field(default_factory=list)


def _shell(defn):
    torch.default_generator.manual_seed(0)
    return noise_map.sampling_shell(defn, {"seed": 0}, STEPS)


def _like(defn, batch: int = BATCH) -> torch.Tensor:
    """Zero latents of the family's rank and batch size, three frames for video (the oracle's shape)."""
    return torch.zeros(batch, *_reference(defn).shape[1:])


class _Recorder:
    """Wraps a trainer's ``sample_timesteps``: every call's draws, and the routed expert if any."""

    def __init__(self, trainer, router):
        self.calls: list[torch.Tensor] = []
        self.experts: list[str | None] = []
        real = trainer.sample_timesteps

        def recording(batch_size, latents=None):
            drawn = real(batch_size, latents)
            # Kept in the family's own dtype, as training hands them to the observer:
            # a discrete scheduler's ``add_noise`` indexes by integer timesteps.
            self.calls.append(drawn.detach().reshape(-1))
            self.experts.append(None if router is None else router.active_expert)
            return drawn

        trainer.sample_timesteps = recording


def _own_draws(trainer, defn) -> _Recorder:
    """The definition's own draws, one entry per ``sample_timesteps`` call."""
    router = _router(trainer, defn)
    recorder = _Recorder(trainer, router)
    latents = torch.zeros(_latent_shape(defn, SMALL_GRID))
    if router is None:
        trainer.global_step = round(PROGRESS * STEPS)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            for _ in range(CALLS):
                trainer.sample_timesteps(BATCH, latents)
    else:
        _routed(trainer, router, latents, PROGRESS)
        assert len(recorder.calls) == ROUTED_STEPS * ROUTED_CALLS
    return recorder


def _observed(trainer, calls, like) -> dict:
    observer = BandObserver(trainer, K, CPU)
    for drawn in calls:
        observer.observe(drawn, like, None, None, torch.zeros(()), (64, 64, 1), 0.0)
    return observer.flush()


def _counts(flushed: dict) -> list[int]:
    rows = list(flushed["buckets"].values())
    return [sum(row["count"][b] for row in rows) for b in range(K)]


def _bin_problems(trainer, calls, like) -> list[str]:
    """Where the observer's shares of ``calls`` differ from the shared noise fraction's."""
    flushed = _observed(trainer, calls, like)
    counts = _counts(flushed)
    total = sum(counts)
    want = band_shares(noise_fraction_of(trainer, torch.cat(calls), like), K)
    problems = []
    if flushed["outside"]:
        problems.append(f"{flushed['outside']} items outside every band")
    if total != len(calls) * like.shape[0]:
        problems.append(f"{total} items counted of {len(calls) * like.shape[0]}")
    got = [c / total for c in counts] if total else [0.0] * K
    if any(abs(g - w) > TOLERANCE for g, w in zip(got, want, strict=True)):
        problems.append(f"the observer's shares {got} differ from the noise fraction's {want}")
    return problems


def _offers_no_validation(trainer, defn) -> bool:
    try:
        timesteps_for_bands(trainer, K, _reference(defn))
    except ValueError as exc:
        return UNAVAILABLE in str(exc)
    except Exception:  # noqa: BLE001 -- any other failure is no declaration
        return False
    return False


def _outcome(defn) -> Outcome:
    trainer = None
    try:
        trainer = _shell(defn)
        recorder = _own_draws(trainer, defn)
        return Outcome("binned", _bin_problems(trainer, recorder.calls, _like(defn)))
    except Exception as exc:  # noqa: BLE001 -- reported by name unless shown to offer no validation
        if trainer is not None and _offers_no_validation(trainer, defn):
            return Outcome("declared")
        return Outcome("undrawable", [f"could not be built, drawn or binned: {type(exc).__name__}: {exc}"])


@functools.lru_cache(maxsize=None)
def _result(definition_id: str) -> Outcome:
    return _outcome(registry.get_definition(definition_id))


def _report(defn, outcome: Outcome) -> str:
    return f"{_name(defn)} ({outcome.kind}): " + "; ".join(outcome.problems)


@pytest.mark.parametrize("definition_id", [pytest.param(d.id, id=_name(d)) for d in _definitions()])
def test_every_definition_bins_its_own_draws(definition_id):
    outcome = _result(definition_id)
    assert outcome.kind in ("binned", "declared") and not outcome.problems, \
        _report(registry.get_definition(definition_id), outcome)


def test_every_definition_is_binned_or_offers_no_validation():
    definitions = _definitions()
    assert len(definitions) >= 32, f"only {len(definitions)} definitions: the registry did not load"
    failures = [_report(d, _result(d.id)) for d in definitions
                if _result(d.id).kind not in ("binned", "declared") or _result(d.id).problems]
    assert not failures, "\n".join(failures)
    assert any(_result(d.id).kind == "binned" for d in definitions)


# ── Positive controls: break the observer's binning alone ────────────────────


def _base_clock(trainer, defn) -> bool:
    """The family's noise fraction is ``t / 1000`` exactly on the band edges."""
    edges = band_edges(K).float()
    try:
        fractions = noise_fraction_of(trainer, edges * 1000.0, _reference(defn))
    except Exception:  # noqa: BLE001 -- not a usable control
        return False
    return torch.equal(fractions.double(), edges.double())


@functools.lru_cache(maxsize=1)
def _control_id() -> str:
    """A binned single-model definition on the base clock whose draws are not symmetric over the bands."""
    for defn in _definitions():
        if _result(defn.id).kind != "binned" or _result(defn.id).problems:
            continue
        trainer = _shell(defn)
        if _router(trainer, defn) is not None or not _base_clock(trainer, defn):
            continue
        calls = _own_draws(trainer, defn).calls
        shares = band_shares(noise_fraction_of(trainer, torch.cat(calls), _like(defn)), K)
        if max(abs(a - b) for a, b in zip(shares, shares[::-1])) > 0.01:
            return defn.id
    raise AssertionError("no binned base-clock definition with asymmetric draws to break")


def test_positive_control_a_binning_defect_in_the_observer_is_reported(monkeypatch):
    defn = registry.get_definition(_control_id())
    trainer = _shell(defn)
    calls = _own_draws(trainer, defn).calls
    real = observer_module.band_index

    monkeypatch.setattr(observer_module, "band_index", lambda f, count: count - 1 - real(f, count))
    assert _bin_problems(trainer, calls, _like(defn)), f"{_name(defn)}: a reversed binning was not reported"

    inner = band_edges(K)[1:-1]
    monkeypatch.setattr(observer_module, "band_index",
                        lambda f, count: torch.bucketize(f.double(), inner.to(f.device), right=False))
    on_edges = [band_edges(K)[1:-1].float() * 1000.0]
    assert _bin_problems(trainer, on_edges, _like(defn, len(on_edges[0]))), \
        f"{_name(defn)}: an inner edge binned into the band below was not reported"
    monkeypatch.setattr(observer_module, "band_index", real)
    assert not _bin_problems(trainer, on_edges, _like(defn, len(on_edges[0])))


def test_a_dual_expert_window_fills_both_experts_bands():
    dual = [d for d in _definitions() if _result(d.id).kind == "binned"
            and noise_map.capabilities(d).get("dual_expert")]
    assert dual, "no binned dual-expert definition: this check would be vacuous"
    failures = []
    for defn in dual:
        trainer = _shell(defn)
        recorder = _own_draws(trainer, defn)
        like = _like(defn)
        flushed = _observed(trainer, recorder.calls, like)  # one window over both experts
        counts = _counts(flushed)
        experts = sorted(set(recorder.experts))
        if len(experts) < 2:
            failures.append(f"{_name(defn)}: the window drew for {experts} only")
        for expert in experts:
            own = torch.cat([c for c, e in zip(recorder.calls, recorder.experts) if e == expert])
            shares = band_shares(noise_fraction_of(trainer, own, like), K)
            empty = [b for b, share in enumerate(shares) if share > 0 and counts[b] == 0]
            if empty:
                failures.append(f"{_name(defn)}: expert {expert}'s bands {empty} have no count")
        if flushed["outside"]:
            failures.append(f"{_name(defn)}: {flushed['outside']} items outside")
    assert not failures, "\n".join(failures)
