"""The controller's state machine, run once per validation pass.

Each call runs, in order, the stages it reaches and records them: observe (the pass and the
training sums since the last), propose, constrain, apply (a trial table under a new version),
validate (an open trial against the pass it was applied on), accept or revert. Every table it
emits goes through one path, :meth:`RadcController._emit`: the constraints, then the band
policy contract. The generalization guard caps the distance from the base while training
improves and held-out validation worsens; it only ever advises a stop. Pure; no torch.
"""
from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from app.engine.components.radc_controller import constraints
from app.engine.components.radc_controller.constraints import Limits, feasible_base, total_variation
from app.engine.components.radc_controller.estimate import (
    STALE,
    BandEstimate,
    Estimate,
    change_since,
    estimate,
)
from app.engine.strategies.band_policy import BandPolicy

HOLD, APPLY, ACCEPT, REVERT = "hold", "apply", "accept", "revert"
COOLDOWN = "cooldown"
UNPROVEN = "unproven"
WORSE = "worse than its baseline"
BETTER = "better than its baseline"
TRIAL_OPEN = "trial open"
NO_PROPOSAL = "no proposal"
NO_CHANGE = "no change"
STOP = "stop"
# A constrained table within this total variation of the current one is no new table.
UNCHANGED = 1e-9

COOLDOWN_PASSES = 2
ACCEPT_AFTER = 2
UNPROVEN_AFTER = 4
GUARDED_FOR_ADVICE = 2
KEEP_RECORDS = 4
KEEP_ACCEPTED = 32
KEEP_DECISIONS = 64
_RECORD_KEYS = ("step", "band_centres", "image_keys", "noise_draws", "image_band_loss")


def _without_seconds(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_seconds(v) for k, v in value.items() if k != "seconds"}
    if isinstance(value, (list, tuple)):
        return [_without_seconds(v) for v in value]
    return value


@dataclass(frozen=True)
class Decision:
    step: int
    action: str
    version: int
    reasons: tuple[str, ...]
    evidence: dict = field(default_factory=dict)
    advice: str | None = None

    def outcome(self) -> dict:
        """The decision without wall time: what replay and resume comparisons use."""
        return {**self.to_dict(), "evidence": _without_seconds(self.evidence)}

    def summary(self) -> dict:
        """The decision without its evidence, which the decision log keeps."""
        return {
            "step": self.step, "action": self.action, "version": self.version, "reasons": list(self.reasons),
            "advice": self.advice,
        }

    def to_dict(self) -> dict:
        return {**self.summary(), "evidence": self.evidence}

    @classmethod
    def from_dict(cls, saved: dict) -> "Decision":
        return cls(int(saved["step"]), str(saved["action"]), int(saved["version"]), tuple(saved["reasons"]),
                   saved.get("evidence") or {}, saved.get("advice"))


def _band_dict(band: BandEstimate) -> dict:
    return {"value": band.value, "reason": band.reason,
            "interval": None if band.interval is None else list(band.interval), "draw_sd": band.draw_sd}


def _estimate_dict(est: Estimate) -> dict:
    return {"step": est.step, "hold": est.hold, "overall": _band_dict(est.overall),
            "bands": [_band_dict(b) for b in est.bands]}


def _reduced(record: dict) -> dict:
    return copy.deepcopy({key: record[key] for key in _RECORD_KEYS if key in record})


def _band_means(flush: dict) -> tuple[list[int], list[float]]:
    bands = int(flush["bands"])
    counts, sums = [0] * bands, [0.0] * bands
    for row in flush["buckets"].values():
        for b in range(bands):
            counts[b] += int(row["count"][b])
            sums[b] += float(row["loss_sum"][b])
    return counts, sums


def training_fell(previous: dict | None, flush: dict | None) -> bool:
    """Whether the training loss fell: the equal-weight mean over bands of ``loss_sum / count``,
    over the bands counted in both flushes, of one loss kind."""
    if not previous or not flush or previous.get("loss_kind") != flush.get("loss_kind"):
        return False
    if int(previous.get("bands", -1)) != int(flush.get("bands", -2)):
        return False
    before_counts, before_sums = _band_means(previous)
    after_counts, after_sums = _band_means(flush)
    shared = [b for b in range(len(after_counts)) if before_counts[b] > 0 and after_counts[b] > 0]
    if not shared:
        return False
    before = sum(before_sums[b] / before_counts[b] for b in shared) / len(shared)
    after = sum(after_sums[b] / after_counts[b] for b in shared) / len(shared)
    return after < before


class RadcController:
    """One band table, moved from held-out validation trends, one validation pass at a time."""

    SCHEMA = 1

    def __init__(self, base: Sequence[float], every: int, seed: int, limits: Limits = Limits()):
        self.limits = limits
        self.every = int(every)
        self.seed = int(seed)
        self.base = feasible_base(base, limits)
        # A base the floor lifts is another table than the one it came from (the sampler's v0),
        # so it takes the next version: a version names one table.
        self._version = -1 if self.base == tuple(float(p) for p in base) else 0
        self._policy: BandPolicy | None = None
        self._accepted: list[dict] = []
        self._records: list[dict] = []
        self._last_flush: dict | None = None
        self._decisions: list[dict] = []
        self._trial: dict | None = None
        self._cooldown = 0
        self._guard = False
        self._guarded_in_row = 0
        policy, _ = self._emit(self.base, self.base)
        self._accept(policy)

    # ── The one emit path ──

    @property
    def band_count(self) -> int:
        return len(self.base)

    @property
    def policy(self) -> BandPolicy:
        return self._policy

    def _cap(self) -> float | None:
        """While the guard is on, the distance from the base no table may pass: the newest
        accepted table's."""
        if not self._guard or not self._accepted:
            return None
        return total_variation(self._last_accepted, self.base)

    def _emit(self, candidate, previous, keep_version: int | None = None, unless_unchanged: bool = False,
              restoring: bool = False) -> tuple[BandPolicy | None, tuple[str, ...]]:
        """``candidate`` through the constraints and the band policy contract, installed as the
        policy under a new version (or ``keep_version`` when the table comes back unchanged).
        With ``unless_unchanged``, a table the constraints bring back to the current policy
        installs nothing and gives ``None``.

        The guard's cap is read here, from the controller's own state, so no path can install a
        table past it by leaving it out. Only ``restoring`` a saved table is exempt: that table
        was installed under the cap of its own pass, and the next pass judges it."""
        cap = None if restoring else self._cap()
        table, limits_hit = constraints.constrain(candidate, previous, self.base, self.limits, cap)
        table = tuple(float(p) for p in table)
        if unless_unchanged and total_variation(table, self._policy.probabilities) < UNCHANGED:
            return None, limits_hit
        if keep_version is not None and table == tuple(candidate):
            version = keep_version
        else:
            version = self._version + 1
        policy = BandPolicy(version, table)
        # The floor is at least the sampler's band_table_floor, so a table that passes here
        # passes the sampler's own check; nothing below the floor is allowed.
        policy.validate(self.band_count, self.limits.floor(self.band_count))
        self._version = max(self._version, version)
        self._policy = policy
        return self._policy, limits_hit

    def _accept(self, policy: BandPolicy) -> None:
        self._accepted.append(policy.to_dict())
        del self._accepted[:-KEEP_ACCEPTED]

    def adopt(self, policy: BandPolicy) -> None:
        """Takes ``policy`` (a resumed sampler's table) as the accepted table at its version,
        through the one emit path; a table the constraints must repair gets the next version."""
        table = tuple(float(p) for p in policy.probabilities)
        self._version = max(self._version, int(policy.version))
        emitted, _ = self._emit(table, table, keep_version=int(policy.version), restoring=True)
        self._accepted = []
        self._accept(emitted)

    @property
    def _last_accepted(self) -> tuple[float, ...]:
        return tuple(self._accepted[-1]["probabilities"])

    # ── One pass ──

    def _update_guard(self, est: Estimate, flush: dict) -> None:
        """Guards this pass when training improved while held-out got worse."""
        overall = est.overall.value
        if training_fell(self._last_flush, flush) and overall is not None and overall < 0:
            self._guard = True
            self._guarded_in_row += 1
        else:
            self._guarded_in_row = 0
            if overall is not None and overall >= 0:
                self._guard = False

    def _trial_change(self, reduced: dict) -> BandEstimate:
        previous = self._records[-2] if len(self._records) >= 2 else None
        if previous is not None and int(reduced["step"]) - int(previous["step"]) > 2 * self.every:
            return BandEstimate(None, STALE, None, None)
        # change_since is unknown for a pass of another measurement than the baseline.
        return change_since(self._trial["baseline"], reduced, self.seed)

    def on_validation(self, record: dict, flush: dict, step: int) -> Decision:
        """Decides on one validation pass; ``flush`` is the training sums since the last pass."""
        reduced = _reduced(record)
        self._records.append(reduced)
        del self._records[:-KEEP_RECORDS]
        est = estimate(self._records, step, self.every, self.seed)
        stages = ["observe"]
        self._update_guard(est, flush)
        self._last_flush = copy.deepcopy(flush)
        advice = STOP if self._guarded_in_row >= GUARDED_FOR_ADVICE else None
        cap = self._cap()
        evidence: dict[str, Any] = {
            "stages": stages, "estimate": _estimate_dict(est), "flush": copy.deepcopy(flush), "candidate": None,
            "limits": [], "cap": cap, "guard": self._guard, "parent": None, "baseline_step": None, "change": None,
        }

        if self._trial is not None:
            action, reasons = self._judge_trial(reduced, stages, evidence, cap)
        elif self._cooldown > 0:
            self._cooldown -= 1
            action, reasons = HOLD, (COOLDOWN,)
        elif est.hold is not None:
            action, reasons = HOLD, (est.hold,)
        else:
            stages.append("propose")
            candidate = constraints.propose(self.base, est, self.limits)
            if candidate is None:
                action, reasons = HOLD, (NO_PROPOSAL,)
            else:
                stages.append("constrain")
                parent = self._accepted[-1]["version"]
                policy, limits_hit = self._emit(candidate, self._policy.probabilities, unless_unchanged=True)
                evidence.update(candidate=list(candidate), limits=list(limits_hit))
                if policy is None:
                    # The limits (the guard's cap, say) leave the table as it is: no trial.
                    action, reasons = HOLD, tuple(limits_hit) or (NO_CHANGE,)
                else:
                    stages.append("apply")
                    self._trial = {"version": policy.version, "parent": parent, "baseline": reduced, "passes": 0}
                    evidence.update(parent=parent, baseline_step=int(reduced["step"]))
                    action, reasons = APPLY, tuple(limits_hit)

        decision = Decision(int(step), action, self._policy.version, tuple(reasons), evidence, advice)
        self._decisions.append(decision.summary())
        del self._decisions[:-KEEP_DECISIONS]
        return decision

    def _judge_trial(self, reduced: dict, stages: list, evidence: dict, cap) -> tuple[str, tuple[str, ...]]:
        trial = self._trial
        trial["passes"] += 1
        stages.append("validate")
        change = self._trial_change(reduced)
        evidence.update(parent=trial["parent"], baseline_step=int(trial["baseline"]["step"]),
                        change=_band_dict(change))
        known = change.value is not None
        if known and change.value < 0:
            return self._revert(stages, evidence,WORSE)
        if cap is not None and total_variation(self._policy.probabilities, self.base) > cap + constraints.SLACK:
            # The guard caps the distance from the base at the accepted table's: a trial beyond
            # it is neither kept open nor accepted, whatever its change.
            return self._revert(stages, evidence,constraints.CAP)
        if known and trial["passes"] >= ACCEPT_AFTER:
            stages.append("accept")
            policy, limits_hit = self._emit(self._policy.probabilities, self._policy.probabilities,
                                            keep_version=self._policy.version)
            self._accept(policy)
            self._trial = None
            evidence.update(limits=list(limits_hit))
            return ACCEPT, (BETTER,)
        if not known and trial["passes"] >= UNPROVEN_AFTER:
            return self._revert(stages, evidence,UNPROVEN)
        return HOLD, (TRIAL_OPEN,) + ((change.reason,) if change.reason else ())

    def _revert(self, stages: list, evidence: dict, reason: str) -> tuple[str, tuple[str, ...]]:
        stages.append("revert")
        # Anchored on the accepted table itself, which met every bound when it was accepted (the
        # cap is its own distance from the base): it comes back exactly. Anchoring on the trial
        # would first repair a trial beyond the cap toward the base, and the change bound measured
        # from there could clip the way back to a mixture no pass ever validated. The trial was
        # built from this table within the change bound, so the step back is within it too.
        _, limits_hit = self._emit(self._last_accepted, self._last_accepted)
        self._trial = None
        self._cooldown = COOLDOWN_PASSES
        evidence.update(candidate=list(self._last_accepted), limits=list(limits_hit))
        return REVERT, (reason,)

    # ── State ──

    def get_state(self) -> dict:
        """Everything a resume needs, JSON-safe."""
        return copy.deepcopy({
            "schema": self.SCHEMA,
            "base": list(self.base),
            "every": self.every,
            "seed": self.seed,
            "limits": asdict(self.limits),
            "version": self._version,
            "policy": self._policy.to_dict(),
            "accepted": self._accepted,
            "records": self._records,
            "last_flush": self._last_flush,
            "decisions": self._decisions,
            "trial": self._trial,
            "cooldown": self._cooldown,
            "guard": self._guard,
            "guarded_in_row": self._guarded_in_row,
        })

    @classmethod
    def from_state(cls, saved: dict) -> "RadcController":
        """A controller as :meth:`get_state` left it; its table passes the constraints again."""
        if saved.get("schema") != cls.SCHEMA:
            raise ValueError(f"unknown controller state schema {saved.get('schema')!r}; this version reads {cls.SCHEMA}")
        saved = copy.deepcopy(saved)
        self = cls.__new__(cls)
        self.limits = Limits(**saved["limits"])
        self.every = int(saved["every"])
        self.seed = int(saved["seed"])
        self.base = feasible_base(saved["base"], self.limits)
        self._version = int(saved["version"])
        self._accepted = list(saved["accepted"])[-KEEP_ACCEPTED:]
        self._records = list(saved["records"])[-KEEP_RECORDS:]
        self._last_flush = saved.get("last_flush")
        self._decisions = list(saved["decisions"])[-KEEP_DECISIONS:]
        self._trial = saved.get("trial")
        self._cooldown = int(saved["cooldown"])
        self._guard = bool(saved["guard"])
        self._guarded_in_row = int(saved["guarded_in_row"])
        policy = BandPolicy.from_dict(saved["policy"])
        self._emit(policy.probabilities, policy.probabilities, keep_version=policy.version, restoring=True)
        return self
