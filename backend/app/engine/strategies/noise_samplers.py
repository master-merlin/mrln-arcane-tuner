"""The opt-in training noise samplers: a two-phase curriculum and a band table.

Each draws a noise fraction (0 clean, 1 pure noise) from a piecewise-constant density
(``noise_density.NoiseDensity``); the shared pipeline maps it to the family's own timestep
through its measured clock (``noise_clock.NoiseClock``). No family holds any of this.

- ``two_phase``: 1024 cells. Middle-biased (logit-normal of width ``two_phase_middle_width``)
  until ``two_phase_warm_fraction`` of the run, then mixed linearly toward the uniform share
  ``two_phase_end_uniform`` across ``two_phase_transition_fraction``, constant after.
- ``band_table``: one cell per validation band. It draws under its active ``BandPolicy``
  (version 0: the configured ``band_table``, or uniform); a policy set between optimizer steps
  becomes active at the next one. With ``band_table_objective: fixed_target`` each draw carries
  the importance weight that keeps the configured table's objective on the run's range under
  any policy; ``reweighted`` carries none, so the policy changes what training optimizes.

Every draw takes its uniforms from the sampler's own CPU generator, which nothing else uses, so
a seeded run draws the same values and a checkpoint restores the stream. A draw reads no tensor
back to the host: ranges and masses are Python floats.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.noise_density import NoiseDensity
from app.engine.strategies.timestep_keys import NOISE_SAMPLER_SCHEMA_DEFAULTS

TWO_PHASE_CELLS = 1024


@dataclass(frozen=True)
class NoiseRange:
    """Where one batch draws (``[lo, hi)``), the chance the step's routing chose that range
    (1 without routing), and the range the whole run draws in (``lo``/``hi`` when None)."""

    lo: float = 0.0
    hi: float = 1.0
    probability: float = 1.0
    run_lo: float | None = None
    run_hi: float | None = None

    @property
    def run_range(self) -> tuple[float, float]:
        lo = self.lo if self.run_lo is None else self.run_lo
        hi = self.hi if self.run_hi is None else self.run_hi
        return lo, hi


@dataclass(frozen=True)
class NoiseDraw:
    fractions: torch.Tensor
    density: torch.Tensor
    weight: torch.Tensor | None
    sampler: str
    objective: str
    policy_version: int | None


def _setting(config: Mapping[str, Any], key: str) -> Any:
    value = config.get(key)
    return NOISE_SAMPLER_SCHEMA_DEFAULTS[key] if value is None else value


class NoiseSampler:
    name = "noise_sampler"

    def __init__(self, seed: int) -> None:
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.step = 0

    @property
    def objective(self) -> str:
        return "reweighted"

    @property
    def policy_version(self) -> int | None:
        return None

    def settings(self) -> dict[str, Any]:
        raise NotImplementedError

    def density(self, progress: float) -> NoiseDensity:
        raise NotImplementedError

    def _weight(self, fractions: torch.Tensor, where: NoiseRange) -> torch.Tensor | None:
        return None

    def draw(self, n: int, device: torch.device | str, *, progress: float,
             where: NoiseRange = NoiseRange()) -> NoiseDraw:
        device = torch.device(device)
        u = torch.rand(n, generator=self.generator, dtype=torch.float64).to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            fractions, density = self.density(progress).sample(u, where.lo, where.hi)
            weight = self._weight(fractions, where)
        return NoiseDraw(fractions, density, weight, self.name, self.objective, self.policy_version)

    def begin_optimizer_step(self, step: int) -> None:
        self.step = int(step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "sampler": self.name,
            "settings": self.settings(),
            "generator": self.generator.get_state(),
            "step": self.step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("sampler") != self.name or state.get("settings") != self.settings():
            raise ValueError(
                f"the saved noise sampler state is from other settings ({state.get('sampler')}: "
                f"{state.get('settings')}), not {self.name}: {self.settings()}"
            )
        self.generator.set_state(state["generator"])
        self.step = int(state.get("step", 0))


class TwoPhaseSampler(NoiseSampler):
    name = "two_phase"

    def __init__(self, seed: int, *, warm: float, transition: float, middle_width: float,
                 end_uniform: float) -> None:
        super().__init__(seed)
        self.warm = float(warm)
        self.transition = float(transition)
        self.middle_width = float(middle_width)
        self.end_uniform = float(end_uniform)
        centres = (torch.arange(TWO_PHASE_CELLS, dtype=torch.float64) + 0.5) / TWO_PHASE_CELLS
        logit = torch.log(centres / (1 - centres))
        pdf = torch.exp(-0.5 * (logit / self.middle_width) ** 2) / (centres * (1 - centres))
        self._middle = pdf / pdf.sum()
        self._cached: tuple[float, NoiseDensity] | None = None

    def settings(self) -> dict[str, Any]:
        return {
            "two_phase_warm_fraction": self.warm,
            "two_phase_transition_fraction": self.transition,
            "two_phase_middle_width": self.middle_width,
            "two_phase_end_uniform": self.end_uniform,
        }

    def uniform_share(self, progress: float) -> float:
        if progress < self.warm:
            return 0.0
        if self.transition <= 0.0 or progress >= self.warm + self.transition:
            return self.end_uniform
        return self.end_uniform * (progress - self.warm) / self.transition

    def density(self, progress: float) -> NoiseDensity:
        w = self.uniform_share(float(progress))
        if self._cached is None or self._cached[0] != w:
            self._cached = (w, NoiseDensity((1.0 - w) * self._middle + w / TWO_PHASE_CELLS))
        return self._cached[1]


class BandTableSampler(NoiseSampler):
    name = "band_table"

    def __init__(self, seed: int, *, band_count: int, table: list[float] | None, floor: float,
                 objective: str) -> None:
        super().__init__(seed)
        if objective not in ("reweighted", "fixed_target"):
            raise ValueError(f"band_table_objective must be reweighted or fixed_target, not {objective!r}")
        self.band_count = int(band_count)
        self.floor = float(floor)
        self.table = None if not table else [float(v) for v in table]
        self._objective = objective
        target = self.table or [1.0 / self.band_count] * self.band_count
        initial = BandPolicy(0, tuple(target))
        initial.validate(self.band_count, self.floor)
        self._target = NoiseDensity(torch.tensor(target, dtype=torch.float64))
        self._active = initial
        self._pending: BandPolicy | None = None
        self._densities: dict[BandPolicy, NoiseDensity] = {}

    @property
    def objective(self) -> str:
        return self._objective

    @property
    def active_policy(self) -> BandPolicy:
        return self._active

    @property
    def pending_policy(self) -> BandPolicy | None:
        return self._pending

    @property
    def policy_version(self) -> int | None:
        return self._active.version

    def settings(self) -> dict[str, Any]:
        return {
            "band_count": self.band_count,
            "band_table": self.table,
            "band_table_floor": self.floor,
            "band_table_objective": self._objective,
        }

    def set_policy(self, policy: BandPolicy) -> None:
        """Validate ``policy`` now; it becomes active at the next ``begin_optimizer_step``."""
        policy.validate(self.band_count, self.floor)
        self._pending = policy

    def begin_optimizer_step(self, step: int) -> None:
        super().begin_optimizer_step(step)
        if self._pending is not None:
            self._active, self._pending = self._pending, None

    def density(self, progress: float) -> NoiseDensity:
        density = self._densities.get(self._active)
        if density is None:
            density = NoiseDensity(torch.tensor(self._active.probabilities, dtype=torch.float64))
            self._densities = {self._active: density}
        return density

    def target_density(self) -> NoiseDensity:
        return self._target

    def _weight(self, fractions: torch.Tensor, where: NoiseRange) -> torch.Tensor | None:
        if self._objective != "fixed_target":
            return None
        # weight = (q[b] / Q(U)) / (probability * p[b] / P(R)): the target's density on the run's
        # range over the density this draw really had (routing chance times the conditional draw).
        policy = self.density(0.0)
        run_lo, run_hi = where.run_range
        target_mass = self._target.mass(run_lo, run_hi)
        if target_mass <= 0.0:
            raise ValueError(f"the band table has no mass in the run's range [{run_lo:g}, {run_hi:g})")
        scale = policy.mass(where.lo, where.hi) / (target_mass * where.probability)
        device = fractions.device
        band = (fractions.to(torch.float64) * self.band_count).floor().clamp_(0, self.band_count - 1).long()
        q = self._target.cell_mass.to(device)[band]
        p = policy.cell_mass.to(device)[band]
        return (q / p * scale).to(torch.float32)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["active_policy"] = self._active.to_dict()
        state["pending_policy"] = None if self._pending is None else self._pending.to_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        active = BandPolicy.from_dict(state["active_policy"])
        active.validate(self.band_count, self.floor)
        pending = state.get("pending_policy")
        pending_policy = None if pending is None else BandPolicy.from_dict(pending)
        if pending_policy is not None:
            pending_policy.validate(self.band_count, self.floor)
        super().load_state_dict(state)
        self._active, self._pending = active, pending_policy


def make_noise_sampler(config: Mapping[str, Any], *, band_count: int, seed: int | None) -> NoiseSampler | None:
    """The configured sampler, or None for ``noise_sampler: off``.

    Without a seed it takes one draw from the global generator, here, at build."""
    name = _setting(config, "noise_sampler")
    if name == "off":
        return None
    if seed is None:
        seed = int(torch.randint(0, 2**62, (1,)).item())
    if name == "two_phase":
        warm = float(_setting(config, "two_phase_warm_fraction"))
        transition = float(_setting(config, "two_phase_transition_fraction"))
        if warm + transition > 1.0 + 1e-9:
            raise ValueError("two_phase_warm_fraction plus two_phase_transition_fraction must be at most 1")
        width = float(_setting(config, "two_phase_middle_width"))
        if not (math.isfinite(width) and width > 0):
            raise ValueError(f"two_phase_middle_width must be positive, not {width}")
        return TwoPhaseSampler(
            seed, warm=warm, transition=transition, middle_width=width,
            end_uniform=float(_setting(config, "two_phase_end_uniform")),
        )
    if name == "band_table":
        return BandTableSampler(
            seed, band_count=band_count, table=config.get("band_table"),
            floor=float(_setting(config, "band_table_floor")),
            objective=str(_setting(config, "band_table_objective")),
        )
    raise ValueError(f"unknown noise_sampler {name!r}: off, two_phase or band_table")
