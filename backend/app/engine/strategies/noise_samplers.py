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
from app.engine.strategies.noise_density import MixedDensity, NoiseDensity, range_masses
from app.engine.strategies.timestep_keys import noise_sampler_setting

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

    def weight_on_cells(self, lo: torch.Tensor, hi: torch.Tensor, where: NoiseRange) -> torch.Tensor | None:
        """The loss weight of each whole step of a discrete clock, whose rounding cell is
        ``[lo, hi)`` (None: unweighted). The step is drawn with the density's mass over its whole
        cell, not with the density at one fraction, so the weight is a ratio of cell masses."""
        return None

    def draw(self, n: int, device: torch.device | str, *, progress: float,
             where: NoiseRange = NoiseRange()) -> NoiseDraw:
        """``n`` draws on ``where``, computed on the CPU (the generator's device) and sent to
        ``device`` as one float32 tensor, without waiting for it."""
        device = torch.device(device)
        u = torch.rand(n, generator=self.generator, dtype=torch.float64)
        with torch.autocast(device_type="cpu", enabled=False):
            fractions, density = self.density(progress).sample(u, where.lo, where.hi)
            weight = self._weight(fractions, where)
        if device.type != "cpu":
            parts = [fractions, density] if weight is None else [fractions, density, weight]
            moved = torch.stack(parts).to(device, non_blocking=True).unbind(0)
            fractions, density = moved[0], moved[1]
            weight = None if weight is None else moved[2]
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
        # The two fixed densities a draw mixes by progress; their CDF tables are built once.
        self._middle = NoiseDensity(pdf / pdf.sum())
        self._uniform = NoiseDensity(torch.ones(TWO_PHASE_CELLS, dtype=torch.float64))
        self._cached: tuple[float, NoiseDensity | MixedDensity] | None = None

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

    def density(self, progress: float) -> NoiseDensity | MixedDensity:
        """``(1 - w) * middle + w * uniform`` at the progress's uniform share ``w``."""
        w = self.uniform_share(float(progress))
        if w <= 0.0:
            return self._middle
        if self._cached is None or self._cached[0] != w:
            self._cached = (w, MixedDensity(self._middle, self._uniform, w))
        return self._cached[1]


class BandTableSampler(NoiseSampler):
    name = "band_table"

    def __init__(self, seed: int, *, band_count: int, table: list[float] | None, floor: float,
                 objective: str) -> None:
        super().__init__(seed)  # objective: the schema's reweighted or fixed_target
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
        self._density: tuple[BandPolicy, NoiseDensity] | None = None  # the active policy's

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
    def latest_policy(self) -> BandPolicy:
        """The policy last set: the pending one, else the active one."""
        return self._active if self._pending is None else self._pending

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
        if self._density is None or self._density[0] != self._active:
            self._density = (self._active, NoiseDensity(torch.tensor(self._active.probabilities, dtype=torch.float64)))
        return self._density[1]

    def _scale(self, where: NoiseRange) -> float:
        """``P(R) / (Q(U) * probability)``: the part of the weight every draw on ``where`` shares."""
        run_lo, run_hi = where.run_range
        target_mass = self._target.mass(run_lo, run_hi)
        if target_mass <= 0.0:
            raise ValueError(f"the band table has no mass in the run's range [{run_lo:g}, {run_hi:g})")
        return self.density(0.0).mass(where.lo, where.hi) / (target_mass * where.probability)

    def _weight(self, fractions: torch.Tensor, where: NoiseRange) -> torch.Tensor | None:
        if self._objective != "fixed_target":
            return None
        # weight = (q[b] / Q(U)) / (probability * p[b] / P(R)): the target's density on the run's
        # range over the density this draw really had (routing chance times the conditional draw).
        scale = self._scale(where)
        device = fractions.device
        band = (fractions.to(torch.float64) * self.band_count).floor().clamp_(0, self.band_count - 1).long()
        q = self._target._tables(device)[1][band]
        p = self.density(0.0)._tables(device)[1][band]
        return (q / p * scale).to(torch.float32)

    def weight_on_cells(self, lo: torch.Tensor, hi: torch.Tensor, where: NoiseRange) -> torch.Tensor | None:
        if self._objective != "fixed_target":
            return None
        # weight = (Q(cell & U) / Q(U)) / (probability * P(cell & R) / P(R)): the masses over the
        # step's whole cell, the target's within the run's range, the draw's within its own.
        scale = self._scale(where)
        run_lo, run_hi = where.run_range
        q = range_masses(self._target, lo.clamp(min=run_lo), hi.clamp(max=run_hi))
        p = range_masses(self.density(0.0), lo.clamp(min=where.lo), hi.clamp(max=where.hi))
        return (q / p.clamp(min=1e-300) * scale).to(torch.float32)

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
    name = noise_sampler_setting(config, "noise_sampler")
    if name == "off":
        return None
    if seed is None:
        seed = int(torch.randint(0, 2**62, (1,)).item())
    if name == "two_phase":
        width = float(noise_sampler_setting(config, "two_phase_middle_width"))
        if not (math.isfinite(width) and width > 0):
            raise ValueError(f"two_phase_middle_width must be positive, not {width}")
        return TwoPhaseSampler(
            seed,
            warm=float(noise_sampler_setting(config, "two_phase_warm_fraction")),
            transition=float(noise_sampler_setting(config, "two_phase_transition_fraction")),
            middle_width=width,
            end_uniform=float(noise_sampler_setting(config, "two_phase_end_uniform")),
        )
    if name == "band_table":
        return BandTableSampler(
            seed, band_count=band_count, table=config.get("band_table"),
            floor=float(noise_sampler_setting(config, "band_table_floor")),
            objective=str(noise_sampler_setting(config, "band_table_objective")),
        )
    raise ValueError(f"unknown noise_sampler {name!r}: off, two_phase or band_table")
