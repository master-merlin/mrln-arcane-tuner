"""
Pipeline Train Mixin — the main training loop with gradient accumulation.
"""

import dataclasses
import os
import random
import time
import uuid
from typing import Any, NamedTuple

import structlog
import torch

from app.engine.core.pipeline.hessian_estimate import estimate_hessian_diagonal
from app.engine.core.pipeline.pipeline_optimization import checkpoint_components
from app.engine.factories.optimizer import OptimizerFactory

logger = structlog.get_logger(__name__)


def _sliding_window_frames(target_frames: int, temporal_downscale: int) -> int:
    """Per-step sliding window length in LATENT frames for a target frame count."""
    from app.engine.components.latents import LatentManager

    return LatentManager.latent_frames(int(target_frames), int(temporal_downscale))


# A new latent shape reuses a kept clock when these many probe timesteps, spread over its domain,
# measure within the tolerance of it (float32 measurements of the same add_noise agree exactly).
_CLOCK_PROBES = 33
_CLOCK_PROBE_TOLERANCE = 1e-6


def _expand_draw(draw, batch_size: int):
    """One draw for a family that takes one timestep per batch, repeated for every item."""
    def grow(t):
        return None if t is None else t.expand(batch_size).contiguous()

    return dataclasses.replace(draw, fractions=grow(draw.fractions), density=grow(draw.density), weight=grow(draw.weight))


class StepTensors(NamedTuple):
    """Every tensor one micro-step builds, in ``forward_loss_step`` order."""

    loss: torch.Tensor
    timesteps: torch.Tensor
    noise: torch.Tensor
    prepared_latents: torch.Tensor
    prepared_noise: torch.Tensor
    noisy_input: torch.Tensor
    pred: Any
    target: Any
    # The opt-in noise sampler's draw behind ``timesteps`` (None when the sampler is off).
    draw: Any = None


class _RegionTimer:
    """Wall-clock + CUDA-event timer for one named per-step region.

    Records host wall time and a CUDA start/end event pair (resolved with a
    single ``synchronize`` at window end) so a region's GPU-busy time and its
    host-side idle (wall - gpu) can be apportioned without kineto/torch.profiler
    (whose stop()/export deadlocks on cu130 + Windows). Accumulates into the
    owner's ``_region_wall`` / ``_region_count`` / ``_region_gpu_events``.
    """

    def __init__(self, owner: "PipelineTrainMixin", name: str) -> None:
        self._owner = owner
        self._name = name
        self._t0 = 0.0
        self._e0 = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        if torch.cuda.is_available():
            self._e0 = torch.cuda.Event(enable_timing=True)
            self._e0.record()
        return self

    def __exit__(self, *exc):
        wall = time.perf_counter() - self._t0
        o = self._owner
        o._region_wall[self._name] = o._region_wall.get(self._name, 0.0) + wall
        o._region_count[self._name] = o._region_count.get(self._name, 0) + 1
        if self._e0 is not None:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            o._region_gpu_events.append((self._name, self._e0, e1))
        return False


class PipelineTrainMixin:
    """Main training loop with gradient accumulation, checkpointing, and sampling."""

    # The first step this start trains: set by a resume from its checkpoint's ``next_step``.
    _resume_next_step: int = 0

    # ── Optional lightweight step profiler (diagnostic; inert unless armed) ──
    #
    # Gated by ``profile_steps`` in the run config. When unset/0 every hook is a
    # no-op and the loop is byte-identical. When > 0 it times the per-step regions
    # ("data_prep" = cached-latent load + H2D + text encode; "forward_loss" = the
    # autocast compute) over ``profile_steps`` steps after a short warmup, using
    # wall-clock + CUDA events (NOT kineto/torch.profiler, which deadlocks on
    # stop()/export with cu130 on Windows). Writes a region breakdown — avg wall
    # vs GPU vs idle — so the per-step GPU-idle is apportioned, then stops.

    def _maybe_init_profiling(self) -> None:
        """Arm the step profiler from config (fully inert when ``profile_steps`` <= 0)."""
        self._profiling_live = False
        self._profiling_active = int(self.config.get("profile_steps", 0) or 0)
        self._region_wall: dict[str, float] = {}
        self._region_count: dict[str, int] = {}
        self._region_gpu_events: list = []  # (name, start_event, end_event)
        if self._profiling_active <= 0:
            return
        self._profiling_warmup = int(self.config.get("profile_warmup", 3) or 0)
        import os

        self._profile_dir = self.config.get("profile_dir") or os.path.join(
            str(self.checkpoint_manager.output_dir), "profile"
        )
        os.makedirs(self._profile_dir, exist_ok=True)
        self.logger.info(
            "profiling_armed",
            active=self._profiling_active,
            warmup=self._profiling_warmup,
            dir=self._profile_dir,
        )

    def _prof_region(self, name: str):
        """A wall+CUDA-event timing span when profiling is live, else a no-op context."""
        if not getattr(self, "_profiling_live", False):
            from contextlib import nullcontext

            return nullcontext()
        return _RegionTimer(self, name)

    def _profiling_maybe_begin(self, step: int) -> None:
        """Go live once the warmup boundary is reached (no-op otherwise)."""
        if (
            getattr(self, "_profiling_active", 0) <= 0
            or getattr(self, "_profiling_live", False)
            or step < self._profiling_warmup
        ):
            return
        self._profiling_live = True
        self.logger.info("profiling_started", at_step=step)

    def _profiling_maybe_end(self, step: int) -> bool:
        """Write the region report once the active window is captured.

        Returns True when profiling just finished so the caller can break the
        training loop (a profile run does not need to train to completion).
        """
        if not getattr(self, "_profiling_live", False):
            return False
        if step + 1 < self._profiling_warmup + self._profiling_active:
            return False
        self._profiling_live = False
        self._write_profile_report(step)
        return True

    def _write_profile_report(self, step: int) -> None:
        import os

        # Resolve per-region GPU time from the recorded CUDA events (single sync).
        region_gpu: dict[str, float] = {}
        if torch.cuda.is_available() and self._region_gpu_events:
            torch.cuda.synchronize()
            for name, e0, e1 in self._region_gpu_events:
                region_gpu[name] = region_gpu.get(name, 0.0) + e0.elapsed_time(e1) / 1000.0

        header = (
            f"# Step profile: {self._profiling_active} steps after "
            f"{self._profiling_warmup} warmup - family={self.__class__.__name__}"
        )
        cols = "# region            avg_wall_ms   avg_gpu_ms   avg_idle_ms   count"
        lines = [header, cols]
        for name in self._region_wall:
            cnt = max(self._region_count.get(name, 1), 1)
            wall_ms = self._region_wall[name] / cnt * 1000.0
            gpu_ms = region_gpu.get(name, 0.0) / cnt * 1000.0
            lines.append(
                f"{name:<18}{wall_ms:>11.1f}{gpu_ms:>13.1f}{wall_ms - gpu_ms:>13.1f}{cnt:>8}"
            )
        body = "\n".join(lines) + "\n"

        path = os.path.join(self._profile_dir, "profile_summary.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        self.logger.info("profiling_report_written", path=path)
        for ln in lines:
            self.logger.info("profile_row", row=ln)
        lw = getattr(self, "_log_writer", None)
        if lw:
            lw.log("Step profile:\n" + body)

    def make_training_noise(self, latents: torch.Tensor) -> torch.Tensor:
        """The training loop's ONE noise draw for a batch of ``latents``, offset included.

        Noise is sampled in SPATIAL space ``[B, C, ...]`` (before any packing): the
        offset must be per-channel in spatial space, not in packed ``[B, L, D]`` space
        where D interleaves 2x2 patch positions and would amplify the offset ~4x.
        The configured ``noise_offset`` is read HERE, the one production read: a
        strength > 0 adds a per-channel ``[B, C, 1, ...]`` gaussian offset scaled by
        it (https://www.crosslabs.org/blog/diffusion-with-offset-noise).
        """
        noise_offset_strength = float(self.config.get("noise_offset", 0.0))
        noise = torch.randn_like(latents)
        if noise_offset_strength > 0:
            noise_offset = noise_offset_strength * torch.randn(
                latents.shape[0],
                latents.shape[1],
                *([1] * (latents.ndim - 2)),
                device=self.device,
                dtype=latents.dtype,
            )
            noise = noise + noise_offset
        return noise

    def _sigma_fraction(self, timesteps: torch.Tensor) -> torch.Tensor:
        """The noise fraction (0 clean, 1 noise) of ``timesteps`` on this family's clock.

        ``t / 1000`` on the shared clock; ``1 - t / scale`` for a family whose ``t`` counts the
        clean fraction, ``scale`` the upper end of its ``validation_timestep_domain`` (1 when it
        declares none); a family whose ``add_noise`` never runs (no domain) answers through its
        own ``noise_fraction`` when it implements one. getattr: a trainer built on this mixin
        alone has none of these attributes.
        """
        t = timesteps.detach().float()
        if getattr(self, "validation_timestep_domain", (0.0, 1000.0)) is None:
            try:
                return self.noise_fraction(t).float()
            except (AttributeError, NotImplementedError):
                pass
        if not getattr(self, "timesteps_count_clean_fraction", False):
            return t / 1000.0
        domain = getattr(self, "validation_timestep_domain", None)
        scale = float(domain[1]) if domain else 1.0
        return 1.0 - t / scale

    def forward_loss_step(
        self,
        latents: torch.Tensor,
        text_emb: Any,
        batch: dict[str, Any],
        grad_accum: int,
    ) -> "StepTensors":
        """One micro-step's compute, from the clean ``latents`` to the scaled loss.

        The training loop's whole noise -> pack -> timestep -> noise-add -> forward
        -> target -> loss sequence through the family hooks, in this order; the loop
        runs it under autocast and the ``forward_loss`` profiler region. Returned
        whole so the loop logs ``timesteps`` and drops every batch-sized tensor.
        """
        noise = self.make_training_noise(latents)

        # Pack/reshape latents AND noise together (family hook).
        # Both must go through the same packing to stay aligned.
        prepared_latents = self.prepare_latents_for_training(latents)
        prepared_noise = self.prepare_noise_for_training(noise)

        # Timesteps: the family hook, or the opt-in noise sampler on the family's measured clock.
        timesteps, draw = self.draw_training_timesteps(prepared_latents.shape[0], latents, prepared_latents)
        if draw is not None:
            batch["noise_draw"] = draw

        # Track sigma distribution (non-fatal diagnostic).
        try:
            tracker = getattr(self, "_sigma_tracker", None)
            if tracker is not None:
                tracker.update(self._sigma_fraction(timesteps), scale=1.0)
        except Exception:  # noqa: BLE001
            pass

        # Add noise (family hook)
        noisy_input = self.add_noise(prepared_latents, prepared_noise, timesteps)

        # Forward pass (family hook)
        pred = self.forward_pass(noisy_input, timesteps, text_emb, batch)

        # Target (family hook)
        target = self.compute_target(prepared_latents, prepared_noise, timesteps)

        # Contrastive guidance (distillation handling): the target becomes u + s*(v - u),
        # u the blank-prompt prediction on this very noisy_input and timesteps. No-op
        # otherwise, and for a step where every item trains at s = 1.
        target = self._contrastive_guidance_target(noisy_input, timesteps, pred, target, batch)

        # Loss — family hook allows full override (e.g. pixel-space
        # families like HiDream-O1 that bypass the latent/noise path
        # and compute their own recipe loss in forward_pass).
        loss = self._compute_step_loss(pred, target, timesteps, batch, grad_accum)
        return StepTensors(
            loss, timesteps, noise, prepared_latents, prepared_noise,
            noisy_input, pred, target, draw,
        )

    # ── Opt-in noise sampler: the shared draw seam ───────────────────────

    def noise_clock_for(self, prepared_latents: torch.Tensor | None):
        """This family's clock for latents shaped like ``prepared_latents``.

        Measured after the noise path is built, and kept until ``_init_noise_path`` builds
        another. A new item shape first measures a few probe timesteps: when they measure as a
        clock already kept does (the shape does not change the fraction, as for most families'
        aspect buckets), that clock serves it; else the full clock is measured. A clock that can't
        be measured, or one on whose reachable range the sampler has no mass, is refused here,
        naming the family and shape."""
        from app.engine.core.pipeline.noise_bands import family_label, measure_fractions
        from app.engine.strategies.noise_clock import NoiseClock

        clocks = self.__dict__.setdefault("_noise_clocks", {})
        key = None if prepared_latents is None else tuple(prepared_latents.shape[1:])
        clock = clocks.get(key)
        if clock is not None:
            return clock
        shape = "none" if prepared_latents is None else list(prepared_latents.shape)
        sampler = self.noise_sampler
        known = {id(c): c for c in clocks.values()}
        clock = None
        if known:
            first = next(iter(known.values()))
            low, high = first.domain
            probes = torch.linspace(low, high, _CLOCK_PROBES, dtype=torch.float32)
            if first.discrete:
                probes = probes.round().to(torch.long)
            measured = measure_fractions(self, probes, prepared_latents)
            clock = next((c for c in known.values()
                          if float((c.fractions_of(probes).double() - measured).abs().max()) <= _CLOCK_PROBE_TOLERANCE),
                         None)
        if clock is None:
            try:
                clock = NoiseClock.measure(self, prepared_latents)
            except ValueError as exc:
                raise ValueError(
                    f"noise_sampler {sampler.name} cannot train the {family_label(self)} family at latent "
                    f"shape {shape}: {exc}"
                ) from exc
        density = sampler.density(self.training_progress())
        self._require_mass(density, *clock.fraction_range, f"the reachable noise range at latent shape {shape}")
        clocks[key] = clock
        return clock

    def _require_mass(self, density, lo: float, hi: float, what: str) -> None:
        """Refuse a range on which the sampler's ``density`` has (next to) no mass."""
        from app.engine.core.pipeline.noise_bands import family_label
        from app.engine.strategies.noise_density import MIN_RANGE_MASS

        mass = density.mass(lo, hi)
        if mass < MIN_RANGE_MASS:
            raise ValueError(
                f"noise_sampler {self.noise_sampler.name} has no mass in {what} [{lo:.4f}, {hi:.4f}) "
                f"of the {family_label(self)} family (mass {mass:.3g})"
            )

    def noise_range_for_batch(self, latents: torch.Tensor | None, clock):
        """Where this batch draws: the clock's reachable range, chosen with probability 1.

        A dual-expert family (one with an ``expert_router``) has its router route the batch on
        the clock (``ExpertRouter.range_for_batch``): it draws in its expert's range, exactly,
        chosen with the router's decision probability; a trained expert's range without mass is
        refused first."""
        from app.engine.core.pipeline.noise_bands import family_label
        from app.engine.strategies.noise_samplers import NoiseRange

        router = getattr(self, "expert_router", None)
        if router is None:
            return NoiseRange(*clock.fraction_range)
        if clock.discrete:
            # The boundary step's rounding cell lies on both sides of the boundary: either expert
            # would train it, and no routing chance is that step's.
            raise ValueError(
                f"noise_sampler {self.noise_sampler.name} cannot route the {family_label(self)} family's "
                "two experts on a clock of whole steps"
            )
        density = self.noise_sampler.density(self.training_progress())
        ranges = router.expert_ranges(clock)
        for expert in router.trained_experts:
            self._require_mass(density, *ranges[expert], f"the {expert} expert's noise range")
        where = NoiseRange(*router.range_for_batch(clock, None if latents is None else latents.shape))
        self.driver.route_for_batch(latents)  # the expert the router just decided
        return where

    def noise_router_kwargs(self) -> dict[str, Any]:
        """What a dual-expert router takes with an opt-in noise sampler on: the sampler's density
        by progress (for its exact ``P(high)``) and the run's progress; nothing when it is off."""
        sampler = getattr(self, "noise_sampler", None)
        if sampler is None:
            return {}
        return {"noise_density": sampler.density, "progress_provider": self.training_progress}

    def draw_training_timesteps(
        self,
        batch_size: int,
        latents: torch.Tensor | None,
        prepared_latents: torch.Tensor | None = None,
    ):
        """``(timesteps, draw)`` for one micro-batch: with the noise sampler off, the family's own
        ``sample_timesteps(batch_size, latents)`` and None, and nothing else; on, the sampler's
        noise fractions mapped to the family's measured clock, and the draw behind them.

        While a Hessian estimate replays the window's last micro-batch, every pass gets that
        micro-batch's own draw again: the sampler's stream and the router stay untouched."""
        sampler = getattr(self, "noise_sampler", None)
        if sampler is None:
            return self.sample_timesteps(batch_size, latents), None
        replay = self.__dict__.get("_noise_replay")
        if replay is not None:
            return replay
        like = prepared_latents if prepared_latents is not None else latents
        clock = self.noise_clock_for(like)
        where = self.noise_range_for_batch(latents, clock)
        one = bool(getattr(self, "one_timestep_per_batch", False))
        device = getattr(self, "device", None) or torch.device("cpu")
        draw = sampler.draw(1 if one else batch_size, device, progress=self.training_progress(), where=where)
        if one:
            draw = _expand_draw(draw, batch_size)
        timesteps = clock.timesteps_for(draw.fractions)
        if clock.discrete and draw.weight is not None:
            # A whole step is drawn with the mass of its whole rounding cell, and weighed by it.
            draw = dataclasses.replace(draw, weight=sampler.weight_on_cells(*clock.cells_of(timesteps), where))
        drawn = (timesteps, draw)
        self._last_noise_draw = drawn
        return drawn

    def noise_sampler_step_log(self) -> dict[str, Any]:
        """The step log's sampler labels, as Python values: none when the sampler is off."""
        sampler = getattr(self, "noise_sampler", None)
        if sampler is None:
            return {}
        out: dict[str, Any] = {"noise_sampler": sampler.name, "noise_sampler_objective": sampler.objective}
        if sampler.policy_version is not None:
            out["noise_policy_version"] = int(sampler.policy_version)
        return out

    def _latch_noise_policy(self, step: int) -> None:
        """After optimizer step ``step``: a policy set during it becomes the next step's."""
        sampler = getattr(self, "noise_sampler", None)
        if sampler is not None:
            sampler.begin_optimizer_step(step + 1)

    def _begin_next_step(self, step: int) -> None:
        """After optimizer step ``step``: latch the noise policy, then let the driver's hook route
        the next step (a dual-expert router reads the policy, so the latch comes first).

        The driver hook is a no-op by default; multi-model families (WAN 2.2 dual-expert MoE)
        advance their router here and set the active expert for the NEXT step (swapping it onto
        the GPU). Wrapped in getattr so this stays safe for any driver/trainer shape."""
        self._latch_noise_policy(step)
        driver = getattr(self, "driver", None)
        if driver is not None and hasattr(driver, "on_optimizer_step"):
            driver.on_optimizer_step(step)

    def _contrastive_guidance_target(
        self,
        noisy_input: torch.Tensor,
        timesteps: torch.Tensor,
        pred: Any,
        target: Any,
        batch: dict[str, Any],
    ) -> Any:
        """The target with contrastive guidance on (``core/contrastive_guidance.py``), else
        ``target`` itself.

        The blank pass is the family's own ``forward_pass`` under no_grad, on the grad
        pass's ``noisy_input`` and ``timesteps`` (so the same sigma and, for a model with
        per-step heads, the same head), with the blank-prompt embedding; the training
        adapter, when one is attached, is on in it as in the grad pass. ``s_eff`` is 1 for
        every item the batch's caption-dropout mask marks. A step where every item trains at
        ``s_eff == 1`` returns ``target`` unchanged and runs no blank pass."""
        resolved = getattr(self, "distillation", None)
        if resolved is None or not resolved.uses_contrastive_guidance:
            return target
        from app.engine.core.contrastive_guidance import guidance_scales, guided_target

        if not (
            isinstance(pred, torch.Tensor)
            and isinstance(target, torch.Tensor)
            and pred.shape == target.shape
        ):
            raise ValueError(
                f"{type(self).__name__}: contrastive guidance needs the prediction and the target "
                f"as tensors of one shape, got {type(pred).__name__} "
                f"{tuple(getattr(pred, 'shape', ()))} and {type(target).__name__} "
                f"{tuple(getattr(target, 'shape', ()))}; set distillation_handling to adapter or none"
            )
        batch_size = target.shape[0]
        sigma = self.noise_fraction(timesteps) if resolved.guidance_schedule == "sigma" else None
        s_eff = guidance_scales(
            resolved.guidance_scale,
            resolved.guidance_schedule,
            batch_size,
            sigma=sigma,
            dropped=batch.get("caption_dropped"),
        )
        if bool((s_eff == 1.0).all()):
            return target
        blank_text = self._blank_text_embeddings(batch_size)
        with torch.no_grad():
            blank = self.forward_pass(noisy_input, timesteps, blank_text, batch)
        if not isinstance(blank, torch.Tensor) or blank.shape != target.shape:
            raise ValueError(
                f"{type(self).__name__}: the blank-prompt prediction has shape "
                f"{tuple(getattr(blank, 'shape', ()))}, the target {tuple(target.shape)}"
            )
        return guided_target(blank, target, s_eff)

    def _blank_text_embeddings(self, batch_size: int) -> Any:
        """The blank prompt's embeddings for a batch of ``batch_size``, through the family's
        own text path, encoded once per job (per batch size) and kept."""
        cache = self.__dict__.setdefault("_contrastive_blank_embeddings", {})
        if batch_size not in cache:
            dtype = getattr(self, "autocast_dtype", None) or torch.float32
            cache[batch_size] = self.encode_text([""] * batch_size, dtype, batch=None)
        return cache[batch_size]

    def _hessian_for_step(
        self,
        step: int,
        latents: torch.Tensor,
        text_emb: Any,
        batch: dict[str, Any],
        grad_accum: int,
    ) -> list[torch.Tensor] | None:
        """The estimate for ``optimizer.step(hessian=...)`` if one is due, else ``None``.

        Only SophiaH carries ``hessian_period``. The estimate is of the window's last
        micro-batch, which the loop still holds. Its passes take gradients directly,
        so the window's ``p.grad`` stays as it is, unscaled or not.
        """
        period = getattr(self.optimizer, "hessian_period", None)
        if not isinstance(period, int) or step % period != 0:
            return None

        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        # A parameter this window didn't reach (a dual-expert family's inactive
        # expert) isn't perturbed, and may not even be on the GPU.
        reached = [p for p in params if p.grad is not None]

        def gradients() -> list[torch.Tensor | None]:
            with torch.autocast("cuda", dtype=self.autocast_dtype, enabled=self.use_amp):
                loss = self.forward_loss_step(latents, text_emb, batch, grad_accum)[0]
            # The loop's loss is divided by grad_accum, and scaled under AMP. The
            # Hessian must not grow or shrink with either.
            factor = float(grad_accum)
            if self.scaler.is_enabled():
                loss = self.scaler.scale(loss)
                factor /= self.scaler.get_scale()
            found = torch.autograd.grad(loss, reached, allow_unused=True)
            return [None if g is None else g * factor for g in found]

        # These passes aren't training steps: the histogram counts only those. Each pass sees
        # the micro-batch's own noise draw again, so +eps and -eps differ only by eps.
        tracker = getattr(self, "_sigma_tracker", None)
        self._sigma_tracker = None
        if getattr(self, "noise_sampler", None) is not None:
            self._noise_replay = self.__dict__.get("_last_noise_draw")
        try:
            with self._prof_region("hessian_estimate"):
                estimate = estimate_hessian_diagonal(
                    reached,
                    gradients,
                    num_samples=self.optimizer.hessian_num_samples,
                    distribution=self.optimizer.hessian_distribution,
                )
        finally:
            self._sigma_tracker = tracker
            self._noise_replay = None

        if estimate is None:
            self.logger.warning("sophiah_hessian_estimate_skipped", step=step)
            return None

        # One entry per parameter; None for one this window didn't reach, whose
        # state waits for its first gradient, on the device it has by then.
        by_param = {id(p): e for p, e in zip(reached, estimate)}
        return [by_param.get(id(p)) for p in params]

    def _enter_validation_split(self) -> None:
        """Narrow the inventory to the training items and record the split."""
        split = getattr(self, "_validation_split", None)
        if split is None:
            return
        from app.engine.components.checkpoints import VALIDATION_SPLIT_NAME
        from app.engine.core.pipeline.validation_split import (
            RESTORE,
            measurement_difference,
            recorded_bands,
            split_file_content,
        )

        content = split_file_content(split, self.config, getattr(getattr(self, "definition", None), "id", None))

        def check(recorded: str, first_sentence: str, otherwise: str) -> None:
            """Refuse a record that measures otherwise than this run, naming what differs."""
            key = measurement_difference(recorded, content)
            if key is None:
                return
            if key == "timestep_bands":
                theirs = recorded_bands(recorded)
                advice = (
                    f"The record has {theirs} noise bands and this run {recorded_bands(content)}: "
                    f"set validation_timestep_bands back to {theirs}, or {otherwise}."
                )
            else:
                advice = f"Restore {RESTORE[key]}, or {otherwise}."
            raise ValueError(f"{first_sentence} It differs in {key}. {advice}")

        # The weights' own record, wherever the run now writes. No file: an older
        # checkpoint, or one from a job without validation. isfile would call a
        # locked file absent, and let the run past.
        resumed_from = self.config.get("resume_from_checkpoint")
        source = saved_record = None
        if resumed_from:
            source = os.path.join(resumed_from, VALIDATION_SPLIT_NAME)
            try:
                with open(source, encoding="utf-8") as saved:
                    saved_record = saved.read()
            except FileNotFoundError:
                pass

        output_dir = self.checkpoint_manager.output_dir
        path = os.path.join(output_dir, VALIDATION_SPLIT_NAME)
        existing_record = None
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as existing:
                existing_record = existing.read()

        # Two records on two band counts: no setting matches both, so advising one
        # would only send the next resume to the other's refusal.
        if saved_record is not None and existing_record is not None:
            saved_bands, existing_bands = recorded_bands(saved_record), recorded_bands(existing_record)
            if saved_bands != existing_bands:
                raise ValueError(
                    f"{source} records {saved_bands} noise bands and {path} {existing_bands}: the "
                    "checkpoint and this output folder differ in timestep_bands, so no "
                    "validation_timestep_bands measures like both. Start without this checkpoint, "
                    "or train under another LoRA name."
                )
        if saved_record is not None:
            check(
                saved_record,
                f"{source} records another split than this run's, on which the "
                "checkpoint's weights were trained, so the numbers couldn't be "
                "compared and images that trained could be measured.",
                "start without this checkpoint",
            )
        if existing_record is not None:
            check(
                existing_record,
                f"{path} records another split, and its numbers couldn't be compared with this run's.",
                "train under another LoRA name",
            )

        os.makedirs(output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as written:
            written.write(content)
        self.checkpoint_manager.validation_split_content = content
        self.inventory = list(split.training_items)

    @property
    def _segment(self) -> str | None:
        """This start's segment id: the last entry of its lineage, set by ``_begin_run_history``;
        None before a start named itself."""
        lineage = getattr(self, "_lineage", None)
        return lineage[-1][0] if lineage else None

    def _start_step(self) -> int:
        """The first step this start trains: the one the resumed checkpoint names, else 0."""
        return self._resume_next_step

    def _begin_run_history(self) -> None:
        """Name this start, and keep in the run's histories only the branch it continues.

        Every start passes here once, after every designed refusal, so a refused start
        trims nothing. The lineage inherited from the resumed checkpoint (none on a
        start without one) decides which lines stay; the rest are set aside beside each
        file. The controller's pending resume event is written after the trim."""
        from app.engine.components import run_history

        inherited: run_history.Lineage = []
        resume_dir = self.config.get("resume_from_checkpoint")
        if resume_dir:
            inherited, problem = run_history.read_lineage(resume_dir)
            if problem:
                self._emit_warning(
                    f"Run history: the checkpoint's lineage can't be read ({problem}); lines this "
                    "training's starts wrote before it are set aside"
                )
        first = self._start_step()
        self._lineage = [*inherited, (run_history.new_segment(), first)]
        self.checkpoint_manager.lineage = self._lineage

        output_dir = self.checkpoint_manager.output_dir
        for name in run_history.HISTORY_FILES:
            trim = run_history.trim_history(os.path.join(output_dir, name), first, inherited)
            if trim.error:
                self._emit_warning(f"Run history: not trimmed, kept as it was: {trim.error}")
                continue
            if trim.unchecked:
                self._emit_warning(
                    f"Run history: {trim.unchecked} lines of {trim.path} were written before histories "
                    "named their start: their ancestry can't be checked"
                )
            if trim.dropped:
                self.logger.info(
                    "run_history_trimmed",
                    path=trim.path,
                    kept=trim.kept,
                    dropped=trim.dropped,
                    set_aside=trim.set_aside,
                )
                log_writer = getattr(self, "_log_writer", None)
                if log_writer is not None:
                    log_writer.log(
                        f"Run history: kept {trim.kept} lines of {trim.path}; {trim.dropped} lines of "
                        f"another branch or a later step set aside in {trim.set_aside}"
                    )

        if getattr(self, "_radc_resume_event", False):
            from app.engine.components.radc_controller.log import append_event

            self._radc_resume_event = False
            # The last trained step, where the history's rule looks for a start's marker
            # (``first - 1``); a checkpoint's label is that step only for a periodic save.
            step = first - 1
            reason = append_event(output_dir, {"event": "resume", "step": step}, segment=self._segment)
            if reason:
                self._radc_job_log(f"RADC controller: the resume at step {step} was not stored: {reason}", warning=True)

    def _maybe_validate(self, step: int, max_steps: int) -> None:
        """Run the held-out pass when one is due; its time isn't step time."""
        split = getattr(self, "_validation_split", None)
        if split is None:
            return
        from app.engine.core.pipeline import validation_pass

        every = int(self.config.get("validation_every_n_steps", 500))
        if not validation_pass.is_due(step, every, max_steps):
            return
        self._emit_status("Validating")
        self.logger_component.pause_step_timer()
        try:
            record = validation_pass.run_validation_pass(self, split, step)
        finally:
            self.logger_component.resume_step_timer()
            self._emit_status("Training")
        if getattr(self, "radc_controller", None) is not None:
            self._radc_after_validation(record)

    # ── The opt-in RADC controller ────────────────────────────────────

    _radc_clock = staticmethod(time.perf_counter)  # the one clock of the observer's wall seconds

    def _radc_after_validation(self, record: dict) -> None:
        """Hands the pass and the training sums since the last one to the controller, then sets its
        table on the sampler, stores the decision and logs it. The table is pending until the
        sampler latches it between optimizer steps; with the controller on, the loop latches after
        the pass of step ``s``, so step ``s + 1`` draws under this decision's table: a trial's
        first step and a revert's first step are the next one. A decision that cannot be stored
        is a warning; the run goes on under the new table."""
        from app.engine.components.radc_controller.log import ADVICE_LINE, append_decision, line_for_job_log

        controller, sampler = self.radc_controller, self.noise_sampler
        decision = controller.on_validation(record, self.radc_observer.flush(), int(record["step"]))
        policy = controller.policy
        if sampler.latest_policy != policy:
            sampler.set_policy(policy)
        reason = append_decision(self.checkpoint_manager.output_dir, decision, policy, segment=self._segment)
        self._radc_job_log(line_for_job_log(decision))
        self.logger.info("radc_controller_decision", step=decision.step, action=decision.action,
                         version=decision.version, reasons=list(decision.reasons))
        if decision.advice:
            self._emit_warning(ADVICE_LINE)
        if reason:
            self._emit_warning(f"RADC controller: the decision at step {decision.step} was not stored: {reason}")

    def _radc_checkpoint_state(self) -> dict | None:
        """What a checkpoint keeps of the controller, or None when it is off."""
        controller = getattr(self, "radc_controller", None)
        if controller is None:
            return None
        return {"controller": controller.get_state(), "observer": self.radc_observer.snapshot()}

    def _iter_training_batches(self, batch_size: int):
        """Infinite bucket-aware batch iterator for the training loop.

        Extracted verbatim from ``train()`` (behaviour-neutral) so the VRAM-safe
        warmup ordering can be unit-tested against a stub ``inventory`` /
        ``config`` — see tests/engine/test_bucket_warmup_order.py.

        Bucket-aware infinite iterator: groups items by target resolution so
        ``torch.stack`` works when ``batch_size > 1``.

        VRAM-safe warmup (default on): training order stays FULLY RANDOM, but
        the FIRST batch of each epoch — and the first batch after each sample —
        is forced to the largest bucket. Rationale: the CUDA caching allocator
        grows its reserved pool in allocation-arrival order; with pure random
        order, small buckets grow it incrementally and a later large bucket
        strands those blocks → ~20-30 GB of order-dependent fragmentation that
        varies run-to-run and can spill past the card (a "freeze"). Reserving
        the largest bucket's peak segment FIRST means every later (smaller)
        step just reuses it, no stranding — so only one warmup step per epoch
        is needed and the rest of the order is untouched. The sampler calls
        empty_cache (to fit the TE/denoise), which releases the pool, so we
        re-warm on the first step after each sample via ``_vram_rewarm_pending``.
        """
        from collections import defaultdict

        vram_safe_order = bool(self.config.get("vram_safe_bucket_order", True))

        def _bucket_key(item: dict) -> tuple[int, int, int]:
            return (
                item["target_w"],
                item["target_h"],
                item.get("target_frames", 1),
            )

        # Items of the single largest bucket (by pixel/voxel count) — the peak.
        _largest_items: list = []
        if self.inventory:
            _bk = defaultdict(list)
            for _it in self.inventory:
                _bk[_bucket_key(_it)].append(_it)
            _largest_key = max(_bk, key=lambda k: k[0] * k[1] * k[2])
            _largest_items = _bk[_largest_key]

        def _warm_batch() -> list:
            """One batch from the largest bucket (reserves the peak segment)."""
            return random.sample(
                _largest_items, min(batch_size, len(_largest_items))
            )

        def _random_batches() -> list[list]:
            """One epoch of batches, fully random. BS>1 groups by bucket so
            collated shapes stay uniform; BS<=1 is a flat shuffle."""
            if batch_size <= 1:
                pool = list(self.inventory)
                random.shuffle(pool)
                return [[it] for it in pool]
            random.shuffle(self.inventory)
            buckets: dict[tuple[int, int, int], list] = defaultdict(list)
            for it in self.inventory:
                buckets[_bucket_key(it)].append(it)
            batches: list[list] = []
            for items in buckets.values():
                for i in range(0, len(items), batch_size):
                    batches.append(items[i : i + batch_size])
            random.shuffle(batches)
            return batches

        if not vram_safe_order:
            while True:
                yield from _random_batches()
        self._vram_rewarm_pending = True  # warm once at the very start
        while True:
            for batch in _random_batches():
                # Warm the largest bucket first at epoch start / after a
                # sample's empty_cache, so the peak segment is reserved
                # before any smaller batch can fragment the pool.
                if getattr(self, "_vram_rewarm_pending", False) and _largest_items:
                    self._vram_rewarm_pending = False
                    yield _warm_batch()
                yield batch
            self._vram_rewarm_pending = True  # re-warm at the next epoch

    async def train(self):
        """Execute the main training loop with gradient accumulation."""
        self.logger.info("starting_training_loop", family=self.__class__.__name__)
        # Surface the active allocator config + VRAM safety valve so a job log
        # makes it obvious whether the anti-fragmentation settings are in effect
        # (they only take effect when the trainer process was launched with them
        # — e.g. after a backend restart for the plugin-injected path).
        if torch.cuda.is_available():
            try:
                self.logger.info(
                    "vram_config",
                    alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "<unset>"),
                    allocator_backend=torch.cuda.get_allocator_backend(),
                )
            except Exception:  # noqa: BLE001
                pass
        self._get_primary_model().train()

        max_steps = int(self.config.get("max_train_steps", 1000))
        self.max_train_steps = max_steps
        batch_size = int(self.config.get("train_batch_size", 1))
        self._enter_validation_split()
        self._begin_run_history()

        # Sigma distribution tracker — accumulates timestep histogram for diagnostics.
        try:
            from app.engine.strategies.sigma_tracker import SigmaTracker
            self._sigma_tracker = SigmaTracker()
        except Exception:  # noqa: BLE001
            self._sigma_tracker = None
        grad_accum = int(self.config.get("gradient_accumulation_steps", 1))

        # Bucket-aware infinite iterator with VRAM-safe warmup ordering.
        # Extracted to ``_iter_training_batches`` (behaviour-neutral) so the
        # ordering is unit-testable — see tests/engine/test_bucket_warmup_order.py.
        data_iter = self._iter_training_batches(batch_size)

        # Virtual epoch tracking
        steps_per_epoch = max(1, len(self.inventory) // batch_size)
        self._steps_per_epoch = steps_per_epoch

        # Signal Manager
        from app.engine.components.signal_manager import TrainingSignalManager

        self.signal_manager = TrainingSignalManager(self.checkpoint_manager.output_dir)
        self.logger_component.signal_manager = self.signal_manager

        # Inject the file-based log writer into the logger component
        _lw = getattr(self, "_log_writer", None)
        if _lw:
            self.logger_component.log_writer = _lw
            # Cascade to the sampler so its progress messages reach the UI
            # via the file-based IPC channel (see
            # docs/superpowers/specs/2026-05-17-ipc-migration-design.md).
            if getattr(self, "sampler", None) is not None:
                self.sampler._log_writer = _lw

        # Write initial training log
        trainable_comps = self._build_trainable_components()
        self.checkpoint_manager._write_training_log(
            step=self.global_step,
            components=trainable_comps,
            optimizer=self.optimizer,
            config=self.config,
            is_final=False,
            elapsed_time=0.0,
            lora_filename="(not yet saved)",
        )

        # ── Create job history record in SQLite ──
        self._job_history_id = self._init_job_history(max_steps, grad_accum)
        self.logger_component._job_id = self._job_history_id

        # ── Log trainable vs total parameter counts ──
        primary = self._get_primary_model()
        trainable_params = sum(
            p.numel() for p in primary.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in primary.parameters())
        self._trainable_params = trainable_params
        self._total_params = total_params
        if _lw:
            _lw.log(
                f"Trainable {trainable_params:,} of {total_params:,} params "
                f"({trainable_params / max(total_params, 1) * 100:.2f}%)"
            )

        is_adaptive = OptimizerFactory.is_adaptive(
            self.config.get("optimizer_type", "AdamW8bit"),
            config=self.config,
        )

        start_step = self._start_step()

        # Step-0 baseline sample: generate a sample BEFORE any training
        # to show the model's starting point.  Controlled by config.
        if (
            self.sampler
            and self.config.get("sample_before_training", True)
            and start_step == 0
        ):
            self.logger.info("generating_step0_baseline_sample")
            self._emit_status("Sampling")
            try:
                self.sampler.generate_samples(step=-1)  # step -1 → displayed as step 0
            except Exception as e:
                self.logger.error("step0_sampling_failed", error=str(e))
                self._emit_warning(f"Step-0 sampling failed: {e}")
            finally:
                self._emit_status("Training")

        # Tell the logger how often we save so it can project save overhead in ETA
        save_every_cfg = int(self.config.get("save_every_n_steps", 0))
        if save_every_cfg > 0:
            self.logger_component._save_every = save_every_cfg

        sps_window: list[float] = []  # Sliding window for Samples/s smoothing
        # Set only by the adaptive rebuild exit below; read after the loop and
        # by run_trainer, which must not write a final LoRA for a run the
        # backend is about to relaunch.
        self._rebuild_exit = False
        # Set only by a soft stop: the run ends unfinished and resumable, and
        # run_trainer tells the backend it stopped rather than finished.
        self._soft_stop_exit = False

        # Snapshot the caching/load peak, then reset CUDA peak stats so the loop
        # below measures the training-phase peak (calibrates the VRAM wall).
        self._begin_training_vram_window()

        # Arm the optional profiler window (no-op unless profile_steps > 0).
        self._maybe_init_profiling()

        # The opt-in RADC controller's observer (None when it is off).
        radc_observer = getattr(self, "radc_observer", None)

        for step in range(start_step, max_steps):
            self.global_step = step

            # Start the profiler once warmup steps have elapsed (no-op otherwise).
            self._profiling_maybe_begin(step)

            # ── Signal check ──
            signal_action = self.signal_manager.handle_signals()
            if signal_action == "soft_stop":
                # ``step`` hasn't run: the checkpoint is labelled with the last step
                # that did, as a periodic save after it would be, and names ``step``
                # as the one its resume trains first. Nothing has run between that
                # step's end and here. A stop before step 0 ran is labelled 0 too.
                completed = max(step - 1, 0)
                self.global_step = completed
                self.logger.info("soft_stop_saving_checkpoint", step=completed, next_step=step)
                self._emit_status("Saving Checkpoint")
                _ctl = getattr(self, "adaptive_controller", None)
                self.checkpoint_manager.save_checkpoint(
                    step=completed,
                    components=checkpoint_components(self),
                    optimizer=self.optimizer,
                    scheduler=self.lr_scheduler,
                    scaler=self.scaler,
                    config=self.config,
                    ema_handler=self.ema_handler,
                    elapsed_time=self.logger_component.get_total_elapsed(),
                    te_cache=self.get_te_cache(),
                    # A soft stop is resumed from like any other checkpoint:
                    # without this the resume re-adopts every module the run
                    # had frozen and starts the narrowing over.
                    adaptive_state=_ctl.get_state() if _ctl is not None else None,
                    optimizer_param_names=getattr(self, "_optimizer_param_names", None),
                    radc_controller_state=self._radc_checkpoint_state(),
                    next_step=step,
                )
                self.logger.info("soft_stop_checkpoint_saved", step=completed)
                self._soft_stop_exit = True
                break

            # ── Gradient accumulation loop ──
            self.optimizer.zero_grad()
            accumulated_loss = 0.0
            grad_norm = torch.tensor(0.0)
            did_backward = 0  # count of micro-steps that actually ran backward()

            for accum_idx in range(grad_accum):
                radc_started = self._radc_clock() if radc_observer is not None else 0.0
                batch_items = next(data_iter)
                # Video families pay a heavy per-clip PyAV decode that a warm
                # latent cache turns into pure waste (the pixels are discarded
                # for the cached latent), starving the GPU. Defer their decode
                # and re-run it only on a cache miss; image/pixel families (incl.
                # the pixel-space ones that read batch["images"] in forward)
                # decode upfront, byte-identical to before.
                defer_decode = bool(getattr(self, "is_video_family", False)) or bool(
                    getattr(self, "is_audio_family", False)
                )
                batch = self._get_batch(batch_items, decode_pixels=not defer_decode)

                # 1. Encode Latents
                #    Profiler region "data_prep": cached-latent disk load + the
                #    host→device copy + text encode — the per-step data cost that
                #    scales with clip size (the suspected video-vs-image util gap).
                with torch.no_grad(), self._prof_region("data_prep"):
                    use_cache = self.config.get("cache_latents", True)
                    # Per-item cache discriminators (e.g. a video clip's trim
                    # window) — present only for video batches. Splat only when
                    # set so pixel-space families whose passthrough overrides
                    # don't accept the kwarg are unaffected, and image batches
                    # keep byte-identical legacy cache paths.
                    extra_keys = batch.get("extra_keys")
                    ek_kwarg = {"extra_keys": extra_keys} if extra_keys else {}
                    latents = None
                    if use_cache:
                        bi0 = batch_items[0] if batch_items else {}
                        if bi0.get("temporal_mode") == "sliding":
                            window_lf = _sliding_window_frames(
                                int(bi0.get("target_frames", 1)),
                                self.latent_manager.temporal_downscale(),
                            )
                            latents = (
                                self.latent_manager.load_cached_latent_windows(
                                    batch["ids"],
                                    batch["cache_dirs"],
                                    source_paths=batch["paths"],
                                    window_frames=window_lf,
                                    device=self.device,
                                    dtype=self.autocast_dtype,
                                    **ek_kwarg,
                                )
                            )
                        else:
                            latents = self.latent_manager.load_cached_latents(
                                batch["ids"],
                                batch["cache_dirs"],
                                source_paths=batch["paths"],
                                device=self.device,
                                dtype=self.autocast_dtype,
                                **ek_kwarg,
                            )
                    if latents is None:
                        # Cache miss — should only happen if pre-cache was
                        # skipped or new items were added mid-run. Decode the
                        # pixels now if we deferred them above (video families),
                        # then encode. Re-decode uses the same variant-selected
                        # paths so the latent it writes is keyed identically.
                        if batch.get("images") is None:
                            batch["images"] = self._decode_batch_images(
                                batch_items, batch["paths"]
                            )
                        self._uncached_encode_count = (
                            getattr(self, "_uncached_encode_count", 0) + 1
                        )
                        self.logger.warning(
                            "latent_cache_miss",
                            step=step,
                            ids=batch["ids"],
                            miss_count=self._uncached_encode_count,
                        )
                        latents = self.latent_manager.encode_and_cache_batch(
                            batch["images"],
                            ids=batch["ids"],
                            cache_dirs=batch["cache_dirs"] if use_cache else None,
                            source_paths=batch["paths"],
                            **ek_kwarg,
                        )
                        # Cache-hit path above already lands on (device, dtype)
                        # in one combined .to() inside the loader; only the
                        # fresh-encode (miss) path still needs it here.
                        latents = latents.to(self.device, dtype=self.autocast_dtype)

                    # ── Flip augmentation (applied on latent tensor) ──
                    if self._aug_h_flip and random.random() < 0.5:
                        latents = torch.flip(latents, dims=[-1])
                    if self._aug_v_flip and random.random() < 0.5:
                        latents = torch.flip(latents, dims=[-2])

                    # ── Clean control latents (paired edit runs) ──
                    # Loaded after the target's flip aug so controls are never
                    # flipped. No-op for non-edit batches; the family forward
                    # consumes batch["control_latents"] when present.
                    self._load_control_latents(batch)

                    # Pre-noise conditioning (e.g. WAN/LTX i2v first-frame latent).
                    self._attach_conditioning(batch, latents)

                    # 2. Encode Text (family hook). Pass the batch so paired-edit
                    # trainers can condition the text encoder on the control image
                    # + key the TE cache by (caption, control). Ignored otherwise.
                    text_emb = self.encode_text(
                        batch["captions"],
                        self.autocast_dtype,
                        batch=batch,
                    )

                # 3. Forward + Loss (under autocast)
                #    Profiler region "forward_loss": the compute (noise/pack/
                #    timestep/forward/loss). Backward + optimizer get their own
                #    regions below so the full step is apportioned.
                with torch.autocast(
                    "cuda", dtype=self.autocast_dtype, enabled=self.use_amp
                ), self._prof_region("forward_loss"):
                    (
                        loss,
                        timesteps,
                        noise,
                        prepared_latents,
                        prepared_noise,
                        noisy_input,
                        pred,
                        target,
                        _noise_draw,
                    ) = self.forward_loss_step(latents, text_emb, batch, grad_accum)

                # 4. Backward
                if torch.isnan(loss) or torch.isinf(loss):
                    self.nan_count = getattr(self, "nan_count", 0) + 1
                    self.logger.warning(
                        "nan_loss_detected", step=step, consecutive_nan=self.nan_count
                    )
                    if self.nan_count >= 10:
                        self.logger.error(
                            "training_aborted_nan",
                            message="10 consecutive NaN losses — aborting training",
                        )
                        raise RuntimeError(
                            "Training aborted: 10 consecutive NaN losses"
                        )
                    continue  # Skip this accum step
                else:
                    self.nan_count = 0
                    accumulated_loss += loss.item() * grad_accum  # Unscale for logging

                    with self._prof_region("backward"):
                        if self.scaler.is_enabled():
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()
                    did_backward += 1
                    if radc_observer is not None:
                        # Only a micro-batch that ran backward is counted.
                        radc_observer.observe(timesteps, prepared_latents, pred, target, loss,
                                              radc_observer.bucket_of(batch_items), self._radc_clock() - radc_started,
                                              loss_scale=grad_accum)

            # 4a. Every micro-step in this accumulation window was NaN/Inf and
            #     skipped: there are no gradients to step on. Stepping anyway
            #     would still shrink weights (AdamW decoupled weight decay),
            #     advance adaptive d-estimates (Prodigy), advance the LR
            #     scheduler, and decay EMA toward unchanged params — all with
            #     zero signal. Zero the (empty) grad buffer for the next
            #     window and skip optimizer/scaler/scheduler/EMA entirely.
            if did_backward == 0:
                self.logger.warning("nan_window_skipped", step=step)
                self.optimizer.zero_grad(set_to_none=True)

                # Observability only — must NOT affect training math (the
                # optimizer/scheduler/EMA skip above is untouched). Before
                # this, the ONLY trace of a fully-skipped window was the
                # structured-logger warning above, which never reaches
                # job_log.jsonl. From the Jobs screen this looked
                # indistinguishable from a hung process: the step counter,
                # loss chart, ETA and log tail all froze at the last good
                # step until nan_count hit 10 and the run aborted (W2.T6
                # review finding). Advance the DB step counter and emit a
                # marker-only step event so the counter/ETA/log tail keep
                # ticking while the loss chart stays honest.
                #
                # loss=None — not the raw NaN and not a fabricated 0.0.
                # Piping the NaN through would be silently sanitized to 0.0
                # by log_step's own NaN-guard, which would read on the
                # chart as "loss dropped to zero": actively misleading for
                # a step where no gradient was ever computed. `loss=None`
                # tells log_step to skip the chart/history/DB-metrics
                # entirely (see its docstring) while still emitting
                # progress/step/ETA telemetry.
                raw_lr = 0.0
                if (
                    hasattr(self.optimizer, "param_groups")
                    and self.optimizer.param_groups
                ):
                    raw_lr = self.optimizer.param_groups[0].get("lr") or 0.0
                self.logger_component.log_step(
                    step,
                    None,
                    float(raw_lr),
                    extra={
                        "nan_window_skipped": True,
                        "nan_count": self.nan_count,
                    },
                )
                self._update_job_progress(step)
                continue

            hessian = self._hessian_for_step(step, latents, text_emb, batch, grad_accum)
            step_kwargs = {} if hessian is None else {"hessian": hessian}

            # 5. Optimizer step (after all accumulation steps)
            #    Profiler region "optimizer": unscale + grad-norm clip + step.
            with self._prof_region("optimizer"):
                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)

                # Compute grad norm for ALL optimizers (monitoring).
                # Only clip for non-adaptive; adaptive optimizers manage their own.
                if is_adaptive:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self._get_primary_model().parameters(),
                        max_norm=float("inf"),
                    )
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self._get_primary_model().parameters(), max_norm=1.0
                    )

                if self.scaler.is_enabled():
                    self.scaler.step(self.optimizer, **step_kwargs)
                    self.scaler.update()
                else:
                    self.optimizer.step(**step_kwargs)

            if self.lr_scheduler:
                self.lr_scheduler.step()

            # 6. EMA step
            if self.ema_handler:
                self.ema_handler.step()

            # 6a. The step log names the policy this step drew under, read before the latch.
            # The latch and the driver's hook (``_begin_next_step``) wait for this step's
            # validation pass when the RADC controller is on, so the table its decision sets is
            # the next step's; otherwise they run here, as they always have.
            noise_step_log = self.noise_sampler_step_log()
            radc_on = getattr(self, "radc_controller", None) is not None
            if not radc_on:
                self._begin_next_step(step)

            # 6a-2. Adaptive layer targeting. Between analysis events this is a
            # single integer compare inside the controller; the hook is skipped
            # entirely when the feature is off, so a feature-off run pays only
            # this getattr. Freeze mode always returns None.
            adaptive_ctl = getattr(self, "adaptive_controller", None)
            adaptive_action = None
            if adaptive_ctl is not None:
                # The rebuild request is ACTED ON further down, after this
                # step's batch tensors are freed: it saves a full checkpoint
                # and must run in the same released-VRAM state as the periodic
                # save, not on top of a live forward/backward's allocations.
                adaptive_action = adaptive_ctl.on_optimizer_step(step)

            # 6b. First completed optimizer step: optimizer states are now
            # allocated and gradients are live — snapshot the resident set so
            # _compute_vram_measured can isolate optimizer + activations.
            if "after_first_step" not in getattr(self, "_vram_snapshots", {}):
                self._snapshot_vram("after_first_step")

            # 7. Logging  — emit rich per-step diagnostics
            extra: dict[str, Any] = {}

            # Grad norm (always available now)
            extra["grad_norm"] = round(float(grad_norm), 6)

            # Learning rate (d_estimate for Prodigy, raw LR otherwise)
            if (
                hasattr(self.optimizer, "param_groups")
                and "d" in self.optimizer.param_groups[0]
            ):
                d_est = float(self.optimizer.param_groups[0]["d"])
                current_lr = d_est * self.optimizer.param_groups[0]["lr"]
                extra["d_estimate"] = round(d_est, 8)
            else:
                raw_lr = self.optimizer.param_groups[0].get("lr")
                if raw_lr is not None:
                    current_lr = float(raw_lr)
                elif is_adaptive:
                    import math

                    t = max(step + 1, 1)
                    current_lr = min(1e-6 * t, 1.0 / math.sqrt(t))
                else:
                    current_lr = 0.0

            # Timestep distribution (populates the previously-dead DB column)
            extra["timestep_mean"] = round(float(timesteps.float().mean()), 3)

            # Epoch progress
            extra["epoch"] = round((step + 1) / self._steps_per_epoch, 2)

            # The opt-in noise sampler, its objective and the policy this step drew under.
            extra.update(noise_step_log)

            # Adaptive layer targeting narrowing curve (spec §6). Rides the
            # SAME payload as loss/lr so the UI can chart the staircase against
            # the loss curve; no keys at all when the feature is off.
            #
            # Gated on the controller rather than relying on the helper's own
            # empty-dict return: the helper lives on the optimization mixin,
            # and this loop must keep running on any trainer composed without
            # it. A controller can only exist when that mixin ran, so the two
            # conditions are equivalent whenever the helper is reachable.
            if adaptive_ctl is not None:
                extra.update(self._adaptive_step_extras())

            # Batch resolution / bucket dims (from last accumulation batch).
            # Read from batch_items[0] — the bucket key the iterator grouped on —
            # which always carries target_w/h/frames (the batch dict drops them
            # at BS=1, which is why this logged as None before).
            _bi = batch_items[0] if batch_items else {}
            _bw = _bi.get("target_w") or batch.get("target_w")
            _bh = _bi.get("target_h") or batch.get("target_h")
            if _bw and _bh:
                _bf = int(_bi.get("target_frames", 1) or 1)
                extra["resolution"] = (
                    f"{_bw}x{_bh}" if _bf <= 1 else f"{_bw}x{_bh}x{_bf}f"
                )

            # NaN event counter (early warning before abort)
            nan_count = getattr(self, "nan_count", 0)
            if nan_count > 0:
                extra["nan_count"] = nan_count

            # GradScaler scale factor (detects skipped steps / instability)
            if self.scaler.is_enabled():
                extra["amp_scale"] = float(self.scaler.get_scale())

            # Throughput: samples per second (SMA smoothed)
            step_time = time.time() - self.logger_component.last_step_time
            if step_time > 0:
                raw_sps = batch_size * grad_accum / max(step_time, 0.001)
                sps_window.append(raw_sps)
                if len(sps_window) > 10:  # 10-step simple moving average
                    sps_window.pop(0)

                extra["samples_per_sec"] = round(sum(sps_window) / len(sps_window), 2)

            # Live VRAM usage
            if torch.cuda.is_available():
                extra["vram_allocated_mb"] = round(
                    torch.cuda.memory_allocated() / 1024**2
                )
                extra["vram_reserved_mb"] = round(
                    torch.cuda.memory_reserved() / 1024**2
                )
                # Intentional lightweight telemetry (one CUDA call/step): cumulative
                # PEAK *allocated* (live tensors) vs the reserved pool. Distinguishes
                # a genuine large working set from caching-allocator fragmentation:
                # if peak_alloc plateaus far below reserved, the gap is fragmentation;
                # if it tracks reserved, the workload truly needs that much. Monotonic
                # (no reset) so it doesn't disturb the end-of-run peak telemetry.
                extra["vram_peak_alloc_mb"] = round(
                    torch.cuda.max_memory_allocated() / 1024**2
                )

            self.logger_component.log_step(
                step,
                accumulated_loss / grad_accum if grad_accum > 1 else accumulated_loss,
                current_lr,
                extra=extra,
            )

            # Persist current step to job_history every step so the UI's
            # "Step X / Y" counter ticks live. Previously this only ran
            # inside the periodic-save block, which meant the DB lagged by
            # up to `save_every_n_steps - 1` steps. The actual write is a
            # single integer update — cheap enough to run every step.
            self._update_job_progress(step)

            # Drop this step's batch-sized GPU tensors before checkpoint save
            # (clones components for the EMA swap) and sampling (its own
            # forward passes) below — both are VRAM-transient hot spots, and
            # `empty_cache()` (called inside sampling) can only reclaim
            # UNREFERENCED blocks. Every name here is unconditionally
            # rebuilt at the top of the next accumulation loop and is not
            # read again past this point in the current step (`batch` and
            # `timesteps` were last read just above, for logging).
            del (
                latents,
                noise,
                prepared_latents,
                prepared_noise,
                noisy_input,
                pred,
                target,
                text_emb,
                batch,
                _noise_draw,
            )

            # 7a. Held-out validation (no-op unless enabled): after the step's
            # tensors are gone, and before a save of this step.
            self._maybe_validate(step, max_steps)
            if radc_on:
                self._begin_next_step(step)

            # 7b. Adaptive rebuild exit (spec §5). The active set has shrunk
            # enough to be worth restarting over: save a full resumable
            # checkpoint, tell the backend where it is, and stop. job_manager
            # relaunches this SAME job with narrowed targeted_layers, and it is
            # that restart — a fresh optimizer over only the kept params — that
            # reclaims the optimizer-state VRAM.
            #
            # Placed before the periodic save so a step that is both writes ONE
            # checkpoint. The narrowing is already applied in place, so a failed
            # save is survivable: the run continues exactly as freeze mode would.
            if adaptive_action == "rebuild_request":
                self._emit_status("Saving Checkpoint")
                self.logger_component.pause_step_timer()
                try:
                    ckpt_dir = self._save_resumable_checkpoint(step)
                    # Emitted only now: the event names the directory the
                    # backend resumes from, which had to exist first. Inside
                    # the try on purpose — if the announcement never reaches
                    # the backend, exiting would end the job with no final
                    # LoRA and nothing to relaunch it.
                    adaptive_ctl.notify_rebuild_checkpoint(os.path.basename(ckpt_dir))
                except Exception as e:  # noqa: BLE001 — never end the run here
                    self.logger.error(
                        "rebuild_handoff_failed", step=step, error=str(e),
                    )
                    self._emit_warning(
                        f"Adaptive rebuild handoff failed at step {step}: {e} "
                        "— training continues without the restart"
                    )
                else:
                    self._record_checkpoint(step, is_final=False)
                    self.logger_component.flush_metrics()
                    self._update_job_progress(step)
                    self._rebuild_exit = True
                finally:
                    # Symmetric with the periodic save: the timer must not keep
                    # counting the save into the next step, and the last status
                    # the UI sees must not be a save that already finished.
                    self.logger_component.resume_step_timer()
                    self._emit_status("Training")
                # The loop leaves after this step's sample and epoch hook (below): the
                # relaunch trains the next step, so what is due at this one is done here.

            # 8. Periodic save (the rebuild exit's checkpoint is this step's one save)
            save_every = int(self.config.get("save_every_n_steps", 0))
            if (
                not self._rebuild_exit
                and save_every > 0 and step > 0 and step % save_every == 0
            ):
                self.logger.info("periodic_checkpoint_saving", step=step)
                self._emit_status("Saving Checkpoint")
                self.logger_component.pause_step_timer()
                self._save_resumable_checkpoint(step)
                self.logger_component.resume_step_timer()
                self.logger.info(
                    "periodic_checkpoint_saved",
                    step=step,
                    save_time=round(self.logger_component._save_times[-1], 2),
                    avg_save_time=round(self.logger_component.avg_save_time, 2),
                )
                # Emit sigma distribution summary alongside the checkpoint log.
                try:
                    if self._sigma_tracker is not None:
                        self.logger.info(
                            "sigma_distribution", **self._sigma_tracker.summary()
                        )
                except Exception:  # noqa: BLE001
                    pass
                # Record checkpoint in DB
                self._record_checkpoint(step, is_final=False)
                # Flush metrics buffer + update progress
                self.logger_component.flush_metrics()
                self._update_job_progress(step)
                self._emit_status("Training")

            # 8b. Sample generation (independent from checkpoint save interval)
            if self.sampler and self.sampler.should_sample(step):
                self.logger.info("sampling_triggered", step=step)
                # Broadcast status via file-based IPC (LogTailer reads job_log.jsonl)
                self._emit_status("Sampling")
                try:
                    self.sampler.generate_samples(step)
                except Exception as e:
                    self.logger.error("sampling_failed", step=step, error=str(e))
                    self._emit_warning(f"Sampling failed at step {step + 1}: {e}")
                finally:
                    self._emit_status("Training")
                    # Sampling ran empty_cache → re-warm the largest bucket on the
                    # next step so random order can't re-fragment the freed pool.
                    self._vram_rewarm_pending = True

            # 9. Virtual epoch boundary
            if step > 0 and step % steps_per_epoch == 0:
                epoch_num = step // steps_per_epoch
                self.on_epoch_end(epoch_num)

            if self._rebuild_exit:
                break

            # 10. Profiler window complete → write report and stop early
            #     (a profile run does not need to train to completion).
            if self._profiling_maybe_end(step):
                self.logger.info("profiling_window_complete_stopping", step=step)
                self._emit_status("Profiling complete")
                return

        # Capture training-phase VRAM peaks NOW — before the final checkpoint
        # save allocates extra memory (EMA copy, safetensors buffers) that would
        # otherwise inflate the measured "training" peak. Ahead of the rebuild
        # exit below on purpose: a rebuilding job is a chain of segments, and
        # measuring only the last (narrowest) one would feed the VRAM estimator
        # a number no full-width segment ever ran at.
        self._capture_training_peaks()
        self._vram_measured = self._compute_vram_measured()

        # ── Rebuild restart: stop here, deliberately unfinished ──
        if getattr(self, "_rebuild_exit", False):
            # No final LoRA, no is_final checkpoint, no completed job record:
            # the backend is about to relaunch this same job from the
            # checkpoint saved above. A "final" artifact would advertise a
            # finished run that is still mid-training. The loss history and this
            # segment's VRAM breakdown ARE written — they belong to the steps
            # that really happened, and _complete_job_history (which normally
            # persists the breakdown) must not run for an unfinished job.
            self.logger_component.save_loss_history(self.checkpoint_manager.output_dir)
            if self._vram_measured:
                self._write_vram_measured(self._vram_measured)
            self.logger.info("rebuild_exit_skipping_final_save", step=self.global_step)
            return

        # ── Soft stop: unfinished, resumable from the checkpoint it saved ──
        # Like the rebuild exit: the steps that ran keep their loss history and
        # VRAM breakdown, but no final LoRA, final checkpoint or completed job
        # record claims a run that stopped early has finished.
        if self._soft_stop_exit:
            self.logger_component.save_loss_history(self.checkpoint_manager.output_dir)
            if self._vram_measured:
                self._write_vram_measured(self._vram_measured)
            self.logger.info("soft_stop_exit_skipping_final_save", step=self.global_step)
            return

        # ── Training complete ──
        self.logger.info("training_finished")

        self.logger_component.save_loss_history(self.checkpoint_manager.output_dir)

        self.logger.info("saving_final_checkpoint")
        self._emit_status("Saving Final Checkpoint")
        self.checkpoint_manager.save_checkpoint(
            step=max_steps,
            components=checkpoint_components(self),
            optimizer=self.optimizer,
            scheduler=self.lr_scheduler,
            scaler=self.scaler,
            config=self.config,
            ema_handler=self.ema_handler,
            is_final=True,
            elapsed_time=self.logger_component.get_total_elapsed(),
            te_cache=self.get_te_cache(),
            cache_manifest=self._build_cache_manifest(),
            adaptive_state=(
                self.adaptive_controller.get_state()
                if getattr(self, "adaptive_controller", None) is not None
                else None
            ),
            optimizer_param_names=getattr(self, "_optimizer_param_names", None),
            radc_controller_state=self._radc_checkpoint_state(),
            # The index after the last one trained. A loop that trained nothing (a
            # resume past a lowered max_train_steps) never moves it back.
            next_step=max(start_step, max_steps),
        )
        self._emit_status("Training")

        # Record final checkpoint + complete job history
        self._record_checkpoint(max_steps, is_final=True)
        self._complete_job_history(max_steps)

        # Final sample — generate unless the last step already produced one
        if self.sampler:
            last_step = max_steps - 1
            already_sampled = self.sampler.should_sample(last_step)
            if already_sampled:
                self.logger.info(
                    "skipping_final_sample_already_generated",
                    step=max_steps,
                )
            else:
                self.logger.info("generating_final_sample", step=max_steps)
                self._emit_status("Sampling")
                try:
                    self.sampler.generate_samples(last_step, final=True)
                except Exception as e:
                    self.logger.error(
                        "final_sampling_failed", step=max_steps, error=str(e)
                    )
                    self._emit_warning(f"Final sampling failed: {e}")
                finally:
                    self._emit_status("Training")

    # ── Checkpoint save (periodic + adaptive rebuild) ─────────────────

    def _save_resumable_checkpoint(self, step: int) -> str:
        """Save a full resumable checkpoint and return its directory.

        The ONE invocation both the periodic ``save_every_n_steps`` save and
        the adaptive rebuild exit go through, so the two can never drift into
        writing different resume state.

        The param-name list is written for EVERY run, feature on or off: a
        rebuild restart resumes from whatever checkpoint is newest, which is
        usually an ordinary periodic one written long before the first rebuild
        was requested. ``adaptive_state`` is ``None`` when the feature is off,
        so a feature-off ``training_state.json`` is unchanged.
        """
        controller = getattr(self, "adaptive_controller", None)
        return self.checkpoint_manager.save_checkpoint(
            step=step,
            components=checkpoint_components(self),
            optimizer=self.optimizer,
            scheduler=self.lr_scheduler,
            scaler=self.scaler,
            config=self.config,
            ema_handler=self.ema_handler,
            elapsed_time=self.logger_component.get_total_elapsed(),
            te_cache=self.get_te_cache(),
            cache_manifest=self._build_cache_manifest(),
            adaptive_state=controller.get_state() if controller is not None else None,
            optimizer_param_names=getattr(self, "_optimizer_param_names", None),
            radc_controller_state=self._radc_checkpoint_state(),
            # Saved after ``step`` trained: the resume trains the one after it.
            next_step=step + 1,
        )

    # ── File-based IPC helpers ────────────────────────────────────────

    def _emit_status(self, label: str) -> None:
        """Emit a status label via the file-based JobLogWriter IPC channel."""
        _lw = getattr(self, "_log_writer", None)
        if _lw:
            _lw.status(label)

    def _emit_warning(self, message: str) -> None:
        """Emit a warning via the file-based JobLogWriter IPC channel."""
        _lw = getattr(self, "_log_writer", None)
        if _lw:
            _lw.warning(message)

    # ── Job History Helpers ──────────────────────────────────────────

    def _init_job_history(self, max_steps: int, grad_accum: int) -> str | None:
        """Create a job_history record at training start."""
        try:
            from app.core.db import DatabaseEngine
            from app.core.db.repositories.job_repo import JobHistoryRepository

            db = DatabaseEngine.get_instance()
            db.initialize()

            config = dict(self.config) if self.config else {}
            job_id = config.get("job_id")
            repo = JobHistoryRepository()

            payload = {
                "status": "running",
                "started_at": time.time(),
                "total_steps": max_steps,
                "output_dir": self.checkpoint_manager.output_dir,
                "network_rank": int(config.get("network_rank", 0)) or None,
                "network_alpha": int(config.get("network_alpha", 0)) or None,
                "optimizer_type": config.get("optimizer_type"),
                "learning_rate": float(config.get("learning_rate", 0)) or None,
                "lr_scheduler": config.get("lr_scheduler"),
                "timestep_sampling": config.get("timestep_sampling"),
                "batch_size": int(config.get("train_batch_size", 1)),
                "grad_accum": grad_accum,
                "quantization": config.get("quantization"),
                "mixed_precision": config.get("mixed_precision"),
                "ema_enabled": bool(config.get("ema", False)),
                "targeted_layers": config.get("targeted_layers"),
            }

            if job_id:
                repo.update_status(job_id, **payload)
            else:
                job_id = str(uuid.uuid4())
                payload["id"] = job_id
                payload["lora_name"] = config.get("lora_name", "")
                payload["definition_id"] = config.get("definition_id", "")
                payload["config"] = config
                payload["created_at"] = time.time()
                payload["datasets_config"] = [
                    {
                        "dataset_name": ds.get("dataset_name", ""),
                        "num_repeats": ds.get("num_repeats", 1),
                        "masking_enabled": ds.get("masking_enabled", False),
                        "caption_dropout": float(ds.get("caption_dropout_rate", 0)),
                    }
                    for ds in config.get("datasets", [])
                ]
                repo.create(payload)

            logger.info("job_history_running", job_id=job_id)
            return job_id
        except Exception as e:
            logger.warning("job_history_init_failed", error=str(e))
            return None

    def _current_lora_artifact(self) -> tuple[str | None, int | None]:
        """(path, size) of the checkpoint manager's last saved LoRA, or
        (None, None) when unknown/unstatable."""
        path = getattr(self.checkpoint_manager, "last_lora_path", None)
        if not path:
            return None, None
        try:
            return path, os.path.getsize(path)
        except OSError:
            return None, None

    def _saved_lora_file(self) -> tuple[str | None, int | None]:
        """(path, size) of a weights file the last save wrote, or (None, None).

        A two-expert saver writes ``{stem}_high_noise`` / ``{stem}_low_noise``
        files, never the unsuffixed name the manager records: the first of
        those that exists is named instead, so the row keeps a real file (and
        its name prefix) for every family.
        """
        path, size = self._current_lora_artifact()
        if path is not None:
            return path, size
        recorded = getattr(self.checkpoint_manager, "last_lora_path", None)
        if not recorded:
            return None, None
        stem, ext = os.path.splitext(str(recorded))
        for expert in ("high_noise", "low_noise"):
            candidate = f"{stem}_{expert}{ext}"
            try:
                return candidate, os.path.getsize(candidate)
            except OSError:
                continue
        return None, None

    def _record_checkpoint(self, step: int, is_final: bool = False) -> None:
        """Record a checkpoint save in the DB."""
        if not getattr(self, "_job_history_id", None):
            return
        try:
            from app.core.db.repositories.checkpoint_repo import CheckpointRepository

            repo = CheckpointRepository()
            lora_path, lora_size = self._saved_lora_file()
            repo.add(
                {
                    "job_id": self._job_history_id,
                    "step": step,
                    "path": self.checkpoint_manager.output_dir,
                    "is_final": is_final,
                    "lora_file": lora_path,
                    "lora_size_bytes": lora_size,
                    "loss_at_step": self.logger_component._loss_history[-1]["loss"]
                    if self.logger_component._loss_history
                    else None,
                    "lr_at_step": self.logger_component._loss_history[-1]["lr"]
                    if self.logger_component._loss_history
                    else None,
                }
            )
        except Exception as e:
            logger.warning("checkpoint_record_failed", step=step, error=str(e))

    def _update_job_progress(self, step: int) -> None:
        """Update job_history with current progress."""
        if not getattr(self, "_job_history_id", None):
            return
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository

            repo = JobHistoryRepository()
            repo.update_progress(self._job_history_id, completed_steps=step + 1)
        except Exception as e:
            logger.warning("job_progress_update_failed", error=str(e))

    def _complete_job_history(self, max_steps: int) -> None:
        """Finalize the job_history record."""
        if not getattr(self, "_job_history_id", None):
            return
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository

            repo = JobHistoryRepository()

            elapsed = self.logger_component.get_total_elapsed()
            history = self.logger_component._loss_history
            losses = [h["loss"] for h in history] if history else []

            # Measured VRAM (captured pre-save) + total on-disk footprint.
            vram_measured = getattr(self, "_vram_measured", None)
            peak_train = getattr(self, "_peak_vram_train_mb", None)
            peak_cache = getattr(self, "_peak_vram_cache_mb", None)
            total_bytes = self._measure_run_disk_bytes()

            # Persist the full per-component breakdown alongside the LoRA, in
            # training_log.json (written during the final save just above). The
            # DB keeps only the compact peak scalars for fast calibration reads.
            if vram_measured:
                self._write_vram_measured(vram_measured)

            final_lora_path, final_lora_size = self._current_lora_artifact()
            artifact_fields = (
                {
                    "final_lora_file": final_lora_path,
                    "final_lora_size_bytes": final_lora_size,
                    # _current_lora_artifact() only returns a path when
                    # os.path.getsize() just succeeded on it, so the file is
                    # confirmed on disk at this exact moment.
                    "lora_on_disk": 1,
                }
                if final_lora_path
                else {}
            )

            repo.complete(
                self._job_history_id,
                completed_steps=max_steps,
                completed_epochs=round(max_steps / self._steps_per_epoch, 2)
                if getattr(self, "_steps_per_epoch", 0)
                else None,
                duration_seconds=elapsed,
                training_seconds=elapsed - self.logger_component._total_save_time,
                avg_loss=sum(losses) / len(losses) if losses else None,
                min_loss=min(losses) if losses else None,
                avg_step_time=elapsed / max_steps if max_steps > 0 else None,
                avg_save_time=self.logger_component.avg_save_time or None,
                peak_vram_train_mb=peak_train,
                peak_vram_cache_mb=peak_cache,
                total_run_bytes=total_bytes,
                **artifact_fields,
            )
            logger.info("job_history_completed", job_id=self._job_history_id)

            # Refresh this definition's estimation coefficients (best-effort).
            try:
                from app.core.stats import definition_stats_service

                definition_stats_service.recompute(
                    self.config.get("definition_id") or None
                )
            except Exception as e:
                logger.warning("definition_stats_recompute_failed", error=str(e))
        except Exception as e:
            logger.warning("job_history_complete_failed", error=str(e))

    # ── Measured VRAM (per-component, for estimation-wall calibration) ──

    def _snapshot_vram(self, label: str) -> None:
        """Record current allocated VRAM (MB) under a lifecycle label."""
        if not torch.cuda.is_available():
            return
        if not hasattr(self, "_vram_snapshots"):
            self._vram_snapshots: dict[str, float] = {}
        try:
            self._vram_snapshots[label] = torch.cuda.memory_allocated() / 1024**2
        except Exception:
            pass

    def _begin_training_vram_window(self) -> None:
        """Snapshot the caching/load peak, then reset CUDA peak stats.

        After this, ``max_memory_*`` reflect only the training phase.
        """
        self._peak_vram_cache_mb = None
        if not torch.cuda.is_available():
            return
        try:
            self._peak_vram_cache_mb = round(torch.cuda.max_memory_reserved() / 1024**2)
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            self._peak_vram_cache_mb = None

    def _capture_training_peaks(self) -> None:
        """Record training-phase peaks (call BEFORE the final save)."""
        self._peak_vram_train_mb = None
        self._peak_vram_train_alloc_mb = None
        if not torch.cuda.is_available():
            return
        try:
            self._peak_vram_train_mb = round(torch.cuda.max_memory_reserved() / 1024**2)
            self._peak_vram_train_alloc_mb = round(
                torch.cuda.max_memory_allocated() / 1024**2
            )
        except Exception:
            pass

    def _compute_vram_measured(self) -> dict | None:
        """Decompose measured GPU memory into Training VRAM Wall components.

        Uses lifecycle snapshots (model load → adapter inject → first optimizer
        step) plus the training-phase allocated/reserved peaks. Components are
        deltas; activations are the spike above the resident set; overhead is
        the allocator/context gap (reserved − allocated). Approximate by design
        — it calibrates the analytic estimate, it is not an accounting ledger.
        """
        snaps = getattr(self, "_vram_snapshots", None)
        peak_reserved = getattr(self, "_peak_vram_train_mb", None)
        peak_alloc = getattr(self, "_peak_vram_train_alloc_mb", None)
        if not snaps or peak_alloc is None:
            return None
        model = snaps.get("model")
        if model is None:
            return None
        resident_adapters = snaps.get("adapters", model)
        after_first = snaps.get("after_first_step")

        model_weights = round(model)
        adapters = round(max(resident_adapters - model, 0))
        # Gradients ≈ trainable params at adapter precision (bf16/fp16 = 2 bytes)
        trainable = getattr(self, "_trainable_params", 0) or 0
        gradients = round(trainable * 2 / 1024**2)
        if after_first is not None:
            optimizer_states = round(
                max(after_first - resident_adapters - gradients, 0)
            )
            resident_set = after_first
        else:
            optimizer_states = 0
            resident_set = resident_adapters + gradients
        activations = round(max(peak_alloc - resident_set, 0))
        overhead = round(max((peak_reserved or peak_alloc) - peak_alloc, 0))

        return {
            "model_weights_mb": model_weights,
            "lora_adapters_mb": adapters,
            "optimizer_states_mb": optimizer_states,
            "gradients_mb": gradients,
            "activations_mb": activations,
            "overhead_mb": overhead,
            "training_peak_mb": peak_reserved or peak_alloc,
            "caching_peak_mb": getattr(self, "_peak_vram_cache_mb", None),
            "peak_allocated_mb": peak_alloc,
        }

    def _write_vram_measured(self, measured: dict) -> None:
        """Merge the measured VRAM breakdown into the run's training_log.json."""
        try:
            import json
            import os

            out_dir = getattr(self.checkpoint_manager, "output_dir", None)
            if not out_dir:
                return
            path = os.path.join(out_dir, "training_log.json")
            data = {}
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            data["vram_measured"] = measured
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            logger.warning("vram_measured_write_failed", error=str(e))

    def _measure_run_disk_bytes(self) -> int | None:
        """Total bytes written under the run's output directory."""
        try:
            import os

            out_dir = getattr(self.checkpoint_manager, "output_dir", None)
            if not out_dir or not os.path.isdir(out_dir):
                return None
            total = 0
            for root, _dirs, files in os.walk(out_dir):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        continue
            return total or None
        except Exception:
            return None
