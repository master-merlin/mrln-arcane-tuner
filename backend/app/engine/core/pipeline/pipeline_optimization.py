"""
Pipeline Optimization Mixin — PEFT/LoRA, optimizer, LR scheduler, EMA, resume.

Handles Phase B (prepare_for_training) and all optimization-related setup.
"""

import json
import os
from typing import Any

import structlog
import torch

from app.core.naming import model_part_from_definition_id
from app.engine.components.checkpoints import CheckpointManager, _load_pt, _run_seed
from app.engine.core.optimization.optimizer_remap import place_optimizer_state
from app.engine.strategies.ema import EMAHandler
from app.engine.components.latents import LatentManager
from app.engine.factories.optimizer import OptimizerFactory, LRSchedulerFactory
from app.engine.components.training_logger import TrainingLogger
from peft import LoraConfig, get_peft_model

logger = structlog.get_logger(__name__)

# The checkpoint component (and ``.pt`` file) name of the opt-in noise sampler's state.
NOISE_SAMPLER_STATE = "noise_sampler_state"


def noise_sampler_components(trainer: Any) -> dict[str, Any]:
    """``trainer``'s opt-in noise sampler as a checkpoint component; nothing when it has none."""
    sampler = getattr(trainer, "noise_sampler", None)
    return {} if sampler is None else {NOISE_SAMPLER_STATE: sampler}


def checkpoint_components(trainer: Any) -> dict[str, Any]:
    """What every checkpoint saves: the family's trainable components (its
    ``_build_trainable_components``), and the shared state beside them (the opt-in noise
    sampler, written as ``noise_sampler_state.pt``; nothing when it is off), which no family
    override can leave out."""
    return {**trainer._build_trainable_components(), **noise_sampler_components(trainer)}


def _merge_te_caches(
    base: dict[str, dict] | None, overlay: dict[str, dict] | None
) -> dict[str, dict]:
    """Union two TE-cache dicts (``{subcache: {caption: emb}}``); overlay wins.

    Used on resume: ``base`` is the restored checkpoint cache, ``overlay`` is the
    freshly-warmed cache for THIS run (captions + sample prompts + the CFG
    unconditional). Merging overlay-wins means new/changed sample prompts survive
    instead of being clobbered by the checkpoint cache — otherwise sampling hits
    the offloaded text encoder ("caption not pre-cached"). Same-caption entries
    are identical (deterministic TE), so overlay-wins is safe.
    """
    base = base or {}
    overlay = overlay or {}
    merged: dict[str, dict] = {}
    for sub in set(base) | set(overlay):
        merged[sub] = {**(base.get(sub) or {}), **(overlay.get(sub) or {})}
    return merged


class PipelineOptimizationMixin:
    """PEFT, optimizer, gradient checkpointing, EMA, checkpoint resume."""

    # ── Prepare for Training (Phase B — UNet to GPU) ─────────────────────

    async def prepare_for_training(self):
        """Prepare model for training (Phase B).

        Called by ``run_trainer.py`` **after** TE and VAE caching phases
        have completed and those components are offloaded.  This method:

        1. Move primary model (UNet/Transformer) to GPU
        2. Freeze all remaining components
        3. Quantize frozen base model
        4. Enable gradient checkpointing
        5. Apply PEFT / LoRA adapters
        6. Configure optimizer, LR scheduler, GradScaler
        7. EMA
        8. Initialize managers (latent, logger, checkpoint)
        9. Resume from checkpoint
        10. Create sampler
        """
        self.logger.info("preparing_for_training")

        # Reset measured-VRAM snapshots for this run (estimation-wall calibration).
        self._vram_snapshots = {}

        # 1-3. Fuse QKV (FLUX.2), freeze everything, quantize on the CPU
        self._fuse_freeze_and_quantize()

        # 4. Move (now quantized / FP8) primary model to GPU
        self._move_component_to_gpu("unet")

        # Snapshot resident VRAM after the base model lands on GPU but before
        # adapters/optimizer — isolates "model weights" for the measured wall.
        self._snapshot_vram("model")

        # 4. Gradient checkpointing (MUST be before PEFT — PeftModel lacks
        #    gradient_checkpointing_enable; only the raw model exposes it)
        self._configure_gradient_checkpointing()

        # 4b. Grouped-query attention: hand the kernel plain MHA so it does not
        #     fall back to math SDPA (quadratic in image area — see the module).
        self._configure_gqa_attention()

        # 5. PEFT / LoRA (QKV was fused in step 1, so PEFT trains one shared lora_A per fused QKV)
        self._apply_peft()

        # Snapshot after adapters inject — delta vs "model" = LoRA adapter VRAM.
        self._snapshot_vram("adapters")

        # 6. torch.compile (AFTER PEFT so compile sees full Float8Linear + LoRA graph)
        self._compile_if_quantized()

        # 6b. Block swapping (swapped blocks' frozen weights freed between runs)
        self._configure_block_swapping()

        # 6c. Targeted layer training (freeze non-selected layers)
        self._configure_targeted_training()
        # 6d. The training adapter stays frozen whatever the targeting matched.
        self._refreeze_training_adapter()

        # 7. Optimizer, LR scheduler, GradScaler
        max_train_steps = int(self.config.get("max_train_steps", 1000))
        self._configure_optimization(max_train_steps)

        # 7. EMA
        self._configure_ema()

        # 8. Managers
        self._configure_managers(max_train_steps)

        # 9. Resume
        self._resume_if_needed()

        # 9b. Adaptive layer targeting — created LAST of the model-shaping
        #     steps so the controller's universe is the final trainable set
        #     (post-PEFT, post-targeted_layers freeze, post-resume).
        self._configure_adaptive_targeting()

        # 9c. The opt-in RADC controller: after the resume, so it continues the run's tables.
        self._configure_radc_controller()

        # 10. Sampler (for generating sample images during training)
        self.sampler = self._create_sampler()
        if self.sampler:
            self.logger.info("sampling_pipeline_initialized")

    # ── PEFT / LoRA ──────────────────────────────────────────────────────

    def _fuse_freeze_and_quantize(self) -> None:
        """Fuse QKV (FLUX.2), then freeze every component, then quantize the frozen ones.

        Fusion first: it concatenates the Q/K/V weights into a new ``to_qkv`` Linear, and a
        quantized weight cannot be concatenated (torchao's int4, int8 and NVFP4 tensors have no
        ``cat``; a concatenated Float8 tensor does not load into the new layer). Fused first, the
        new layer is a plain Linear that freezing covers and quantizing treats as any other, and the
        cache is keyed on the fused model it is loaded into. Entries written unfused have another
        parameter count and miss.
        """
        self._fuse_qkv_projections()
        self._freeze_all()
        self._quantize_components()

    def _fuse_qkv_projections(self) -> None:
        """Fuse separate Q/K/V projections into single ``to_qkv`` modules.

        Flux2 double-stream blocks have separate ``to_q/k/v`` and
        ``add_q/k/v_proj`` linear layers.  When PEFT wraps them
        independently, each gets its own ``lora_A`` matrix.  At save time,
        merging three independent rank-r LoRAs into one fused QKV requires
        SVD re-decomposition that loses 6-17% of learned information.

        Calling ``fuse_projections()`` before PEFT creates a single
        ``to_qkv`` (and ``to_added_qkv``) linear layer, so PEFT trains
        one shared ``lora_A`` — zero conversion loss at save time.

        Gated per family via ``driver.should_fuse_qkv_projections()`` (default
        ``False``).  Families that target the unfused ``to_q``/``to_k``/``to_v``
        (LTX-2, SDXL, …) must NOT fuse: it would leave their LoRA targets
        matching nothing, and LTX-2's audio↔video cross-modal attentions have
        asymmetric query vs key/value dims (4096 vs 2048) that crash diffusers'
        ``fuse_projections``.  Only FLUX.2 opts in.
        """
        if not self.driver.should_fuse_qkv_projections():
            self.logger.debug("qkv_fusion_skipped", reason="family_opts_out")
            return

        model = self._get_primary_model()

        fused_count = 0
        for module in model.modules():
            if hasattr(module, 'fuse_projections') and hasattr(module, '_supports_qkv_fusion'):
                if module._supports_qkv_fusion and not getattr(module, 'fused_projections', False):
                    module.fuse_projections()
                    fused_count += 1

        if fused_count > 0:
            self.logger.info("qkv_projections_fused", count=fused_count)

    def _apply_peft(self) -> None:
        """Apply PEFT/LoRA to primary model and optionally text encoders."""
        # Lazily: it imports optimum-quanto, whose import loads diffusers' model modules, and the
        # registry import must not (test_qwen_image2_vendor's registry-import guard).
        from app.engine.factories.quantizers import trainable_backward

        self.logger.info("initializing_peft")

        model = self._get_primary_model()
        rank = int(self.config.get("network_rank", 16))
        alpha = float(self.config.get("network_alpha", rank))

        # Primary model LoRA
        targets = self.get_lora_targets()
        exclude = self.get_lora_exclude_modules()
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=targets,
            exclude_modules=exclude,
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        trainable_backward.plain_conv_adapters(model)  # a quanto conv's adapters as plain convs
        self._attach_training_adapter(model)
        self._update_primary_model(model)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        self.logger.info(
            "lora_applied", trainable_params=trainable, total_params=total,
            rank=rank, alpha=alpha, targets=len(targets),
        )

        # Text encoder LoRA (if requested)
        if self.config.get("train_text_encoder", False):
            te_targets = self.get_te_lora_targets()
            if te_targets:
                te_dict = self._get_text_encoders()
                for name, te in te_dict.items():
                    te_lora = LoraConfig(
                        r=rank, lora_alpha=alpha,
                        target_modules=te_targets,
                        lora_dropout=0.0, bias="none",
                    )
                    wrapped_te = get_peft_model(te, te_lora)
                    trainable_backward.plain_conv_adapters(wrapped_te)
                    self.components[name] = wrapped_te
                    setattr(self, name, wrapped_te)
                    self.logger.info("lora_te_applied", name=name, targets=len(te_targets))

    def _attach_training_adapter(self, model: torch.nn.Module) -> None:
        """Attach the training adapter ``setup()`` verified (distillation handling ``adapter`` or
        ``both``) as a second, frozen PEFT adapter beside the user's LoRA. No-op otherwise."""
        path = getattr(self, "_training_adapter_path", None)
        if not path:
            return
        from app.engine.core import training_adapter
        from app.engine.factories.quantizers import trainable_backward

        pairs = training_adapter.load_pairs(path, self._training_adapter_key_map)
        modules = training_adapter.attach(model, pairs)
        trainable_backward.plain_conv_adapters(model)  # fresh convs are trainable: refreeze below
        frozen = training_adapter.freeze(model)
        self.logger.info("training_adapter_applied", path=path, modules=modules, frozen_params=frozen)

    def _refreeze_training_adapter(self) -> None:
        """Targeted training sets ``requires_grad`` on every LoRA parameter it matches; the
        training adapter's are frozen again before the optimizer collects its parameters."""
        from app.engine.core import training_adapter

        model = self._get_primary_model()
        if training_adapter.has_training_adapter(model):
            training_adapter.freeze(model)

    # ── Gradient Checkpointing ───────────────────────────────────────────

    def _configure_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing if configured."""
        if not self.config.get("gradient_checkpointing", False):
            return
        self.logger.info("enabling_gradient_checkpointing")
        model = self._get_primary_model()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        elif hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing()

        if self.config.get("train_text_encoder", False):
            for te in self._get_text_encoders().values():
                if hasattr(te, "gradient_checkpointing_enable"):
                    te.gradient_checkpointing_enable()

    # ── Grouped-Query Attention ────────────────────────────────────────────

    def _configure_gqa_attention(self) -> None:
        """Keep GQA families off SDPA's math backend.

        Opt-out only (``gqa_expand_kv: false``): the default has to be on,
        because the failure it prevents is silent — no warning, just a run that
        is slower and needs several times the VRAM. See ``gqa_attention`` for
        the measurement and the mechanism.
        """
        if not self.config.get("gqa_expand_kv", True):
            return
        from app.engine.core.optimization.gqa_attention import install_gqa_expansion

        install_gqa_expansion(self._get_primary_model(), self.logger)

    # ── torch.compile for Float8 Training ──────────────────────────────────

    def _compile_if_quantized(self) -> None:
        """torch.compile the primary model when FP8 training mode is active.

        On Blackwell GPUs, ``_quantize_fp8`` replaces ``nn.Linear`` with
        ``Float8Linear`` and sets ``_fp8_training_mode = True``.
        ``torch.compile`` is required to fuse the scaling + cast + GEMM
        into efficient kernels — without it, the dynamic scaling overhead
        negates the FP8 speedup.

        Uses ``mode="default"`` (not ``reduce-overhead``) to avoid CUDA
        graph issues with variable input shapes during sampling.

        On non-Blackwell GPUs, weight-only FP8 is used instead and
        compile is skipped (no benefit for dequant-only path).

        Must be called **after** PEFT wrapping so compile sees the full
        Float8Linear + LoRA graph.
        """
        model = self._get_primary_model()
        if model is None:
            return

        # Check if the Blackwell FP8 training path was used
        # (flag set by _quantize_fp8 in quantization.py).
        # After PEFT wrapping, the flag lives on the inner model:
        # PeftModel → base_model → model.  Walk through wrappers.
        fp8_training = getattr(model, "_fp8_training_mode", False)
        if not fp8_training:
            inner = getattr(model, "base_model", None)
            if inner is not None:
                inner = getattr(inner, "model", inner)
                fp8_training = getattr(inner, "_fp8_training_mode", False)
        if not fp8_training:
            return

        self.logger.info("compiling_fp8_training_model")
        try:
            compiled = torch.compile(model, mode="default")
            self._update_primary_model(compiled)
            self.logger.info("model_compiled", mode="default")
        except Exception as e:
            self.logger.warning(
                "compile_failed_continuing_eager",
                error=str(e),
                hint="Training will proceed without compile — FP8 may be slower.",
            )

    # ── Block Swapping ───────────────────────────────────────────────────

    def _configure_block_swapping(self) -> None:
        """Apply block swapping if configured: swapped blocks' frozen weights are freed between runs.

        Uses ``driver.get_block_topology()`` to resolve block groups,
        then applies ``BlockSwappingManager`` to the configured number
        of blocks per group.

        Config keys (per block group name):
            ``blocks_to_swap.<group_name>`` — integer count of blocks to
            swap for that group (default 0 = no swap).
        """
        topology = self.driver.get_block_topology()
        if not topology:
            return

        swap_config = self.config.get("block_swap_config", {})
        if not swap_config:
            return

        from app.engine.core.optimization.block_swapping import BlockSwappingManager

        model = self._get_primary_model()
        if model is None:
            return

        for group in topology:
            pct = int(swap_config.get(group["name"], 0))
            if pct <= 0:
                continue

            # attr_path may be DOTTED (a nested group such as
            # token_refiner.refiner_blocks); a requested group that does not
            # resolve is said out loud, never skipped in silence.
            attr = model
            for part in str(group["attr_path"]).split("."):
                attr = getattr(attr, part, None)
                if attr is None:
                    break
            if attr is None:
                self.logger.warning(
                    "block_swap_group_unresolved",
                    group=group["name"],
                    attr_path=group["attr_path"],
                    pct=pct,
                )
                continue

            total_blocks = len(list(attr))
            count = round(total_blocks * pct / 100)
            if count <= 0:
                continue

            # Swap the first N blocks (deepest blocks first = most savings)
            blocks_to_swap = list(attr)[:count]
            # root: a weight tied to a module outside the swapped blocks is never freed.
            manager = BlockSwappingManager(blocks_to_swap, device=self.device, root=model)
            manager.apply()

            # Store manager for cleanup on end
            if not hasattr(self, "_block_swap_managers"):
                self._block_swap_managers = []
            self._block_swap_managers.append(manager)

            self.logger.info(
                "block_swapping_configured",
                group=group["name"],
                pct=pct,
                swapped=count,
                total=total_blocks,
                # A log line never ends a run: the blocks above are already swapped.
                approx_vram_saved_mb=count * int(group.get("approx_vram_mb") or 0),
            )

    # ── Targeted Layer Training ──────────────────────────────────────────

    def _configure_targeted_training(self) -> None:
        """Apply selective layer freezing if configured.

        Config keys:
            ``targeted_layers`` — list of regex patterns.  Only parameters
            matching at least one pattern remain trainable.
        """
        patterns = self.config.get("targeted_layers", [])
        if not patterns:
            return

        from app.engine.core.optimization.targeted_training import TargetedLayerManager

        model = self._get_primary_model()
        if model is None:
            return

        manager = TargetedLayerManager(patterns)
        manager.apply(model)

    # ── Adaptive Layer Targeting ─────────────────────────────────────────

    def _configure_adaptive_targeting(self) -> None:
        """Create the :class:`AdaptiveTargetingController` when enabled (spec §5).

        Ordering is the contract, not a preference: this must run AFTER PEFT,
        after the manual ``targeted_layers`` freeze and after resume, so the
        controller's universe is exactly the adapter set that is still
        trainable when the loop starts. Built any earlier it would adopt
        modules the user turned off and could hand them back on a rebuild.

        Setup never kills the run (spec §7): a malformed sub-config, a model
        carrying no readable LoRA adapters, or a missing job log writer
        disables the feature with a surfaced warning and training proceeds
        exactly as it would with the feature off. This is an optional
        optimization and must never be the thing that ends a multi-hour job.
        """
        self.adaptive_controller = None
        self._adaptive_total_emitted = False
        if not self.config.get("adaptive_targeting", False):
            return

        # Same defensive read as the rest of the pipeline: the writer is
        # injected by run_trainer and is absent in non-job contexts.
        log_writer = getattr(self, "_log_writer", None)
        try:
            if log_writer is None:
                # The job log is the controller's ONLY channel for its freeze
                # decisions AND its own failures. Without one it would narrow
                # the trainable set invisibly, so refuse rather than steer the
                # run blind.
                raise RuntimeError("trainer has no job log writer")

            from app.engine.components.adaptive_targeting import (
                AdaptiveTargetingController,
            )
            from app.engine.models.adaptive import AdaptiveTargetingConfig

            at_config = AdaptiveTargetingConfig.model_validate(
                self.config.get("adaptive_targeting_config") or {}
            )
            # A resume may have made the other expert active; the controller stays
            # on the one this process built, as it does on an uninterrupted run.
            startup_model = getattr(self, "_primary_before_resume", None)
            controller = AdaptiveTargetingController(
                model=self._get_primary_model() if startup_model is None else startup_model,
                config=at_config,
                total_steps=int(self.config.get("max_train_steps", 1000)),
                log_writer=log_writer,
                output_dir=self.checkpoint_manager.output_dir,
            )
            # The controller switches ITSELF off (with its own surfaced
            # warning) when it finds nothing to manage. Dropping the reference
            # here is what makes the per-step hook and the metric helper cost
            # literally nothing for the rest of the run.
            if not controller.enabled:
                return
            self._restore_adaptive_state(controller)
            self.adaptive_controller = controller
            self.logger.info(
                "adaptive_targeting_enabled",
                modules=controller.total_count,
                interval_steps=at_config.interval_steps,
                action=at_config.action,
                reactivation=at_config.reactivation,
            )
        except Exception as exc:  # noqa: BLE001 — surface it, never kill the run
            self.logger.warning("adaptive_targeting_setup_failed", error=str(exc))
            if log_writer is not None:
                log_writer.warning(f"adaptive_targeting disabled — setup failed: {exc}")
            self.adaptive_controller = None

    def _restore_adaptive_state(self, controller) -> None:
        """Re-adopt the controller state persisted in the resumed checkpoint.

        Done HERE and nowhere else: ``_resume_if_needed`` runs before the
        controller exists, so this is the only point where both the checkpoint
        and a live controller are available. Without it every resume — and
        every rebuild restart — silently starts from a wide-open module set and
        an empty heat map, discarding the run's narrowing.

        A missing or unreadable section is not fatal: the run continues with a
        fresh controller, which is the pre-feature behaviour, but says so.
        """
        resume_dir = self.config.get("resume_from_checkpoint")
        if not resume_dir:
            return
        state_path = os.path.join(resume_dir, "training_state.json")
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                saved = json.load(f).get("adaptive_targeting")
        except (OSError, ValueError) as e:
            self.logger.warning(
                "adaptive_state_restore_failed", path=state_path, error=str(e),
            )
            return
        if not saved:
            return
        # The last trained step, so a next_event that predates it cannot fire an
        # analysis event on a one-step measurement window, and the events up to it
        # stay. Not the checkpoint's label: a final save past a lowered end has a smaller one.
        controller.restore_state(saved, current_step=max(self._start_step() - 1, 0))
        self.logger.info(
            "adaptive_state_restored",
            active=controller.active_count,
            total=controller.total_count,
            rebuild_count=controller.rebuild_count,
        )

    # ── The opt-in RADC controller ───────────────────────────────────────

    def _configure_radc_controller(self) -> None:
        """Build the band observer and the RADC controller when ``radc_controller_enabled``.

        Off, nothing is built and nothing is read. On, the run needs validation with 2 or more
        noise draws and the band-table noise sampler, and refuses to start without them, naming
        the setting. The
        base is the table the sampler starts with; the floor is the larger of the controller's
        exploration floor and the sampler's ``band_table_floor``. A resume continues the saved
        controller (:meth:`_restore_radc_controller`), and the controller's table is on the
        sampler before the first step."""
        self.radc_observer = None
        self.radc_controller = None
        if not self.config.get("radc_controller_enabled", False):
            return
        from app.engine.components.radc_controller.constraints import Limits
        from app.engine.components.radc_controller.controller import RadcController
        from app.engine.components.radc_controller.observer import BandObserver
        from app.engine.components.radc_controller.requirements import config_refusal

        refusal = config_refusal(self.config)
        if refusal is not None:
            raise ValueError(refusal)
        sampler = self.noise_sampler
        bands = sampler.band_count
        base = sampler.table or [1.0 / bands] * bands
        every = int(self.config.get("validation_every_n_steps", 500))
        device = getattr(self, "device", None) or torch.device("cpu")
        self.radc_observer = BandObserver(self, bands, device)
        self.radc_controller = RadcController(base, every, _run_seed(self.config) or 0,
                                              Limits(sampler_floor=sampler.floor))
        self._restore_radc_controller()
        if sampler.latest_policy != self.radc_controller.policy:
            # Before the first step, so the first draws are already under it.
            sampler.set_policy(self.radc_controller.policy)
            sampler.begin_optimizer_step(sampler.step)
        self.logger.info("radc_controller_enabled", bands=bands, version=self.radc_controller.policy.version)

    def _radc_job_log(self, message: str, *, warning: bool = False) -> None:
        if warning:
            self._emit_warning(message)
            return
        log_writer = getattr(self, "_log_writer", None)
        if log_writer is not None:
            log_writer.log(message)

    def _restore_radc_controller(self) -> None:
        """Continue the controller saved in the resumed checkpoint.

        The sampler's own saved state is what the draws use. Both saved: they must agree on the
        table, else the resume stops naming both versions. Only the controller's: its table goes
        onto the sampler (through the constraints, as every table does). Only the sampler's, or
        a section that is missing or of another schema or other settings: a fresh controller
        starts from the sampler's table, and the job log says so."""
        resume_dir = self.config.get("resume_from_checkpoint")
        if not resume_dir:
            return
        from app.engine.components.radc_controller.controller import RadcController
        from app.engine.components.radc_controller.observer import BandObserver

        sampler = self.noise_sampler
        sampler_restored = bool(getattr(self, "_noise_sampler_restored", False))
        fresh = self.radc_controller
        state_path = os.path.join(resume_dir, "training_state.json")
        saved, why, warn = None, "has no RADC controller state", False
        try:
            with open(state_path, encoding="utf-8") as f:
                saved = json.load(f).get("radc_controller")
        except (OSError, ValueError) as e:
            why, warn = f"cannot be read ({e})", True
        controller = observer = None
        if saved:
            try:
                controller = RadcController.from_state(saved["controller"])
                if controller.base != fresh.base or controller.limits != fresh.limits:
                    controller, why, warn = None, "has RADC controller state from other band table settings", True
                elif controller.every != fresh.every or controller.seed != fresh.seed:
                    # Its stale-pass check and its resampling stand on the interval and seed it
                    # was saved with: continuing under others would judge passes it never saw.
                    controller, why, warn = None, (
                        f"has RADC controller state from other validation settings (every "
                        f"{controller.every} steps, seed {controller.seed}; this run: every {fresh.every} "
                        f"steps, seed {fresh.seed})"
                    ), True
                elif saved.get("observer"):
                    # Into a scratch observer, so a bad section leaves the run's own sums empty.
                    live = self.radc_observer
                    observer = BandObserver(live.family, live.band_count, live.device, live.max_buckets)
                    observer.restore(saved["observer"])
            except (KeyError, TypeError, ValueError, IndexError, RuntimeError) as e:
                controller, why, warn = None, f"has RADC controller state this version cannot read ({e})", True
        if controller is None:
            start = ""
            if sampler_restored:
                fresh.adopt(sampler.latest_policy)
                start = f" from the noise sampler's table v{fresh.policy.version}"
            if warn:
                self.logger.warning("radc_controller_state_not_restored", path=state_path, reason=why)
            self._radc_job_log(f"RADC controller: the checkpoint {why} ({state_path}); a fresh controller "
                               f"starts{start}", warning=warn)
            return
        theirs = sampler.latest_policy
        if sampler_restored and theirs != controller.policy:
            raise ValueError(
                f"the checkpoint's RADC controller is at band table v{controller.policy.version} and its "
                f"noise sampler at band table v{theirs.version}, and the two tables differ; they must agree "
                "to resume. Resume from another checkpoint, or start without radc_controller_enabled"
            )
        self.radc_controller = controller
        if observer is not None:
            self.radc_observer = observer
        step = self._start_step() - 1  # the last trained step
        # Written by the start, after it trims the log to this branch: written now, the trim
        # would judge it, and a start refused before training would leave it behind.
        self._radc_resume_event = True
        self.logger.info("radc_controller_restored", step=step, version=controller.policy.version)

    def _adaptive_step_extras(self) -> dict[str, int]:
        """Adaptive counters for the per-step log payload (spec §6).

        Counter reads only — the measurement happens at analysis events, never
        here. Returns an EMPTY dict when the feature is off so a feature-off
        run's step payload stays byte-identical to what it was before this
        feature existed.
        """
        controller = getattr(self, "adaptive_controller", None)
        if controller is None:
            return {}
        extras = {
            "adaptive_active": controller.active_count,
            "adaptive_hot": controller.hot_count,
        }
        if not getattr(self, "_adaptive_total_emitted", False):
            # Once per PROCESS: the denominator cannot change while the process
            # lives, so repeating it every step is pure payload weight. No
            # consumer reads it today — the chart plots the active/hot counts
            # and the layer totals the UI shows come from the `adapt` events,
            # which carry their own total_count. This is a diagnostic in the
            # raw step log; anything that starts scaling on it must handle its
            # absence on every step but the first of each process.
            extras["adaptive_total"] = controller.total_count
            self._adaptive_total_emitted = True
        return extras

    # ── Optimizer + Scheduler + Scaler ───────────────────────────────────

    def _configure_optimization(self, max_train_steps: int) -> None:
        """Set up optimizer, LR scheduler, and GradScaler."""
        lr = float(self.config.get("learning_rate", 1e-4))

        # Adaptive batch-size LR scaling (Goyal et al. 2017)
        scale_mode = self.config.get("lr_scale_mode", "none")
        if scale_mode != "none":
            batch_size = int(self.config.get("train_batch_size", 1))
            grad_accum = int(self.config.get("gradient_accumulation_steps", 1))
            effective_bs = batch_size * grad_accum
            if effective_bs > 1:
                if scale_mode == "batch":
                    lr = lr * effective_bs
                elif scale_mode == "sqrt":
                    import math
                    lr = lr * math.sqrt(effective_bs)
                self.logger.info(
                    "lr_scaled", mode=scale_mode,
                    effective_batch_size=effective_bs,
                    base_lr=float(self.config.get("learning_rate", 1e-4)),
                    scaled_lr=lr,
                )

        optimizer_type = self.config.get("optimizer_type", "AdamW8bit")
        weight_decay = float(self.config.get("weight_decay", 0.01))
        betas = (
            float(self.config.get("beta1", 0.9)),
            float(self.config.get("beta2", 0.999)),
        )

        # Collect trainable params
        params = [p for p in self._get_primary_model().parameters() if p.requires_grad]
        if self.config.get("train_text_encoder", False):
            for te in self._get_text_encoders().values():
                params += [p for p in te.parameters() if p.requires_grad]

        # Ordered names for exactly those param objects, in the order the
        # optimizer receives them — see _name_optimizer_params.
        self._optimizer_param_names = self._name_optimizer_params(params)

        self.optimizer = OptimizerFactory.create(
            optimizer_type, params, lr, weight_decay,
            betas=betas,
            config=self.config,
        )

        # LR Scheduler (skip for adaptive)
        is_adaptive = OptimizerFactory.is_adaptive(optimizer_type, config=self.config)
        if is_adaptive:
            self.lr_scheduler = None
            self.logger.info("scheduler_skipped_adaptive_optimizer", optimizer=optimizer_type)
        else:
            warmup = int(self.config.get("lr_warmup_steps", 0))
            sched_type = self.config.get("lr_scheduler", "constant")
            self.lr_scheduler = LRSchedulerFactory.create(
                sched_type, self.optimizer, warmup, max_train_steps
            )

        # GradScaler — use driver precision spec
        mixed_prec = self.config.get("mixed_precision", "fp16")
        prec = self.driver.get_precision_spec(
            mixed_prec, is_adaptive_optimizer=is_adaptive,
        )

        self.autocast_dtype = prec.autocast_dtype
        self.use_amp = prec.use_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=prec.grad_scaler_enabled)

        self.logger.info(
            "precision_configured",
            mixed_precision=mixed_prec,
            autocast_dtype=str(self.autocast_dtype),
            scaler_enabled=self.scaler.is_enabled(),
        )

    def _name_optimizer_params(self, params: list[torch.nn.Parameter]) -> list[str]:
        """Name the exact param objects handed to the optimizer, in their order.

        Resolved by IDENTITY against every trainable component rather than by
        re-walking the primary model: the dual-expert trainers assemble
        ``params`` themselves (both experts, via a patched ``parameters()``),
        and a second walk would name a DIFFERENT set than the optimizer holds.
        The list has to stay index-aligned with the optimizer's own param order
        — the rebuild remap is positional-by-name, so a shifted list would hand
        each param its neighbour's moments.

        Component-prefixed because names are only unique within a component
        (every text encoder repeats the primary model's paths). The paths
        themselves are normalized, so a process that ``torch.compile``s the
        model produces the same list as one that does not — otherwise a restart
        whose compile state differs would find NOTHING to remap and silently
        restart every param's moments.
        """
        from app.engine.core.optimization.optimizer_remap import UNNAMED_PREFIX
        from app.engine.core.optimization.targeted_training import (
            normalize_module_name,
        )

        sources = list(self._build_trainable_components().items())
        # The primary model is the fallback source: a family may hand the saver
        # a proxy that deliberately cannot enumerate params (hidream_o1), and
        # its params would otherwise all end up unnamed.
        sources.append(("unet", self._get_primary_model()))

        by_id: dict[int, str] = {}
        for comp_name, comp in sources:
            named = getattr(comp, "named_parameters", None)
            if named is None:
                continue  # e.g. a plain state_dict a family threads through
            for param_name, param in named():
                # First source wins: "unet" aliases one of the dual experts,
                # and both keys point at the same objects.
                by_id.setdefault(
                    id(param), f"{comp_name}.{normalize_module_name(param_name)}"
                )

        names: list[str] = []
        unnamed = 0
        for position, param in enumerate(params):
            name = by_id.get(id(param))
            if name is None:
                # A placeholder keeps the list index-aligned. It is POSITIONAL,
                # so the same string denotes a different tensor in a narrowed
                # restart — ``remap_optimizer_state`` excludes the prefix from
                # matching on both sides so it can never transplant another
                # param's moments; the param starts fresh and is reported.
                unnamed += 1
                name = f"{UNNAMED_PREFIX}{position}"
            names.append(name)
        if unnamed:
            self.logger.warning(
                "optimizer_param_names_incomplete",
                unnamed=unnamed,
                total=len(params),
                message=(
                    "Some optimizer params belong to no trainable component; "
                    "after a rebuild restart they resume from fresh moments."
                ),
            )
        return names

    # ── EMA ───────────────────────────────────────────────────────────────

    def _configure_ema(self) -> None:
        """Initialize EMA handler if configured.

        Prefers :meth:`_ema_parameters` when a subclass overrides it non-None
        (dual-expert trainers — see its docstring): the shadow then covers
        the union of BOTH experts' trainable params instead of just the
        primary/active one, so neither expert's LoRA is saved from raw
        (un-EMA'd) weights.
        """
        if not self.config.get("ema", False):
            return
        decay = float(self.config.get("ema_decay", 0.999))
        self.logger.info("initializing_ema", decay=decay)
        params = self._ema_parameters()
        if params is not None:
            self.ema_handler = EMAHandler(params, decay=decay)
        else:
            self.ema_handler = EMAHandler(self._get_primary_model(), decay=decay)

    def _ema_parameters(self) -> dict[str, torch.nn.Parameter] | None:
        """Explicit ``{name: param}`` mapping for :class:`EMAHandler`, or ``None``.

        Base implementation always returns ``None``, which keeps
        ``_configure_ema``'s original single-model behavior (EMA bound to
        ``self._get_primary_model()``). Dual-expert trainers
        (``Wan22Trainer``, ``BerniniRTrainer``) override this to return the
        union of BOTH experts' trainable params, name-prefixed (``high.``/
        ``low.``) so keys stay unique — otherwise, with the base's
        single-model binding, only the currently-active expert's LoRA gets
        an EMA shadow and the inactive expert's saved file is raw
        (un-EMA'd) weights, an asymmetric smoothing regime inside one
        logical LoRA pair.
        """
        return None

    # ── Managers ──────────────────────────────────────────────────────────

    def _configure_managers(self, max_train_steps: int) -> None:
        """Set up TrainingLogger and CheckpointManager.

        Note: LatentManager is initialized earlier in prepare_data()
        so it is available for _validate_latent_cache / _pre_cache_latents.
        """
        # Re-create LatentManager only if it wasn't created yet (safety net)
        if not hasattr(self, "latent_manager") or self.latent_manager is None:
            vae = self.components.get("vae")
            self.latent_manager = LatentManager(
                vae, device=self.device,
                arch_params=getattr(self.definition, "architecture_params", None),
            )
        self.logger_component = TrainingLogger(max_steps=max_train_steps)

        # Checkpoint path
        output_root = self.config.get("output_dir", "outputs")
        lora_name = self.config.get("lora_name", "lora")
        model_part = model_part_from_definition_id(self.definition.id)
        run_name = f"{lora_name}_{model_part}"
        final_output_dir = os.path.join(output_root, run_name)

        saver = self.driver.get_saver()
        self.checkpoint_manager = CheckpointManager(
            output_dir=final_output_dir, saver_impl=saver
        )
        self.components["config"] = self.config
        self.logger.info("checkpoint_path_configured", path=final_output_dir)

    # ── Resume ────────────────────────────────────────────────────────────

    def _resume_if_needed(self) -> None:
        """Resume from checkpoint if configured."""
        resume_path = self.config.get("resume_from_checkpoint")
        if not resume_path:
            self._start_expert_router()
            return

        self.logger.info("resuming_from_checkpoint", path=resume_path)
        try:
            from peft import PeftModel

            # Dual-expert families (wan22 A14B / bernini_r 14B `both` mode)
            # train a SECOND PEFT expert, and the saver writes each expert under
            # its stable name (`unet_high` / `unet_low`), beside `unet` = the
            # expert active AT THE SAVE. That needn't be the expert active now,
            # so an expert with a stable-named folder always loads from it:
            # requesting the alias for the active expert would hand it the other
            # expert's weights. The alias serves only a component with no such
            # folder, a checkpoint from before a second expert existed. A named
            # component with no folder at all stays requested, so the partial
            # restore below says it stayed fresh; the identity check keeps one
            # object from being requested under two names.
            named_comps = {
                name: comp
                for name, comp in self._build_trainable_components().items()
                if name != "unet" and isinstance(comp, PeftModel)
            }
            peft_comps: dict[str, Any] = {
                name: comp
                for name, comp in named_comps.items()
                if os.path.exists(os.path.join(resume_path, name, "adapter_config.json"))
            }
            seen_ids = {id(comp) for comp in peft_comps.values()}
            model = self._get_primary_model()
            if isinstance(model, PeftModel) and id(model) not in seen_ids:
                peft_comps["unet"] = model
                seen_ids.add(id(model))
            for name, comp in (*self._get_text_encoders().items(), *named_comps.items()):
                if isinstance(comp, PeftModel) and id(comp) not in seen_ids:
                    peft_comps[name] = comp
                    seen_ids.add(id(comp))

            checkpoint_state = self.checkpoint_manager.load_checkpoint(
                resume_path,
                peft_components=peft_comps,
                optimizer=self.optimizer,
                scheduler=self.lr_scheduler,
                scaler=self.scaler,
                ema_handler=self.ema_handler,
                current_config=self.config,
                # Only consulted when the checkpoint's own name list differs
                # from this one — a rebuild restart, whose optimizer covers a
                # narrowed subset. Any other resume loads verbatim.
                optimizer_param_names=getattr(self, "_optimizer_param_names", None),
            )
            self.global_step = checkpoint_state.global_step
            # The step ``train()`` starts at, read by every per-step state through ``_start_step``.
            self._resume_next_step = checkpoint_state.next_step
            first_step = self._start_step()
            self.logger_component.elapsed_offset = checkpoint_state.elapsed_time
            # Steps before the first one this start trains: the first counts as one session step.
            self.logger_component.step_offset = first_step
            # Apply merged config (checkpoint base + user overrides like
            # max_train_steps, learning_rate, etc.) so subsequent saves
            # persist the correct values.
            if checkpoint_state.config:
                self.config.update(checkpoint_state.config)
            # Restore text embedding cache from checkpoint, MERGED over the
            # freshly-warmed cache so NEW/changed sample prompts (warmed this run)
            # survive. A plain restore replaces text_cache → a resumed run with a
            # different sample prompt hits the offloaded TE at sample time
            # ("caption not pre-cached").
            if checkpoint_state.te_cache:
                self.set_te_cache(
                    _merge_te_caches(checkpoint_state.te_cache, self.get_te_cache())
                )
            self.logger.info(
                "resumed_at_step",
                step=self.global_step,
                elapsed_offset=checkpoint_state.elapsed_time,
                adapters=checkpoint_state.adapters_loaded,
                components=checkpoint_state.components_loaded,
            )

            # Partial-adapter-restore signal: SOME but not all requested PEFT
            # components were found on disk (the all-missing case already
            # raised inside load_checkpoint). A hard raise here would be wrong
            # — a checkpoint saved before a second expert existed (or from a
            # single-expert run now resumed by a dual-expert config) is a
            # legitimate, if degraded, resume — but it must not be silent:
            # the missing component(s) continue from FRESH random adapters.
            missing_adapters = sorted(
                set(peft_comps) - set(checkpoint_state.adapters_loaded)
            )
            if missing_adapters:
                self.logger.warning(
                    "resume_partial_adapter_restore",
                    missing=missing_adapters,
                    restored=checkpoint_state.adapters_loaded,
                    message=(
                        "Checkpoint has no adapter weights for the above "
                        "requested PEFT component(s) — they resume from FRESH "
                        "(randomly-initialized) adapters instead of the "
                        "checkpoint's trained weights."
                    ),
                )

            # The schedule the run's settings name, over all its steps, continued where the
            # restored scheduler stood: each step gets the learning rate the unbroken run
            # gives it, warmup is never repeated, and a run extended past its old end
            # carries on along the longer curve. Built from the settings rather than kept
            # as restored, because the restored scheduler's lr is the one its own
            # (possibly shorter) curve set after the checkpoint's last step.
            if first_step > 0 and self.lr_scheduler is not None:
                # The restored scheduler's own count of steps taken, not the loop's index:
                # a window with no valid backward pass advances the index but takes no
                # scheduler step. A checkpoint without scheduler state (an older one, or a
                # changed schedule type) has no count to read: the first step stands in.
                position = first_step
                if "scheduler" in checkpoint_state.components_loaded:
                    position = int(self.lr_scheduler.last_epoch)
                max_steps = int(self.config.get("max_train_steps", 1000))
                warmup = int(self.config.get("lr_warmup_steps", 0))
                sched_type = self.config.get("lr_scheduler", "constant")
                self.lr_scheduler = LRSchedulerFactory.create(
                    sched_type, self.optimizer, warmup, max_steps, first_step=position,
                )
                self.logger.info(
                    "scheduler_continued_for_resume",
                    scheduler=sched_type,
                    total_steps=max_steps,
                    first_step=first_step,
                    schedule_position=position,
                )

            self._resume_noise_sampler(resume_path)
            self._resume_expert_router(resume_path, first_step)
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as e:
            self.logger.error("failed_to_resume_checkpoint", error=str(e))
            raise

    def _start_expert_router(self) -> None:
        """On a fresh start, activate the router's expert for step 0, as a resume does for its step.

        The load's ``assign_components`` makes HIGH active whatever the router chose
        for block 0, so a run whose router picked LOW trained step 0 on HIGH. The
        driver's hook runs here for the step before step 0, at the point a resume
        runs it, after placement. The controller of adaptive targeting is bound to
        the expert the load made active, as it is on a resume, so a fresh run and
        its resume bind it to the same expert.
        """
        if getattr(self, "expert_router", None) is None:
            return
        # A progress-dependent router reads this for a block it hasn't decided yet.
        self.max_train_steps = int(self.config.get("max_train_steps", 1000))
        self._primary_before_resume = self._get_primary_model()
        self.driver.on_optimizer_step(-1)

    def _resume_expert_router(self, resume_path: str, first_step: int) -> None:
        """Continue the dual-expert router, and activate the expert of the next step.

        A file from other settings is ignored with a warning, and so is a missing
        one: the router stays as built. Whichever it is, the driver's hook then
        runs for the step before ``first_step``, the one ``train()`` starts from, so
        that step finds its expert active and, in swap mode, resident.
        """
        router = getattr(self, "expert_router", None)
        if router is None:
            return
        # A progress-dependent router reads this for a block it hasn't decided yet,
        # and ``train()``, which sets it, hasn't started.
        self.max_train_steps = int(self.config.get("max_train_steps", 1000))

        state_path = os.path.join(resume_path, "router_state.pt")
        if os.path.exists(state_path):
            last_good = self.checkpoint_manager._last_good_checkpoint(resume_path)
            self._load_router_state(router, _load_pt(state_path, last_good), state_path)
        else:
            self.logger.warning("router_state_missing_on_resume", path=state_path)

        self._place_swapped_experts_optimizer_state()

        self._primary_before_resume = self._get_primary_model()
        # The hook reads the progress of the step it runs for, as in the run that never
        # stopped; a final checkpoint's label is the step after it.
        label, self.global_step = self.global_step, max(first_step - 1, 0)
        try:
            self.driver.on_optimizer_step(first_step - 1)
        finally:
            self.global_step = label

    def _place_swapped_experts_optimizer_state(self) -> None:
        """In swap mode, put both experts' restored state where a run that never stopped has it.

        The load cast it to the device each parameter has now, so the expert off the
        card has its state off the card, and the swap moves only the model: the first
        step on that expert would mix devices. A resident expert's state is on the card
        already. A block-swapped expert is left alone: it's the one active at the load,
        and each of its parameters steps on the device the load saw.
        """
        driver = self.driver
        if self.optimizer is None or driver.swap_mode != "swap":
            return
        for name, model in (("high", driver.transformer_high), ("low", driver.transformer_low)):
            if model is not None and name != driver.block_swap_active_expert:
                place_optimizer_state(self.optimizer, model.parameters(), driver.device)

    def _load_router_state(self, router: Any, saved: Any, state_path: str) -> None:
        """Load ``saved`` into ``router`` unless it's malformed or from other settings."""
        try:
            changed = [
                setting
                for setting, differs in (
                    ("pinned_expert", saved["pinned_expert"] != router.pinned_expert),
                    # An unseeded router is built on seed 0, so that's what a file's 0 can mean.
                    ("seed", "seed" in self.config and (_run_seed(self.config) or 0) != saved["seed"]),
                    ("switch_interval", saved["switch_interval"] != router.switch_interval),
                )
                if differs
            ]
            # A scratch generator judges the state before anything is loaded.
            torch.Generator().set_state(saved["rng_state"])
            {int(block): str(expert) for block, expert in saved["block_decisions"].items()}
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as e:
            self.logger.warning("router_state_unreadable_on_resume", path=state_path, error=str(e))
            return
        if changed:
            self.logger.warning("router_state_mismatch_on_resume", path=state_path, settings=changed)
            return
        router.load_state_dict(saved)
        # The saved estimate belongs to the saved distribution, which a resume may
        # change. With the same settings this estimate is the saved one again.
        if router.pinned_expert is None:
            router.p_high = router._estimate_p_high()

    # ── Trainable Components ─────────────────────────────────────────────

    def _build_trainable_components(self) -> dict[str, Any]:
        """Collect all trainable model components for checkpointing."""
        comps: dict[str, Any] = {"unet": self._get_primary_model()}
        if self.config.get("train_text_encoder", False):
            for name, te in self._get_text_encoders().items():
                comps[name] = te
        return comps

    def _resume_noise_sampler(self, resume_path: str) -> None:
        """Continue the noise sampler's stream and policies from ``resume_path``.

        A missing or unreadable file, or one from other sampler settings, is a named warning,
        and the sampler stays as built."""
        sampler = getattr(self, "noise_sampler", None)
        if sampler is None:
            return
        state_path = os.path.join(resume_path, f"{NOISE_SAMPLER_STATE}.pt")

        def afresh(event: str, why: str, **fields: Any) -> None:
            # The job log says it too, as setup's warnings do: the user reads that one.
            self.logger.warning(event, path=state_path, **fields)
            log_writer = getattr(self, "_log_writer", None)
            if log_writer:
                log_writer.log(f"Warning: the noise sampler's saved state {why} ({state_path}); "
                               "the noise sampler starts afresh from its settings")

        if not os.path.exists(state_path):
            afresh("noise_sampler_state_missing_on_resume", "is missing")
            return
        try:
            saved = torch.load(state_path, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001 - a fresh state, said aloud
            afresh("noise_sampler_state_unreadable_on_resume", "cannot be read", error=str(e))
            return
        try:
            sampler.load_state_dict(saved)
        except (KeyError, TypeError, ValueError, RuntimeError) as e:
            afresh("noise_sampler_state_mismatch_on_resume", "is from other sampler settings", error=str(e))
            return
        self._noise_sampler_restored = True  # the RADC controller's resume compares against it
        self.logger.info(
            "noise_sampler_state_restored",
            path=state_path,
            sampler=sampler.name,
            policy_version=sampler.policy_version,
        )
