"""
Pipeline Loading Mixin — model loading, GPU placement, quantization, offloading.
"""

import gc
import os

import structlog
import torch

from app.engine.strategies.noise_interpolation import NoiseInterpolation

logger = structlog.get_logger(__name__)

# Largest slice of a module copied to CPU before its device blocks are released
# (see `offload_module_to_cpu`). Bounds the transient host-commit overhead of an
# offload to about one slice instead of the whole module.
_OFFLOAD_CHUNK_BYTES = 1 << 30


def _module_bytes(module: torch.nn.Module) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in (*module.parameters(), *module.buffers())
    )


def offload_module_to_cpu(module, *, name: str = "module", log=None) -> None:
    """Move ``module`` to CPU without doubling the process's commit charge.

    On a Windows (WDDM) host every CUDA allocation charges the process's host
    commit as much as a CPU allocation does, and the caching allocator keeps a
    freed block charged until ``empty_cache()`` (LANE-157, measured by
    ``.agent/workdir/lane-157/cuda_commit_probe.py``). A plain ``module.to("cpu")``
    therefore needs commit for the whole module twice -- the new CPU tensors
    while the device copies (and whatever the last forward left cached) stay
    charged -- which exhausted the commit limit offloading the 24 GB LTX-2.5
    text encoder and killed the worker with an access violation.

    So: release the cache first, then move the module in slices of at most
    ``_OFFLOAD_CHUNK_BYTES`` (a single leaf larger than that is one slice),
    releasing each slice's device blocks before the next is copied. A non-module
    object with a ``.to`` is moved as one piece.

    Every slice copy and every ``empty_cache()`` is preceded by a
    ``text_encoder_offload_step`` event on ``log`` (``name`` = the component,
    ``slice`` = the sub-module path), so the last line of a worker that dies
    in here names the sub-step (LANE-157).
    """
    if not isinstance(module, torch.nn.Module):
        module.to("cpu")
        return
    log = log if log is not None else logger
    log.info("text_encoder_offload_step", step="empty_cache", name=name, slice="")
    torch.cuda.empty_cache()

    def _move(mod: torch.nn.Module, path: str) -> None:
        children = list(mod.named_children())
        if children and _module_bytes(mod) > _OFFLOAD_CHUNK_BYTES:
            for child_name, child in children:
                _move(child, f"{path}.{child_name}" if path else child_name)
            # The children are on CPU now; this moves only `mod`'s own tensors.
        # info, not debug: a dying worker's stdout log must carry these lines.
        log.info("text_encoder_offload_step", step="slice_to_cpu", name=name, slice=path)
        mod.to("cpu")
        log.info("text_encoder_offload_step", step="empty_cache", name=name, slice=path)
        torch.cuda.empty_cache()

    _move(module, "")


class PipelineLoadingMixin:
    """Model loading, quantization, and component lifecycle management."""

    # A family whose captions are all cached and never re-encoded sets this: its text encoders
    # are unloaded after the precache whatever ``unload_text_encoder`` says.
    always_unload_text_encoder: bool = False

    # ── Load Model (Phase A — all to CPU) ────────────────────────────────

    async def load_model(self):
        """Load model weights and metadata (Phase A).

        Places all components on **CPU** to minimize peak VRAM.  The
        orchestrator (``run_trainer.py``) then selectively moves
        components to GPU for caching phases before calling
        ``prepare_for_training()`` (Phase B).

        Steps:
        1. Load weights via family loader → CPU
        2. Enrich definition with introspection
        3. Init scheduler + noise interpolation
        """
        self.logger.info("loading_model")

        # 1. Family-specific loading — all components to CPU
        torch_dtype = self.driver.resolve_loading_dtype()
        self.components = await self.loader.load(
            self.definition, torch_dtype=torch_dtype, initial_device="cpu",
        )
        self._assign_components()

        # Surface loader diagnostics via the JobLogWriter warning channel
        _lw = getattr(self, "_log_writer", None)
        for warning in getattr(self.loader, "warnings", []):
            if _lw:
                _lw.warning(warning)

        # 2. Enrich definition with introspection
        from app.engine.models.registry import ModelRegistry
        root_path = getattr(self.loader, "_root_path", None)
        ModelRegistry.enrich_definition(
            self.definition.id, self.components, root_path=root_path
        )
        # Re-read: enrich_definition creates a new object via model_copy
        updated = ModelRegistry.get_definition(self.definition.id)
        if updated:
            self.definition = updated
            # Sync enriched definition to driver so architecture params
            # (te.output_layers, te.max_length, etc.) are current.
            # We update the definition ref AND refresh cached arch params
            # directly — calling _assign_components() is avoided because
            # it re-zeroes the guidance embedder and has other side-effects.
            if hasattr(self, "driver") and self.driver is not None:
                self.driver.definition = updated
                # Refresh TE arch params the driver may have cached
                arch = getattr(updated, "architecture_params", {}) or {}
                for attr, key in [
                    ("te_max_length", "te.max_length"),
                    ("te_concat_layers", "te.concat_layers"),
                    ("te_model_type", "te.model_type"),
                    ("te_output_layers", "te.output_layers"),
                ]:
                    if hasattr(self.driver, attr) and key in arch:
                        val = arch[key]
                        if attr == "te_concat_layers":
                            val = int(val)
                        setattr(self.driver, attr, val)
            self.logger.info(
                "definition_post_enrichment",
                arch_params=sorted(self.definition.architecture_params.keys()),
            )

        # 3. Init scheduler (family hook) + 3b. noise interpolation
        self._init_noise_path(self.init_scheduler())

    def _init_noise_path(self, scheduler) -> None:
        """Keep ``scheduler`` (what :meth:`init_scheduler` returned) and build the noise
        interpolation on it: steps 3 and 3b of :meth:`load_model`, which need no weights."""
        self.scheduler = scheduler
        self.components["scheduler"] = self.scheduler
        # A noise sampler's clocks are measured through this noise path: a new one re-measures.
        self._noise_clocks = {}

        # Noise interpolation (configurable: linear, ddpm, cosine)
        interp_mode = self.config.get("noise_interpolation", "linear")
        self.noise_interpolation = NoiseInterpolation(
            mode=interp_mode,
            scheduler=self.scheduler,
        )

    # ── Component GPU Management ─────────────────────────────────────────

    def _move_component_to_gpu(self, *names: str) -> None:
        """Move named components from CPU to GPU.

        Looks up each name first as an instance attribute, then in
        ``self.components``.  Skips non-torch objects (tokenizers).
        """
        for name in names:
            comp = getattr(self, name, None) or self.components.get(name)
            if comp is None:
                continue
            if hasattr(comp, "to"):
                self.logger.info("moving_component_to_gpu", name=name)
                comp.to(self.device)
                self.logger.info("component_moved_to_gpu", name=name)

    # ── Quantization ─────────────────────────────────────────────────────

    def _te_source_identity(self, name: str) -> str | None:
        """An identity of the exact source files of text encoder ``name``, binding its stored
        quantized version to them, or None (the default: the store's own mtime/size fingerprint
        of the component folder is the only check, as before)."""
        return None

    def _resolve_te_quantization(self) -> tuple[str, str]:
        """``(backend, scheme)`` the text encoders are quantized with: the configured pair after
        the hardware fallback (``validate_and_fallback``), resolved once per run so quantization
        and anything keyed by the scheme (a family's caption cache) see the same answer."""
        resolved = getattr(self, "_te_quantization_resolved", None)
        if resolved is None:
            from app.engine.factories.quantization import QuantizationFactory

            resolved = QuantizationFactory.validate_and_fallback(
                self.config.get("te_quantization", "none"),
                self.config.get("te_quantization_backend", "auto"),
            )
            self._te_quantization_resolved = resolved
        return resolved

    def _quantize_text_encoders(self) -> None:
        """Quantize frozen text encoders (standalone, called before TE caching).

        Uses ``te_quantization`` config.  Skipped if TEs are being
        trained (``train_text_encoder=True``).  Sets
        ``self._te_quantization_applied`` to prevent double-quantization.

        When ``store_quantized_version`` is enabled, checks for a disk-
        cached version first and saves after fresh quantization.
        Cached models are stored under ``backend/models/.quantized/``.
        """
        if getattr(self, "_te_quantization_applied", False):
            return

        from app.engine.factories.quantization import QuantizationFactory
        from app.engine.utils.vram_estimator import quantized_te_report

        te_quant = self.config.get("te_quantization", "none")
        train_te = self.config.get("train_text_encoder", False)
        store = self.config.get("store_quantized_version", True)
        definition_id = self.definition.id if hasattr(self, "definition") else None
        root_path = getattr(self.loader, "_root_path", None) if hasattr(self, "loader") else None

        if te_quant != "none" and not train_te:
            te_backend, te_quant = self._resolve_te_quantization()
            if te_quant == "none":
                original = self.config.get("te_quantization", "none")
                if getattr(self, "_log_writer", None):
                    self._log_writer.warning(
                        f"TE quantization '{original}' not available on this GPU — running without quantization"
                    )
            elif te_quant != "none":
                for name, te in self._get_text_encoders().items():
                    # Resolve source path for this TE component
                    source_path = os.path.join(root_path, name) if root_path else None
                    if source_path and not os.path.exists(source_path):
                        source_path = root_path  # flat layout fallback
                    source_identity = self._te_source_identity(name) if store else None

                    # Try disk cache first
                    if store and definition_id:
                        cache_path = QuantizationFactory.resolve_cache_path(definition_id, name, te_quant)
                        cached = QuantizationFactory.load_quantized(
                            te, cache_path, te_quant, source_path=source_path, source_identity=source_identity,
                        )
                        if cached is not None:
                            self.components[name] = cached
                            setattr(self, name, cached)
                            continue

                    te_vram = quantized_te_report(te, te_quant)
                    self.logger.info("quantizing_te", name=name, backend=te_backend, scheme=te_quant, **te_vram)
                    # Captured BEFORE quantizing — quantize() may mutate in
                    # place. The count is what load_quantized compares against
                    # on a later run; the shape signature decides whether a
                    # cache of this backend's output could ever be loaded back
                    # at all (see QuantizationFactory.cache_is_loadable).
                    source_params = sum(p.numel() for p in te.parameters())
                    source_sig = QuantizationFactory.state_shape_signature(te)
                    quantized_te = QuantizationFactory.quantize(te, te_quant, backend_name=te_backend)
                    self.components[name] = quantized_te
                    setattr(self, name, quantized_te)

                    # Save to disk cache
                    if store and definition_id:
                        cache_path = QuantizationFactory.resolve_cache_path(definition_id, name, te_quant)
                        try:
                            QuantizationFactory.save_quantized(
                                quantized_te, cache_path, te_quant,
                                source_path=source_path,
                                source_param_count=source_params,
                                source_signature=source_sig,
                                source_identity=source_identity,
                            )
                        except Exception as e:
                            self.logger.warning("quantized_cache_save_failed", name=name, error=str(e))

        self._te_quantization_applied = True

        # Re-sync family-specific aliases (e.g. clip_encoder, t5_encoder)
        # so downstream code uses quantized versions, not the originals.
        self._assign_components()

        # Free old BF16 weight tensors replaced by quantize_()
        gc.collect()
        torch.cuda.empty_cache()

    def _quantize_primary_model(self) -> None:
        """Quantize frozen primary model (UNet/Transformer, standalone).

        Uses ``quantization`` config.  Sets ``self._model_quantization_applied``
        to prevent double-quantization.

        When ``store_quantized_version`` is enabled, checks for a disk-
        cached version first and saves after fresh quantization.
        Cached models are stored under ``backend/models/.quantized/``.
        """
        if getattr(self, "_model_quantization_applied", False):
            return

        from app.engine.factories.quantization import QuantizationFactory

        model = self._get_primary_model()
        quant_scheme = self.config.get("quantization", "none")
        quant_backend = self.config.get("quantization_backend", "auto")
        store = self.config.get("store_quantized_version", True)
        definition_id = self.definition.id if hasattr(self, "definition") else None
        root_path = getattr(self.loader, "_root_path", None) if hasattr(self, "loader") else None

        if quant_scheme != "none" and model is not None:
            quant_backend, quant_scheme = QuantizationFactory.validate_and_fallback(quant_scheme, quant_backend)
            if quant_scheme == "none":
                original = self.config.get("quantization", "none")
                if getattr(self, "_log_writer", None):
                    self._log_writer.warning(
                        f"Model quantization '{original}' not available on this GPU — running without quantization"
                    )
            elif quant_scheme != "none":
                comp_name = "transformer" if hasattr(self, "transformer") else "unet"

                # Resolve source path for fingerprinting
                source_path = os.path.join(root_path, comp_name) if root_path else None
                if source_path and not os.path.exists(source_path):
                    source_path = root_path  # flat layout fallback

                # Blackwell FP8 training is a runtime module swap (nn.Linear →
                # Float8Linear), not a weight compression — caching doesn't apply.
                # Ada/Hopper FP8 is weight-only and benefits from disk cache.
                from app.engine.factories.quantization import _is_blackwell
                is_cacheable = not (quant_scheme == "fp8" and _is_blackwell())

                # Try disk cache first (weight-only schemes only)
                if is_cacheable and store and definition_id:
                    cache_path = QuantizationFactory.resolve_cache_path(definition_id, comp_name, quant_scheme)
                    cached = QuantizationFactory.load_quantized(model, cache_path, quant_scheme, source_path=source_path)
                    if cached is not None:
                        self._update_primary_model(cached)
                        self._model_quantization_applied = True
                        return

                vram_est = QuantizationFactory.estimate_vram(model, quant_scheme, quant_backend)
                self.logger.info("quantizing_model", backend=quant_backend, scheme=quant_scheme, **vram_est)
                # Captured BEFORE quantizing (quantize() may mutate in place).
                source_params = sum(p.numel() for p in model.parameters())
                source_sig = QuantizationFactory.state_shape_signature(model)
                quantized = QuantizationFactory.quantize(model, quant_scheme, backend_name=quant_backend)
                self._update_primary_model(quantized)

                # Save to disk cache (weight-only schemes only)
                if is_cacheable and store and definition_id:
                    cache_path = QuantizationFactory.resolve_cache_path(definition_id, comp_name, quant_scheme)
                    try:
                        QuantizationFactory.save_quantized(
                            quantized, cache_path, quant_scheme,
                            source_path=source_path,
                            source_param_count=source_params,
                            source_signature=source_sig,
                        )
                    except Exception as e:
                        self.logger.warning("quantized_cache_save_failed", error=str(e))

        self._model_quantization_applied = True

        # Free old BF16 weight tensors replaced by quantize_()
        gc.collect()
        torch.cuda.empty_cache()

    def _quantize_components(self) -> None:
        """Quantize frozen UNet/Transformer and text encoders.

        Backward-compatible wrapper — calls the targeted methods.
        Skipped if individual methods were already called by the
        orchestrator during early quantization phases.
        """
        self._quantize_primary_model()
        self._quantize_text_encoders()

    # ── Staged VRAM Management Hooks ─────────────────────────────────────

    def _offload_vae(self) -> None:
        """Move VAE to CPU after latent pre-caching — frees VRAM.

        Gated on ``low_vram`` (default: True).  All families benefit from
        this since VAE is unused after latents are cached.
        """
        if not self.config.get("low_vram", True):
            return
        vae = getattr(self, "vae", None)
        if vae is not None:
            vae.to("cpu")
            self.logger.info("vae_offloaded_to_cpu")
            torch.cuda.empty_cache()
            gc.collect()

    def _offload_text_encoders(self) -> None:
        """Move or unload text encoders after embedding caching.

        Uses :meth:`_get_text_encoders` to discover TE modules, then
        either **unloads** them (``unload_text_encoder=True``) for max
        VRAM savings, or **offloads** to CPU.

        **Critically**, this also removes TE entries from
        ``self.components`` to prevent stale references from keeping
        unloaded TEs in memory and from resurecting them during phased
        sampling.

        Subclasses may override for additional cleanup (e.g. tokenizers
        with non-standard attribute names), but should call ``super()``
        to get the component dict cleanup and gc.
        """
        if self._te_unloaded:
            return
        if not self.config.get("cache_text_embeddings", True):
            return

        te_dict = self._get_text_encoders()
        if not te_dict:
            return

        cache_count = len(getattr(self, "text_cache", {}))
        unload = self.always_unload_text_encoder or self.config.get("unload_text_encoder", False)

        if unload:
            self.logger.info(
                "unloading_text_encoders",
                encoders=list(te_dict.keys()),
                cached_embeddings=cache_count,
            )
            # Move to CPU FIRST — at this point the TE is still GPU-resident
            # (run_trainer.py moves it there before caching); dropping every
            # reference below without this step frees nothing until whatever
            # else holds the module happens to move or collect it.
            for te_name, te in te_dict.items():
                if te is not None:
                    offload_module_to_cpu(te, name=te_name, log=self.logger)
            # Remove from components dict — prevents stale refs & GC leak
            for name in te_dict:
                self.components.pop(name, None)
                # Zero out the instance attribute if it matches the
                # component dict key (works for Z-Image, QwenImage,
                # SDXL, Flux2; Flux1 overrides for its custom names)
                if hasattr(self, name):
                    setattr(self, name, None)
            # Release the DRIVER's own references too. assign_components()
            # makes the driver the single owner of component state, and
            # get_text_encoders() reads directly off driver attributes — the
            # two loops above only clear the pipeline/trainer's copies, so
            # without this the driver (and its consumers, e.g. sampling.py's
            # driver-fallback _resolve_component) would keep reporting the
            # TE as loaded after "unload".
            self.driver.release_text_encoders()
            self._te_unloaded = True
        else:
            # LANE-157: each sub-step is logged BEFORE it runs, so the last
            # line of a dead worker names the sub-step it died in.
            for te_name, te in te_dict.items():
                if te is not None:
                    self.logger.info(
                        "text_encoder_offload_step", step="to_cpu", name=te_name
                    )
                    # Sliced, not `te.to("cpu")`: see offload_module_to_cpu.
                    offload_module_to_cpu(te, name=te_name, log=self.logger)
            # Also clean components dict so _ensure_on_gpu won't
            # find stale entries after a future unload
            for name in te_dict:
                self.components.pop(name, None)

        self.logger.info("text_encoder_offload_step", step="empty_cache")
        torch.cuda.empty_cache()
        self.logger.info("text_encoder_offload_step", step="gc_collect")
        gc.collect()
        if not unload:
            # Emitted AFTER the moves it names (it used to precede them).
            self.logger.info(
                "text_encoders_offloaded_to_cpu",
                encoders=list(te_dict.keys()),
                cached_embeddings=cache_count,
            )
