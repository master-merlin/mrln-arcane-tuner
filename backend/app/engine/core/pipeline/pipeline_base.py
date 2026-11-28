"""
Pipeline Base Mixin — abstract hooks, setup, and component wiring.

Defines the family-specific hooks that subclasses must implement
and the shared setup / component access helpers.
"""

import functools
import random
from abc import abstractmethod
from typing import Any, NoReturn

import structlog
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine.strategies.ema import EMAHandler
from app.engine.core.hook_dispatch import (
    driver_hook_accepts_kwarg,
    driver_meaningfully_overrides,
)
from app.engine.core.interfaces import BaseTrainer

logger = structlog.get_logger(__name__)

# The validation band count a config without one uses (the schema's default).
_DEFAULT_BANDS = 8


def _config_seed(config: dict) -> int | None:
    """``config["seed"]`` as ``_apply_run_seed`` reads it: None when unset or not an integer."""
    seed = config.get("seed")
    if seed in (None, ""):
        return None
    try:
        return int(seed)
    except (TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=None)
def _applies_noise_weight(cls: type) -> bool:
    """True when every override of ``_compute_step_loss`` above the shared one in ``cls``'s MRO
    hands its loss on to it (``super()._compute_step_loss``), so the shared loss applies a noise
    sampler's importance weight. Fails closed: an override whose source can't be read does not."""
    import inspect

    for klass in cls.__mro__:
        if klass is PipelineBaseMixin:
            return True
        override = klass.__dict__.get("_compute_step_loss")
        if override is None:
            continue
        try:
            source = inspect.getsource(override)
        except (OSError, TypeError):
            return False
        if "super()._compute_step_loss" not in source:
            return False
    return True  # no shared loss below, and no override that bypasses one


class PipelineBaseMixin(BaseTrainer):
    """Abstract hooks + component wiring for the training pipeline."""

    # True for a family whose ``t`` counts the clean fraction (``t`` at the top of its clock is
    # clean), so the sigma histogram records ``1 - t / scale`` and reports the noise fraction, as
    # the others do. ``scale`` is the upper end of ``validation_timestep_domain`` (1 when none).
    timesteps_count_clean_fraction: bool = False

    # The timesteps add_noise takes, for the validation pass's noise bands; None when
    # a family can't be measured that way. See core/pipeline/noise_bands.py.
    validation_timestep_domain: tuple[float, float] | None = (0.0, 1000.0)

    # The opt-in noise samplers' clock (strategies/noise_clock.py): the timesteps add_noise takes,
    # when they differ from ``validation_timestep_domain`` or that is None. ``discrete_timesteps``
    # makes the clock return whole long steps; ``one_timestep_per_batch`` draws one timestep for a
    # whole batch, for a family whose forward takes one.
    noise_clock_domain: tuple[float, float] | None = None
    discrete_timesteps: bool = False
    one_timestep_per_batch: bool = False

    @staticmethod
    def _reraise_resolver_failure(exc: AttributeError, *, prop: str) -> NoReturn:
        """Convert a resolver ``AttributeError`` (e.g. a family class that
        forgot to declare ``archetype`` — a bare, undefaulted ``ModelFamily``
        class attr, see ``core/definitions.py``) into a ``RuntimeError``.

        Structural guard for the three CONSUMER call sites
        (``pipeline_data.py:1007,1172``, ``pipeline_train.py:409-410``) that
        read these flags via ``getattr(self, "is_video_family", False)``.
        ``getattr(obj, name, default)`` cannot distinguish "attribute
        genuinely absent" from "the descriptor's getter raised
        AttributeError" — it silently swallows BOTH into ``default``. Ensuring
        a real resolver failure is NEVER a bare ``AttributeError`` makes "a
        misconfigured family fails loudly" true at every call site, in every
        order — not an accident of ``prepare_data()``'s unguarded read
        happening to run first.
        """
        raise RuntimeError(f"{prop} resolution failed: {exc}") from exc

    @functools.cached_property
    def is_video_family(self) -> bool:
        """True when the selected model is a video family.

        Drives 5D batch collation (still images lifted to ``[C, 1, H, W]`` in
        :class:`PipelineDataMixin`). Derived from the model's declared
        capabilities (``is_video``) so a new video family inherits the behavior
        by declaration alone — no per-trainer flag to remember (LTX-2 used to
        lack one, silently breaking its single-image path).

        A ``cached_property``: resolved (registry lookup + capability merge)
        ONCE per trainer instance instead of on every access (2-4x per
        accumulation step) — the value is fixed for the whole run. A
        misconfigured registry/definition now RAISES instead of silently
        masquerading as an image family (which would mis-collate 4D and
        mis-train). The only tolerated non-error case is a bare object with
        no ``definition`` at all (dispatch-test shells) — that legitimately
        means "not a video family", not a resolver failure.
        """
        if getattr(self, "definition", None) is None:
            return False
        from app.engine.core.video_contract import resolve_video_profile

        try:
            return bool(resolve_video_profile(self.definition).is_video)
        except AttributeError as exc:
            self._reraise_resolver_failure(exc, prop="is_video_family")

    @functools.cached_property
    def is_audio_family(self) -> bool:
        """True when the selected model is an audio-generation family.

        Drives the audio branch in :class:`PipelineDataMixin` (duration-window
        items, no spatial bucketing) — the audio-modality sibling of
        :attr:`is_video_family`. Derived from the model's declared
        capabilities (``is_audio_family``, see ``core/archetypes.py``).

        See :attr:`is_video_family` for why this is a ``cached_property``
        that lets resolver errors propagate (bare-harness early-out only).
        """
        if getattr(self, "definition", None) is None:
            return False
        from app.engine.core.archetypes import resolve_capabilities

        try:
            caps = resolve_capabilities(self.definition)["capabilities"]
            return bool(caps.get("is_audio_family", False))
        except AttributeError as exc:
            self._reraise_resolver_failure(exc, prop="is_audio_family")

    # ── Auto-delegation of clobber-capable hooks ─────────────────────────
    #
    # STRUCTURAL CURE for the dead-dispatch (clobber) bug class (W5-1). The real
    # training loop calls lifecycle hooks on the TRAINER via MRO
    # (``self.<hook>(...)``), NOT on the driver. Several hooks below have a
    # self-contained base default that historically did NOT reach the family
    # driver's same-named method, so a driver-level override was DEAD CODE unless
    # the family's trainer ALSO overrode the hook to delegate. That gap shipped
    # six live bugs (boogu scheduler; k5/ltx2 i2v frame-0 noised; sdxl/flux1
    # pooled-TE caches; wan22 expert timesteps).
    #
    # Each clobber-capable base default now routes through
    # :meth:`_driver_hook_override`: it dispatches to ``self.driver.<hook>``
    # whenever the driver *meaningfully* overrides the hook, and otherwise runs
    # the base default. Priority: **trainer explicit override (shadows this base
    # method entirely via MRO) > driver override (auto-delegated here) > base
    # default**. The existing per-family trainer delegations (boogu
    # init_scheduler, k5/ltx2 add_noise, wan22 sample_timesteps, sdxl/flux1
    # te_cache, …) are now redundant-but-harmless and serve as documentation.
    #
    # The "meaningful override" predicate is shared verbatim with the structural
    # meta-guard (``tests/engine/test_hook_wiring_meta.py``) via
    # :func:`app.engine.core.hook_dispatch.driver_meaningfully_overrides`, so the
    # guard proves the exact mechanism that runs. Detection is cached per driver
    # class and fails CLOSED (base default) when source is unavailable — never
    # worse than the shipped base behavior.

    def _driver_hook_override(self, hook: str):
        """Return ``self.driver``'s bound method for *hook* IFF the driver
        meaningfully overrides it (auto-delegation); otherwise ``None`` (use the
        base default). Tolerates a not-yet-assigned driver (early setup / bare
        dispatch-test shells) by returning ``None``."""
        driver = getattr(self, "driver", None)
        if driver is None:
            return None
        if not driver_meaningfully_overrides(type(driver), hook):
            return None
        return getattr(driver, hook)

    # ── Family Hooks (abstract) ──────────────────────────────────────────

    def init_scheduler(self) -> Any:
        """Create and return the noise scheduler for this architecture.

        Default returns ``None`` (flow-matching families need no external
        scheduler).  Auto-delegates to ``driver.init_scheduler()`` when the
        driver builds a real scheduler (e.g. SDXL DDPM, boogu vendored) —
        curing the historical boogu clobber without a trainer override.

        Returns:
            A scheduler object with an ``add_noise`` method, or ``None``.
        """
        fn = self._driver_hook_override("init_scheduler")
        if fn is not None:
            return fn()
        return None

    def get_lora_targets(self) -> list[str]:
        """Return LoRA target module names.  Delegates to the family driver."""
        return self.driver.get_lora_targets()

    def get_lora_exclude_modules(self) -> str | list[str] | None:
        """Return LoRA exclusion patterns.  Delegates to the family driver."""
        return self.driver.get_lora_exclude_modules()

    def get_te_lora_targets(self) -> list[str]:
        """Return LoRA targets for text encoders.  Delegates to the family driver."""
        return self.driver.get_te_lora_targets()

    def encode_text(
        self, captions: list[str], dtype: torch.dtype, batch: dict | None = None
    ) -> Any:
        """Encode captions into text embeddings.  Delegates to the family driver.

        ``batch`` is accepted (and ignored here) so paired-edit trainers can
        derive control-image-aware embeddings + composite cache keys; the
        shared training loop always passes it. Backward compatible.

        Returns ``None`` when the driver reports no text encoders (e.g.
        pixel-space families like HiDream-O1 that handle text encoding
        inside their ``forward_pass``).
        """
        # Task 10: tolerate no-TE families (e.g. HiDream-O1 pixel-space).
        # If the driver declares no text encoders, text encoding is handled
        # inside forward_pass — return None so the training loop passes it through.
        if not self.driver.get_text_encoders():
            return None
        return self.driver.encode_text(captions, dtype)

    def forward_pass(
        self,
        noisy_input: torch.Tensor,
        timesteps: torch.Tensor,
        text_embeddings: torch.Tensor,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        """Run the denoising model forward pass.  Delegates to the family driver."""
        return self.driver.forward_pass(noisy_input, timesteps, text_embeddings, batch)

    def compute_target(
        self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Compute the training target for the loss function.

        Default: flow-matching velocity ``noise - latents``.  Auto-delegates to
        ``driver.compute_target`` when the driver meaningfully overrides it
        (e.g. SDXL epsilon-prediction ``return noise``).
        """
        fn = self._driver_hook_override("compute_target")
        if fn is not None:
            return fn(latents, noise, timesteps)
        return noise - latents

    def sample_timesteps(
        self, batch_size: int, latents: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Sample timesteps for this batch.

        Default: flow-matching continuous [0,1] via ``TimestepSampler``.  Auto-
        delegates to ``driver.sample_timesteps`` when the driver meaningfully
        overrides it (e.g. SDXL discrete uniform, wan22 expert-truncated),
        injecting the driver-signature ``device``/``config`` and forwarding the
        training ``progress`` fraction only to drivers whose signature declares
        it (boogu-style).

        Returns:
            Timestep tensor on ``self.device``.
        """
        fn = self._driver_hook_override("sample_timesteps")
        if fn is not None:
            kwargs: dict[str, Any] = {"latents": latents}
            if driver_hook_accepts_kwarg(
                type(self.driver), "sample_timesteps", "progress"
            ):
                max_steps = getattr(self, "max_train_steps", 1)
                kwargs["progress"] = getattr(self, "global_step", 0) / max(max_steps, 1)
            return fn(batch_size, self.device, self.config, **kwargs)

        from app.engine.strategies.timestep_sampling import TimestepSampler

        mode = self.config.get("timestep_sampling", "logit_normal")
        max_steps = getattr(self, "max_train_steps", 1)
        progress = getattr(self, "global_step", 0) / max(max_steps, 1)
        return TimestepSampler.sample_scaled(
            mode,
            batch_size,
            self.device,
            self.config,
            latents=latents,
            progress=progress,
        )

    def add_noise(
        self,
        latents: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Add noise to latents at the given timesteps.

        Default: the shared :class:`NoiseInterpolation` component.  Auto-
        delegates to ``driver.add_noise`` when the driver meaningfully overrides
        it (e.g. SDXL DDPM, ltx2/kandinsky i2v frame-0 pin, wan flow-match lerp)
        — curing the historical i2v-frame-0 clobber without a trainer override.
        """
        fn = self._driver_hook_override("add_noise")
        if fn is not None:
            return fn(latents, noise, timesteps)
        return self.noise_interpolation.add_noise(latents, noise, timesteps)

    def prepare_noise_for_training(self, noise: torch.Tensor) -> torch.Tensor:
        """Prepare noise for the forward diffusion process.

        Delegates to ``driver.prepare_noise`` which by default calls
        ``prepare_latents``.  Override for families where noise must
        live in a different space (e.g. Flux2 where latents are
        BN-normalized but noise must stay raw N(0,1)).
        """
        return self.driver.prepare_noise(noise)

    def noise_fraction(self, timesteps: torch.Tensor) -> torch.Tensor:
        """The noise fraction sigma in ``[0, 1]`` (1 = pure noise) of each of ``timesteps``,
        on this family's own clock (0-1000, sigma itself, or ``1 - sigma``).

        Contrastive guidance's ``sigma`` schedule reads it. The base pipeline does not know a
        family's clock, so it raises; ``setup()`` refuses the ``sigma`` schedule for a family
        that does not implement it (``constant`` needs no sigma)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement noise_fraction(timesteps): its clock is unknown"
        )

    def compute_loss_weight(self, timesteps: torch.Tensor) -> torch.Tensor | None:
        """Optionally return per-sample loss weights (e.g. Min-SNR gamma).

        Default implementation returns ``None`` (uniform weighting).
        Override in family trainers that support SNR-based weighting.

        Args:
            timesteps: The sampled timesteps for this batch.

        Returns:
            Weight tensor [B] or None.
        """
        return None

    def _compute_step_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        timesteps: torch.Tensor,
        batch: dict[str, Any],
        grad_accum: int,
    ) -> torch.Tensor:
        """Compute loss for one gradient-accumulation step.

        Default: weighted MSE between ``pred`` and ``target``, scaled by
        ``1/grad_accum``.  Override in family trainers that bypass the
        latent/noise pipeline and compute their own recipe loss (e.g.
        HiDream-O1's pixel-space velocity loss computed inside
        ``forward_pass`` / ``compute_loss``).

        Args:
            pred: Model prediction from ``forward_pass``.
            target: Training target from ``compute_target``.
            timesteps: Sampled timesteps.
            batch: Full batch dict.
            grad_accum: Gradient accumulation steps (used for scaling).

        Returns:
            Scalar loss tensor, already divided by ``grad_accum``.
        """
        loss_weight = self.compute_loss_weight(timesteps)
        # A noise sampler's importance weight (band_table, fixed_target), per item.
        draw = batch.get("noise_draw") if isinstance(batch, dict) else None
        noise_weight = getattr(draw, "weight", None)
        if noise_weight is not None:
            noise_weight = noise_weight.to(device=pred.device, dtype=torch.float32)
            loss_weight = noise_weight if loss_weight is None else loss_weight * noise_weight
        if loss_weight is not None:
            loss = F.mse_loss(pred.float(), target.float(), reduction="none")
            loss = loss.mean(dim=list(range(1, len(loss.shape)))) * loss_weight
            loss = loss.mean()
        else:
            loss = F.mse_loss(pred.float(), target.float())

        return loss / grad_accum

    def build_batch_extra(self, items: list[dict]) -> dict[str, Any]:
        """Add family-specific data to the batch dict.

        Default returns empty dict.  Auto-delegates to
        ``driver.build_batch_extra`` when the driver meaningfully overrides it
        (e.g. SDXL time_ids).
        """
        fn = self._driver_hook_override("build_batch_extra")
        if fn is not None:
            return fn(items)
        return {}

    def prepare_latents_for_training(self, latents: torch.Tensor) -> torch.Tensor:
        """Transform latents before noise is added.

        Delegates to ``driver.prepare_latents`` for family-specific
        packing (Flux) or reshaping.
        """
        return self.driver.prepare_latents(latents)

    def _attach_conditioning(
        self, batch: dict[str, Any], latents: torch.Tensor
    ) -> None:
        """Stash pre-noise conditioning (e.g. i2v first-frame latent) into *batch*.

        Called in the train loop after the clean latents are loaded/flipped and
        BEFORE noising, so families can capture a clean conditioning frame.
        Delegates to ``driver.attach_conditioning`` when present; default no-op.
        """
        fn = getattr(self.driver, "attach_conditioning", None)
        if callable(fn):
            fn(batch, latents)

    def on_epoch_end(self, epoch: int) -> None:
        """Hook called at the end of each virtual epoch.

        Override for family-specific epoch-end work.
        Default is a no-op — TE unloading is handled in the init
        sequence via ``_pre_cache_text_embeddings`` → ``_offload_text_encoders``.
        """

    def _create_sampler(self):
        """Create a family-specific sampler for generating images during training.

        Returns ``None`` if sampling is disabled or unsupported.
        Override in families that support sampling.
        """
        return None

    def get_te_cache(self) -> dict[str, dict[str, torch.Tensor]] | None:
        """Return text embedding caches for checkpoint persistence.

        Default returns ``{"te": self.text_cache}`` if ``text_cache`` is
        non-empty.  Auto-delegates to ``driver.get_te_cache`` when the driver
        meaningfully overrides it (multi-cache families).  Note the existing
        multi-cache families (Flux1 ``t5`` + ``clip_pooled``, SDXL ``prompt`` +
        ``pooled``) override this on the TRAINER — those trainer overrides win
        over both this default and any driver override.
        """
        fn = self._driver_hook_override("get_te_cache")
        if fn is not None:
            return fn()
        if hasattr(self, "text_cache") and self.text_cache:
            return {"te": dict(self.text_cache)}
        return None

    def set_te_cache(self, caches: dict[str, dict[str, torch.Tensor]]) -> None:
        """Restore text embedding caches from a loaded checkpoint.

        Default restores ``caches["te"]`` into ``self.text_cache`` (with a
        legacy ``"t5"`` fallback).  Auto-delegates to ``driver.set_te_cache``
        when the driver meaningfully overrides it.
        """
        fn = self._driver_hook_override("set_te_cache")
        if fn is not None:
            fn(caches)
            return
        te_data = caches.get("te") or caches.get("t5")
        if te_data:
            self.text_cache = te_data
            self.logger.info(
                "te_cache_restored",
                entries=len(self.text_cache),
            )

    # ── Setup ────────────────────────────────────────────────────────────

    def _apply_run_seed(self) -> None:
        """config['seed'] (when set) seeds python/torch/CUDA so runs are
        reproducible — ss_seed metadata already advertises it (saver_base
        :149). Unset seed keeps the current nondeterministic behavior.

        OPT-IN: called first thing in :meth:`setup`, before any RNG
        consumer runs (inventory shuffle / bucket order in the train loop,
        caption-dropout draws in ``prepare_data``) — this is Phase A, the
        very first trainer method the orchestrator awaits (``run_trainer.py``
        calls ``setup()`` before ``load_model()``/``prepare_data()``), so
        seeding here reaches every downstream ``random``/``torch`` draw for
        the run. Absent/empty seed must NOT raise and must NOT touch global
        RNG state — existing unseeded configs keep today's behavior exactly.

        ``config["seed"]`` is an untyped dict entry (no Pydantic-typed
        run-level ``seed`` field validates it upstream), so a stray value
        from a legacy job config or a hand-edited/imported template is a
        reachable input. Seeding is an OPT-IN reproducibility nicety — it
        must never be the reason a training run cannot start. A value that
        cannot be interpreted as an integer (a non-numeric string, whitespace,
        a float-shaped string like ``"12.5"``) is REJECTED with a warning
        naming the offending value and the run proceeds UNSEEDED, exactly as
        if no seed were configured — never a crash. Rejecting a float-shaped
        string rather than truncating it is deliberate: truncating would
        silently collapse visibly distinct configured values (``"12.5"`` vs
        ``"12.9"``) onto the same seed, a worse surprise than an unseeded run.
        """
        seed = self.config.get("seed")
        if seed in (None, ""):
            return
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            self.logger.warning(
                "run_seed_invalid_ignored",
                configured_seed=seed,
                error=str(exc),
            )
            return
        random.seed(seed)
        torch.manual_seed(seed)  # also seeds CUDA (torch.cuda.manual_seed_all)
        self.logger.info("run_seed_applied", seed=seed)

    async def setup(self):
        """Initialize loader, saver, and family state.

        The definition's family timestep defaults go into the config first, so every family draws
        from the config alone: a value the job carries is kept, a missing one is the family's.
        """
        from app.engine.strategies.timestep_sampling import apply_family_timestep_defaults

        definition = getattr(self, "definition", None)
        if definition is not None:
            apply_family_timestep_defaults(definition, self.config)
        self._apply_run_seed()
        self.logger.info("setting_up_pipeline", family=self.__class__.__name__)
        self.ema_handler: EMAHandler | None = None
        self.text_cache: dict[str, torch.Tensor] = {}
        self._te_unloaded = False
        # Before the family: a dual-expert family builds its router in _setup_family and reads it.
        self._setup_noise_sampler()
        self._setup_family()
        self._setup_distillation()

    # ── Opt-in noise sampler ─────────────────────────────────────────────

    def _noise_family_name(self) -> str:
        definition = getattr(self, "definition", None)
        return getattr(definition, "family", None) or getattr(self, "family_name", None) or type(self).__name__

    def noise_sampler_config_refusal(self) -> str | None:
        """Why the config alone rules the configured noise sampler out for this family, or None.

        ``setup()`` runs before the scheduler exists, so only the config decides here; a clock
        that cannot be measured is refused at the first draw (``noise_clock_for``)."""
        from app.engine.strategies.timestep_keys import noise_sampler_name, noise_sampler_objective

        if (
            noise_sampler_name(self.config) == "band_table"
            and noise_sampler_objective(self.config) == "fixed_target"
            and not _applies_noise_weight(type(self))
        ):
            return (
                f"band_table_objective fixed_target: the {self._noise_family_name()} family computes "
                "its own step loss and does not apply the importance weight"
            )
        return None

    def _setup_noise_sampler(self) -> None:
        """Build the configured opt-in noise sampler (None when ``noise_sampler`` is off).

        With a sampler on, every training draw is the sampler's, mapped to this family's clock;
        the family's own ``sample_timesteps`` (``timestep_sampling``) is not called."""
        from app.engine.strategies.noise_samplers import make_noise_sampler
        from app.engine.strategies.timestep_keys import noise_sampler_name, noise_sampler_objective

        self.noise_sampler = None
        name = noise_sampler_name(self.config)
        if name == "off":
            return
        refusal = self.noise_sampler_config_refusal()
        if refusal is not None:
            raise ValueError(f"noise_sampler {name} is unavailable: {refusal}")
        bands = int(self.config.get("validation_timestep_bands") or _DEFAULT_BANDS)
        try:
            self.noise_sampler = make_noise_sampler(self.config, band_count=bands, seed=_config_seed(self.config))
        except ValueError as exc:
            raise ValueError(f"noise_sampler {name} is unavailable for the {self._noise_family_name()} family: {exc}") from exc
        message = (
            f"Noise sampler {name} ({noise_sampler_objective(self.config)}) replaces timestep_sampling "
            f"{self.config.get('timestep_sampling')!r}: every draw is the sampler's, on the family's measured clock"
        )
        self.logger.info(
            "noise_sampler_replaces_timestep_sampling",
            sampler=name,
            objective=noise_sampler_objective(self.config),
            timestep_sampling=self.config.get("timestep_sampling"),
        )
        log_writer = getattr(self, "_log_writer", None)
        if log_writer:
            log_writer.log(message)

    def _setup_distillation(self) -> None:
        """Resolve the job's distillation handling against the definition, and fetch and
        verify the training adapter when it is in play, before any weight loads.

        ``run_trainer.py`` awaits ``setup()`` before ``load_model()``, so a handling the
        definition does not allow, a missing adapter file or a wrong sha256 refuses the job
        before the transformer or the text encoder loads. ``_apply_peft`` only attaches the
        file verified here. A definition without a ``distillation`` block resolves to
        ``none`` and nothing else happens."""
        from app.engine.core import training_adapter
        from app.engine.core.definitions import ResolvedDistillation, resolve_distillation

        definition = getattr(self, "definition", None)
        self.distillation = (
            resolve_distillation(definition, self.config) if definition is not None
            else ResolvedDistillation("none", None, None)
        )
        if (
            self.distillation.uses_contrastive_guidance
            and self.distillation.guidance_schedule == "sigma"
            and type(self).noise_fraction is PipelineBaseMixin.noise_fraction
        ):
            raise ValueError(
                f"{type(self).__name__}: distillation_guidance_schedule='sigma' needs the family's "
                "noise_fraction(timesteps), which it does not implement; use the constant schedule"
            )
        self._training_adapter_path = None
        self._training_adapter_key_map = None
        if self.distillation.uses_adapter:
            spec = definition.distillation.training_adapter
            self._training_adapter_key_map = training_adapter.family_key_map(definition)
            self._training_adapter_path = training_adapter.fetch_verified(spec)
        if self.distillation.handling != "none":
            self.logger.info(
                "distillation_handling",
                handling=self.distillation.handling,
                guidance_scale=self.distillation.guidance_scale,
                guidance_schedule=self.distillation.guidance_schedule,
                training_adapter=self._training_adapter_path,
            )

    @abstractmethod
    def _setup_family(self) -> None:
        """Set ``self.loader`` and ``self.saver`` for this family."""

    # ── Component Accessors ──────────────────────────────────────────────

    def _resolve_loading_dtype(self) -> torch.dtype:
        """Resolve the dtype for initial model loading.

        SDXL loads in fp32 (AMP GradScaler requires fp32 params/grads).
        Flux loads in bf16 (always uses bf16 autocast, no scaler).
        Families can override.
        """
        prec = self.config.get("mixed_precision", "fp16")
        if prec == "bf16":
            return torch.bfloat16
        return torch.float32

    def _assign_components(self) -> None:
        """Wire loaded components to the driver and set trainer aliases.

        The driver is the single owner of component references.
        Trainer-level aliases (``self.transformer``, ``self.vae``) are
        kept for backward compatibility with pipeline mixins that
        access them directly (e.g. ``_freeze_all``, ``_offload_vae``).

        Family trainers may override to add extra setup (e.g. caching
        architecture params) but **must** call ``super()._assign_components()``.
        """
        self.driver.assign_components(self.components)

        # Set common trainer aliases from driver — pipeline mixins use these.
        # Skip attributes defined as @property on the subclass (e.g.
        # QwenImageTrainer.transformer is a read-only property).
        for attr in ("transformer", "vae", "text_encoder", "tokenizer"):
            if isinstance(getattr(type(self), attr, None), property):
                continue
            setattr(self, attr, getattr(self.driver, attr, None))

    def _get_primary_model(self) -> nn.Module:
        """Return the primary trainable model.  Delegates to the family driver."""
        return self.driver.get_primary_model()

    def _get_text_encoders(self) -> dict[str, nn.Module]:
        """Return text encoder(s) as ``{name: module}``.  Delegates to the family driver."""
        return self.driver.get_text_encoders()

    def _freeze_all(self) -> None:
        """Freeze every component."""
        model = self._get_primary_model()
        if model is not None:
            model.requires_grad_(False)
        vae = self.components.get("vae")
        if vae is not None:
            vae.requires_grad_(False)
        for te in self._get_text_encoders().values():
            te.requires_grad_(False)
        self.logger.info("all_components_frozen")

    def _apply_quantization(self) -> None:
        """Apply quantization to frozen components (Unet, TEs).

        Called implicitly by the pipeline after setup but before training loops.
        """
        from app.engine.factories.quantization import QuantizationFactory

        scheme = self.config.get("quantization", "none")
        backend = self.config.get("quantization_backend", "auto")
        if scheme in ("none", "bf16"):
            return

        self.logger.info("applying_quantization", scheme=scheme)

        # Quantize Primary Model
        model = self._get_primary_model()
        if model is not None and not next(model.parameters()).requires_grad:
            quantized_model = QuantizationFactory.quantize(
                model, scheme, backend_name=backend, device=str(self.device)
            )
            self._update_primary_model(quantized_model)

        # Quantize Text Encoders
        te_quant_scheme = self.config.get("te_quantization", "none")
        te_backend = self.config.get("te_quantization_backend", "auto")
        if te_quant_scheme not in ("none", "bf16"):
            for name, te in self._get_text_encoders().items():
                if not next(te.parameters()).requires_grad:
                    quantized_te = QuantizationFactory.quantize(
                        te,
                        te_quant_scheme,
                        backend_name=te_backend,
                        device=str(self.device),
                    )
                    self.components[name] = quantized_te
                    if hasattr(self, name):
                        setattr(self, name, quantized_te)

    def _update_primary_model(self, new_model: nn.Module) -> None:
        """Update primary model reference after quantization or PEFT wrapping."""
        self.components["unet"] = new_model
        # Subclass may also set self.model, self.unet, etc.
        if hasattr(self, "model"):
            self.model = new_model
        if hasattr(self, "unet"):
            self.unet = new_model
