"""Archetype-based capability + defaults templates for model families.

A model family declares an `archetype` (and optional `capability_overrides`).
The archetype is the generic template; per-model YAML `defaults` and per-family
overrides layer on top. This is the single machine-readable source the Training
UI reads to decide which config fields to show and what defaults to pre-fill.
Additive only — it changes nothing about how jobs actually train.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict

from app.engine.models.base import BaseTrainingConfig
from app.engine.strategies.timestep_keys import CONTROLLER_KEYS


@dataclass(frozen=True)
class Archetype:
    id: str
    has_vae: bool
    has_external_te: bool
    latent_cache: bool
    te_cache: bool
    supports_train_te: bool
    supports_te_quantization: bool
    supports_block_swap: bool
    # ── Video capability flags ───────────────────────────────────────────
    # Default False on EVERY archetype so ``asdict(arch)`` carries them for all
    # families. ``build_field_visibility`` defaults a *missing* flag to True
    # (shown); making these part of the base caps with default False means
    # image families (which never flip them) HIDE the video fields, while the
    # video families' ``capability_overrides`` flip the relevant ones True.
    is_video: bool = False
    has_audio: bool = False
    dual_expert: bool = False
    has_image_encoder: bool = False
    # ── Audio-generation capability flags ────────────────────────────────
    # ``is_audio_family``: this family's PRIMARY modality is audio (ACE-Step
    # 1.5) — distinct from ``has_audio`` (a VIDEO family whose clips carry an
    # audio TRACK, e.g. LTX-2). Default False on every archetype so only an
    # audio family's ``capability_overrides`` flips it.
    # ``supports_spatial_resolution``: default True (every image/video family
    # has width/height buckets); an audio family flips this False to hide the
    # resolution/bucketing fields (audio has no spatial dimension).
    is_audio_family: bool = False
    supports_spatial_resolution: bool = True
    # ── Dual-clock flow matching / CFG-augmented training ────────────────
    # ``supports_dual_sigma_shift``: the family maps ONE timestep draw through
    # two coupled sigma schedules (video + audio) and exposes both shifts as
    # run-config keys (minimax_h3). ``supports_cfg_augmentation``: the family
    # trains on the guidance-rearranged output ``cfg_augment_scale`` selects
    # (ECOSYSTEM §6 reserved names). Both default False on every archetype so
    # only a definition's ``capability_overrides`` flips them.
    supports_dual_sigma_shift: bool = False
    supports_cfg_augmentation: bool = False
    # ``supports_keyframe_marker``: the transformer owns a keyframe embedding the
    # ``keyframe_marker`` option applies to the first latent frame (LTX-2.5).
    # Default False on every archetype so only a definition's
    # ``capability_overrides`` flips it.
    supports_keyframe_marker: bool = False
    # ── Engine fields a family may not apply (LANE-168, ECOSYSTEM §5 names) ──
    # ``supports_min_snr``: the trainer weights its loss by Min-SNR(gamma) — only
    # sdxl's ``compute_loss_weight`` reads ``min_snr_gamma``, so default False.
    # ``supports_noise_offset``: the shared loop's ``make_training_noise`` reaches
    # the model (default True; hidream_o1 draws its own patch-space noise).
    # ``supports_flow_timestep_sampling``: the trainer draws its timesteps through
    # the shared ``TimestepSampler`` (default True; sdxl's discrete uniform draw
    # reads none of the ``FLOW_TIMESTEP_FIELDS``).
    supports_min_snr: bool = False
    supports_noise_offset: bool = True
    supports_flow_timestep_sampling: bool = True
    # ``supports_radc_resolution``: radc's resolution term (``radc_res_influence``) can act on
    # this model's latents (default True; hidream_o1's pixel patches and ace_step15's 3D audio
    # latents carry no grid for it). Always False where flow timestep sampling is off.
    supports_radc_resolution: bool = True
    config_defaults: dict = field(default_factory=dict)


LATENT_DIFFUSION = Archetype(
    id="latent_diffusion",
    has_vae=True,
    has_external_te=True,
    latent_cache=True,
    te_cache=True,
    supports_train_te=False,  # SDXL overrides to True via capability_overrides
    supports_te_quantization=True,
    supports_block_swap=True,
    # Video flags default False — flipped per-family via capability_overrides
    # (wan21/wan22/ltx2 set is_video; ltx2 has_audio; wan22 dual_expert; etc.).
    is_video=False,
    has_audio=False,
    dual_expert=False,
    has_image_encoder=False,
    config_defaults={"resolution": 1024, "scheduler": "euler_a", "learning_rate": 1e-5},
)

UNIFIED_TRANSFORMER = Archetype(
    id="unified_transformer",
    has_vae=False,
    has_external_te=False,
    latent_cache=False,
    te_cache=False,
    supports_train_te=False,
    supports_te_quantization=False,
    supports_block_swap=False,
    # Video flags default False — no unified-transformer video family exists yet.
    is_video=False,
    has_audio=False,
    dual_expert=False,
    has_image_encoder=False,
    config_defaults={"resolution": 1024, "scheduler": "euler_a", "learning_rate": 5e-6},
)

# Pixel-space DiT with a STANDALONE text encoder (prx_pixel): differs from
# unified_transformer (hidream_o1) exactly on the TE axis — there IS an
# external TE, so its embeddings are disk-cacheable and it can be offloaded,
# while VAE/latent-cache/low_vram remain meaningless (no VAE at all).
PIXEL_TRANSFORMER = Archetype(
    id="pixel_transformer",
    has_vae=False,
    has_external_te=True,
    latent_cache=False,
    te_cache=True,
    supports_train_te=False,
    supports_te_quantization=False,
    supports_block_swap=False,
    # Video flags default False — no pixel-transformer video family exists.
    is_video=False,
    has_audio=False,
    dual_expert=False,
    has_image_encoder=False,
    config_defaults={"resolution": 1024, "scheduler": "euler_a", "learning_rate": 1e-4},
)

ARCHETYPES: dict[str, Archetype] = {
    a.id: a for a in (LATENT_DIFFUSION, UNIFIED_TRANSFORMER, PIXEL_TRANSFORMER)
}

# Every flow-matching timestep field of the run-config schema, DERIVED from it (in
# schema order) so a sub-field added later is gated with the rest, never silently
# shown to a family that ignores it: the mode itself plus every parameter one of
# the ``TimestepSampler`` modes reads.
_FLOW_TIMESTEP_NAMES = frozenset({"timestep_sampling", "timestep_uniform_prob", "mode_scale", "fixed_sigmas"})
_FLOW_TIMESTEP_PREFIXES = ("radc_", "flux_shift_", "model_shift_", "logit_normal_")
# Named like the curriculum but no timestep-sampling parameter: it moves the band table of the
# opt-in noise sampler, which every family's measured clock takes.
NOT_FLOW_TIMESTEP = frozenset(CONTROLLER_KEYS)
FLOW_TIMESTEP_FIELDS: tuple[str, ...] = tuple(
    name
    for name in BaseTrainingConfig.model_fields
    if (name in _FLOW_TIMESTEP_NAMES or name.startswith(_FLOW_TIMESTEP_PREFIXES)) and name not in NOT_FLOW_TIMESTEP
)

# The run-config fields of distillation handling, shown only for a definition that declares a
# ``distillation`` block (``supports_distillation_handling``, set per definition below).
DISTILLATION_FIELDS: tuple[str, ...] = (
    "distillation_handling",
    "distillation_guidance_scale",
    "distillation_guidance_schedule",
)

# Maps a config field -> the capability flag that gates it + a human reason.
_FIELD_RULES: list[tuple[str, str, str]] = [
    ("cache_latents", "has_vae", "pixel-space model — no VAE/latents to cache"),
    ("low_vram", "has_vae", "no VAE to offload"),
    (
        "cache_text_embeddings",
        "te_cache",
        "text encoding is part of the unified forward pass",
    ),
    ("unload_text_encoder", "has_external_te", "no standalone text encoder"),
    (
        "train_text_encoder",
        "supports_train_te",
        "no trainable text encoder for this family",
    ),
    ("te_quantization", "supports_te_quantization", "no standalone text encoder"),
    (
        "te_quantization_backend",
        "supports_te_quantization",
        "no standalone text encoder",
    ),
    (
        "block_swap_config",
        "supports_block_swap",
        "no block topology declared for this family",
    ),
    # Paired edit models (control_inputs > 0): geometric augmentation breaks
    # control/target pixel correspondence, masked variants are mutually
    # exclusive with paired training, and control_resolution only applies here.
    (
        "h_flip",
        "supports_augmentation",
        "paired edit training — flip augmentation breaks control/target correspondence",
    ),
    (
        "v_flip",
        "supports_augmentation",
        "paired edit training — flip augmentation breaks control/target correspondence",
    ),
    (
        "masking_enabled",
        "supports_masking_variants",
        "masked variants are mutually exclusive with paired edit training",
    ),
    (
        "control_resolution",
        "is_edit",
        "control resolution only applies to paired edit models",
    ),
    # ── Video fields (gated by the video capability flags) ───────────────
    # ``is_video`` / ``has_audio`` / ``dual_expert`` default False on every
    # archetype (see Archetype), so these are HIDDEN for image families and
    # only SHOWN once a video family's capability_overrides flip the flag.
    ("num_frames", "is_video", "image model — no video frames"),
    ("target_fps", "is_video", "image model — no video frames"),
    ("video_mode", "is_video", "image model — no video frames"),
    ("i2v_image_dropout", "is_video", "image model — no video frames"),
    (
        "first_frame_conditioning_probability",
        "is_video",
        "image model — no i2v conditioning",
    ),
    ("keyframe_marker", "supports_keyframe_marker", "this model has no keyframe embedding"),
    ("train_audio", "has_audio", "this model has no audio modality"),
    ("audio_loss_weight", "has_audio", "this model has no audio modality"),
    # ── Dual-clock flow matching + CFG augmentation (minimax_h3) ──────────
    (
        "sigma_shift_video",
        "supports_dual_sigma_shift",
        "this model has a single flow-matching clock — no per-stream sigma shift",
    ),
    (
        "sigma_shift_audio",
        "supports_dual_sigma_shift",
        "this model has a single flow-matching clock — no per-stream sigma shift",
    ),
    (
        "cfg_augment_scale",
        "supports_cfg_augmentation",
        "this model does not train on the guidance-rearranged output",
    ),
    (
        "expert_mode",
        "dual_expert",
        "single-transformer model — no expert routing",
    ),
    (
        "expert_swap_mode",
        "dual_expert",
        "single-transformer model — no expert routing",
    ),
    (
        "expert_switch_interval",
        "dual_expert",
        "single-transformer model — no expert routing",
    ),
    # ── Temporal sampling (Phase 1) — video-only, same gate as num_frames ──
    ("temporal_coverage", "is_video", "image model — no temporal windows"),
    ("window_overlap", "is_video", "image model — no temporal windows"),
    ("max_windows", "is_video", "image model — no temporal windows"),
    ("frame_stride", "is_video", "image model — no video frames to stride"),
    ("sliding_max_clip_seconds", "is_video", "image model — no temporal windows"),
    ("still_resolutions", "is_video", "image model — no still/video split"),
    # ── Spatial resolution/bucketing (hidden for audio families) ─────────
    (
        "resolutions",
        "supports_spatial_resolution",
        "audio model — no spatial resolution/buckets",
    ),
    (
        "bucketing_mode",
        "supports_spatial_resolution",
        "audio model — no spatial resolution/buckets",
    ),
    # ── Audio fields (gated by is_audio_family; hidden on every other family) ──
    ("duration_s", "is_audio_family", "this model has no audio-generation modality"),
    ("genre_ratio", "is_audio_family", "this model has no audio-generation modality"),
    # ── Engine fields a family does not apply (LANE-168) ─────────────────
    (
        "min_snr_gamma",
        "supports_min_snr",
        "Min-SNR loss weighting applies to SDXL only",
    ),
    (
        "noise_offset",
        "supports_noise_offset",
        "this model draws its own patch-space noise — no noise offset",
    ),
    *(
        (
            name,
            "supports_flow_timestep_sampling",
            "this model draws a discrete uniform timestep — no flow-matching timestep sampling",
        )
        for name in FLOW_TIMESTEP_FIELDS
    ),
    # A second rule on one flow field: shown only where both rules hold (the first that hides wins).
    (
        "radc_res_influence",
        "supports_radc_resolution",
        "this model's latents carry no grid for the radc resolution term",
    ),
    # ── Distillation handling (a definition's ``distillation`` block) ─────
    *(
        (name, "supports_distillation_handling", "this model is not distilled — it trains without a distillation handling")
        for name in DISTILLATION_FIELDS
    ),
]


def build_field_visibility(caps) -> dict[str, dict]:
    """caps: an Archetype OR a merged-capabilities dict. Returns
    {field: {"supported": bool, "reason"?: str}} for every gated field.

    A field with more than one rule is shown only when every rule holds; the first rule that
    hides it gives the reason."""
    flags = caps if isinstance(caps, dict) else asdict(caps)
    out: dict[str, dict] = {}
    for field_name, flag, reason in _FIELD_RULES:
        if not out.get(field_name, {}).get("supported", True):
            continue
        supported = bool(flags.get(flag, True))
        entry: dict = {"supported": supported}
        if not supported:
            entry["reason"] = reason
        out[field_name] = entry
    return out


def _coerce_number(value):
    """Coerce a numeric-looking string default to int/float.

    PyYAML 1.1 keeps unsigned-exponent scalars like ``1e-4`` as *strings*
    (it requires ``1.0e-4`` to parse a float).  The UI descriptor must
    expose ``learning_rate`` etc. as real numbers, so normalize here
    without mutating the source YAML.
    """
    if not isinstance(value, str):
        return value
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _timestep_defaults(definition) -> dict:
    """The form defaults a definition's family timestep default implies.

    ``family_timestep_defaults`` is the one source: the definition's ``timestep.*`` keys and the
    timestep keys of its ``defaults`` block, refused when they disagree. Every job gets the same
    values in the shared ``setup()`` (``apply_family_timestep_defaults``), so the job default and
    the form default are one value, never two that can drift apart.
    """
    from app.engine.strategies.timestep_sampling import family_timestep_defaults

    return family_timestep_defaults(definition)


def _distillation_descriptor(definition) -> dict | None:
    """What the Training form needs to offer a definition's distillation handling, or None
    for a definition that is not distilled: the handlings it allows (in display order), the
    default one, the guidance target each guidance handling starts from, and the schedules."""
    from app.engine.core.definitions import DEFAULT_GUIDANCE_SCHEDULE, GUIDANCE_SCHEDULES, DistillationSpec

    spec = getattr(definition, "distillation", None)
    if not isinstance(spec, DistillationSpec):
        return None
    handlings = spec.allowed_handlings()
    return {
        "step": spec.step,
        "guidance": spec.guidance,
        "handlings": handlings,
        "default_handling": spec.default_handling,
        "has_training_adapter": spec.training_adapter is not None,
        "guidance_scale_defaults": {
            h: spec.default_guidance_scale(h) for h in handlings if h in ("contrastive_guidance", "both")
        },
        "guidance_schedules": list(GUIDANCE_SCHEDULES),
        "guidance_schedule_defaults": {
            h: spec.default_guidance_schedule(h) for h in handlings if h in ("contrastive_guidance", "both")
        },
        # The default handling's schedule (constant when it has no guidance).
        "default_guidance_schedule": spec.default_guidance_schedule(spec.default_handling) or DEFAULT_GUIDANCE_SCHEDULE,
    }


def _distillation_defaults(descriptor: dict | None) -> dict:
    """The form defaults of a distilled definition: its default handling and that handling's
    schedule (constant without guidance), and the guidance target when it uses guidance."""
    if descriptor is None:
        return {}
    handling = descriptor["default_handling"]
    out = {"distillation_handling": handling, "distillation_guidance_schedule": descriptor["default_guidance_schedule"]}
    scale = descriptor["guidance_scale_defaults"].get(handling)
    if scale is not None:
        out["distillation_guidance_scale"] = scale
    return out


def resolve_capabilities(definition) -> dict:
    """Merge archetype template -> per-model YAML defaults -> family capability
    overrides into the descriptor the Training UI consumes. Additive/read-only."""
    from app.engine.models.registry import registry

    family_cls = registry.get_family_class(definition.family)
    arch = ARCHETYPES[family_cls.archetype]
    caps = {k: v for k, v in asdict(arch).items() if k not in ("id", "config_defaults")}
    caps.update(getattr(family_cls, "capability_overrides", {}))

    # Per-DEFINITION capability overrides, merged after the family-level ones.
    # A family may ship definitions that disagree on a flag the family-level
    # mapping can't distinguish (e.g. bernini_r's 1.3B single-expert vs 14B
    # MoE ``dual_expert``) — the definition's own ``capability_overrides``
    # (a plain dict, same shape as the family-level one) wins. Generic merge:
    # no special-case key knowledge lives here, unlike the dual_expert-only
    # promotion this replaced.
    caps.update(getattr(definition, "capability_overrides", None) or {})
    # No resolution term without flow timestep sampling: one value a reader can trust.
    caps["supports_radc_resolution"] = bool(caps.get("supports_radc_resolution", True)) and bool(
        caps.get("supports_flow_timestep_sampling", True))

    # Opt-in (architecture_params ``sampling.seed_prompt_defaults``, default false): the training
    # form seeds a NEW sample-prompt row from this definition's own sampling defaults; every other
    # definition keeps the fixed 20 / 3.5 / 1024 rows.
    arch_params = getattr(definition, "architecture_params", None) or {}
    caps["seed_prompt_defaults"] = bool(arch_params.get("sampling.seed_prompt_defaults", False))

    # Paired edit conditioning (per-definition, not per-archetype). Surface
    # control_inputs + an ``is_edit`` flag and the derived gates the field
    # rules consume (augmentation/masking are disabled for edit models).
    control_inputs = int(getattr(definition, "control_inputs", 0) or 0)
    is_edit = control_inputs > 0
    caps["control_inputs"] = control_inputs
    caps["is_edit"] = is_edit
    # Audio families have no pixels to flip/mask — fold is_audio_family into
    # the same gates as paired-edit models (both already hide h_flip/v_flip/
    # masking_enabled via these two flags; single-flag field rules can't AND
    # two conditions, so the OR of "don't apply" lives here instead).
    is_audio = bool(caps.get("is_audio_family", False))
    caps["supports_augmentation"] = not is_edit and not is_audio
    caps["supports_masking_variants"] = not is_edit and not is_audio

    distillation = _distillation_descriptor(definition)
    caps["supports_distillation_handling"] = distillation is not None
    if distillation is not None:
        caps["distillation"] = distillation

    merged = {
        **arch.config_defaults,
        **(definition.defaults or {}),
        **_timestep_defaults(definition),
        **_distillation_defaults(distillation),
    }
    defaults = {k: _coerce_number(v) for k, v in merged.items()}
    return {
        "archetype": arch.id,
        "capabilities": caps,
        "field_visibility": build_field_visibility(caps),
        "defaults": defaults,
    }
