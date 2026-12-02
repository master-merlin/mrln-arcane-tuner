"""Pre-training VRAM estimation utility.

Calculates expected GPU memory consumption for a training run *before*
any weights are loaded.  The estimate is intentionally conservative
so users see a worst-case budget.

Usage::

    from app.engine.utils.vram_estimator import VRAMEstimator
    report = VRAMEstimator.estimate(definition, config)
    # report.fits  → True / False
    # report.peak_mb  → worst-case peak VRAM in MB
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.engine.utils.cost_model import batch_of, optimizer_of, rank_of, scalar_resolution_of

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Well-known model sizes (B params) — used when introspection is unavailable
# ---------------------------------------------------------------------------
# NOTE: a definition YAML's ``model_size_mb`` is authoritative when present —
# the estimator prefers it; this table is the fallback-only path. (Several
# families currently ship an empty/zero ``model_size_mb``, so for those the
# fallback is what actually drives the estimate.)
#
# Provenance (audit FAM-7, 2026-07): the six entries added for ideogram4,
# krea2, ltx2, microsoft_lens, wan21, and wan22 were derived by instantiating
# each family's vendored transformer/text-encoder config on the meta device
# (no weights loaded) and counting parameters — microsoft_lens is the
# exception, calibrated instead from its definition's real on-disk
# ``model_size_mb`` (size_mb / 2 bytes-per-param for bf16), since that
# definition ships concrete sizes rather than an empty/zero table. All six
# are pinned by ``backend/tests/test_vram_estimator_families.py``.
_FAMILY_PARAMS: dict[str, dict[str, float]] = {
    "sdxl": {
        "unet": 2.6,
        "text_encoder_1": 0.12,
        "text_encoder_2": 0.35,
        "vae": 0.08,
    },
    "flux1": {
        "transformer": 12.0,
        "text_encoder_clip": 0.12,
        "text_encoder_t5": 4.8,
        "vae": 0.08,
    },
    "flux2": {
        "transformer": 32.0,  # FLUX.2-dev default
        "text_encoder": 24.0,  # Mistral3 (dev)
        "vae": 0.17,
    },
    "chroma": {
        # Meta-instantiated diffusers ChromaTransformer2DModel with its 0.39
        # class defaults (== both chroma1-base's and chroma1-hd's real
        # transformer/config.json: 19 double + 38 single blocks, inner dim
        # 3072) → 8.899983424 B params (matches the "8.9B" community name).
        # Both definitions ship concrete on-disk model_size_mb (from the HF
        # tree API, no download needed), so this table is the fallback-only
        # path — but T5-XXL (text_encoder) is identical to flux1's own T5
        # entry, and the VAE is the FLUX.1-schnell AutoencoderKL verbatim.
        "transformer": 8.9,
        "text_encoder": 4.8,  # T5-XXL (google/t5-v1_1-xxl) — no CLIP at all
        "vae": 0.08,  # FLUX.1-schnell AutoencoderKL (~84M params)
    },
    "lumina2": {
        # Both fp32 shard totals (HF tree API, bytes/4) converge on ~2.6B —
        # matches the community "2.6B DiT" branding. The definition ships
        # concrete on-disk model_size_mb, so this table is the fallback-only
        # path; the VAE is the FLUX.1-dev AutoencoderKL verbatim (same 16ch
        # architecture as flux1's own VAE entry).
        "transformer": 2.6,
        "text_encoder": 2.6,  # Gemma-2-2B (google/gemma-2-2b)
        "vae": 0.08,  # FLUX.1-dev AutoencoderKL (~84M params)
    },
    "zimage": {
        "transformer": 6.2,
        "text_encoder": 4.0,  # Qwen3
        "vae": 0.08,
    },
    "omnigen2": {
        # fp32 shard totals (HF tree API, bytes/4, OmniGen2/OmniGen2):
        # transformer 15.87 GB → ~3.97 B; mllm 15.02 GB → ~3.75 B. The
        # definition ships concrete on-disk model_size_mb, so this table is
        # the fallback-only path; the VAE is the FLUX.1-dev AutoencoderKL
        # verbatim (same ~84M entry as flux1/lumina2).
        "transformer": 4.0,
        "text_encoder": 3.75,  # Qwen2.5-VL-3B-Instruct mllm (text-only use)
        "vae": 0.08,
    },
    "nucleus_image": {
        # bf16 shard totals (HF tree API, bytes/2, NucleusAI/Nucleus-Image,
        # 2026-07-13): transformer 33845.43 MB -> ~16.9 B (17B-class MoE DiT,
        # ~2B active per token via expert-choice routing — ALL 64 routed
        # experts + shared expert stay resident regardless, since routing is
        # data-dependent per token/batch); text_encoder 17534.34 MB -> ~8.8 B
        # (Qwen3-VL, text-only use). The definition ships concrete on-disk
        # model_size_mb, so this table is the fallback-only path; the VAE is
        # AutoencoderKLQwenImage verbatim (same class/size as qwen_image's
        # own VAE entry, ~127M params).
        "transformer": 16.9,
        "text_encoder": 8.8,  # Qwen3-VL (text-only; vision tower unused)
        "vae": 0.13,
    },
    "qwen_image": {
        "transformer": 20.4,
        "text_encoder": 8.3,  # Qwen2.5-VL
        "vae": 0.17,
    },
    "qwen_image2": {
        # Meta-instantiated from the vendored QwenImage21Transformer2DModel /
        # AutoencoderKLQwenImage21 with the REAL Qwen-Image-2.1 configs
        # (@ 790c92633540; .agent/workdir/lane-132/count_params.py): 7.115B /
        # 0.338B. TE: text_encoder safetensors index total_size 16722 MB / 2
        # (bf16) = 8.77B, the same Qwen3-VL-8B as ideogram4. The definition
        # ships on-disk model_size_mb, so this entry is the fallback.
        "transformer": 7.1,
        "text_encoder": 8.8,  # Qwen3-VL-8B (text-only use)
        "vae": 0.34,  # AutoencoderKLQwenImage21 (fp32 on disk, 1288 MB)
    },
    "hidream_o1": {
        # Pixel-space UNIFIED transformer (visual blocks + language_model in a
        # single model): NO VAE and NO external text encoder. The explicit 0.0
        # entries override the generic fallbacks in _get_te_params/_get_vae_params
        # (which would otherwise invent a ~0.35B TE + ~0.08B VAE that don't exist).
        "transformer": 17.0,  # ~17B unified backbone (HiDream-O1-Image)
        "text_encoder": 0.0,  # none — text is handled inside the transformer
        "vae": 0.0,  # none — operates directly in pixel space
    },
    "ernie_image": {
        # ERNIE-Image-Base-8B. The definition ships concrete model_size_mb
        # (transformer 16000 MB, TE 6000 MB, VAE 335 MB) which the estimator
        # prefers; these are fallbacks calibrated to those on-disk sizes
        # (size_mb / 2 bytes-per-param for bf16).
        "transformer": 8.0,  # ~8B DiT (≈16 GB bf16)
        "text_encoder": 3.0,  # Mistral3/Ministral-3B + Pixtral vision (≈6 GB bf16)
        "vae": 0.17,  # AutoencoderKLFlux2 (≈335 MB)
    },
    "ideogram4": {
        # Counts meta-instantiated from the vendored Ideogram4Transformer2DModel
        # (34 layers, hidden 4608) — matches the definition's "9.3B" name.
        "transformer": 9.3,
        "text_encoder": 8.8,  # Qwen3-VL-8B (hidden 4096, 36 layers + vision)
        "vae": 0.08,  # AutoencoderKLFlux2 (84M params)
    },
    "krea2": {
        # Meta-instantiated from the diffusers Krea2Transformer2DModel defaults
        # (28 SwiGLU blocks, hidden 6144 — mirrors krea2_raw.yaml).
        "transformer": 12.8,
        "text_encoder": 4.4,  # Qwen3-VL-4B (12-layer-stacked features)
        "vae": 0.13,  # AutoencoderKLQwenImage (127M params)
    },
    "flux3": {
        # Parameter counts (B) from the bf16 on-disk sizes in flux3-image-klein-base's
        # model_size_mb (size_mb / 2); the checkpoint load and a training run were
        # measured at the LANE-144 UAT. The definition ships those sizes, so this entry
        # is the fallback-only path. Measured peaks are not a field of this table.
        "transformer": 5.5,
        "text_encoder": 4.4,  # Qwen3-VL-4B (8-layer-stacked features, text-only use)
        "vae": 0.17,  # AutoencoderKLFlux2 (~335 MB bf16)
    },
    "moss_image": {
        # Parameter counts (B) from the research report: transformer shards 10,164,617,280 B bf16 => ~5.08 B; text encoder index
        # metadata 8,392,695,024 params (Qwen3.5 language + vision towers); FLUX.2 VAE ~84M.
        # Measured at UAT: pending (row 8) -- the numbers are from file listings, not a run.
        "transformer": 5.08,
        "text_encoder": 8.39,
        "vae": 0.08,
    },
    "ming_image": {
        # From the pinned shard indexes (bf16, bytes / 2): DiT 11740 MiB => ~6.15 B; the caption
        # encoder 33473 MiB (BailingMoeV2 LLM 30410 + Qwen2 connector 2944 + projector 119)
        # => ~17.55 B; the RGBA Qwen-Image VAE 242 MiB => ~0.127 B. Measured at UAT: pending.
        "transformer": 6.15,
        "text_encoder": 17.55,
        "vae": 0.127,
    },
    "dreamlite": {
        # Meta-instantiated DreamLiteUNetModel with the REAL checkpoint
        # unet/config.json (block_out 256/512/896, tlpb 1/2/4, ff_mult 3,
        # sep-convs, MQA) → 0.390 B. Deliberately small — a mobile-class
        # U-Net, NOT a DiT.
        "unet": 0.39,
        "text_encoder": 2.1,  # Qwen3-VL-2B-class (text 2048/28L + vision 24L)
        "vae": 0.002,  # AutoencoderTiny / taesdxl (~2.4 M params)
    },
    "ovis_image": {
        # Meta-instantiated from the diffusers-0.39 OvisImageTransformer2DModel
        # checkpoint config (== class defaults: 6 double + 27 single blocks,
        # inner dim 3072) → 7.37B. TE meta-instantiated from the checkpoint's
        # text_encoder/config.json (Qwen3, hidden 2048, 28 layers) → 1.72B.
        "transformer": 7.4,
        "text_encoder": 1.7,  # Qwen3-1.7B (text-only)
        "vae": 0.04,  # Flux-style AutoencoderKL (16ch, 38M params)
    },
    "longcat_image": {
        # Meta-instantiated diffusers LongCatImageTransformer2DModel with its
        # 0.39 config defaults (19 double + 38 single blocks, inner dim 3072)
        # → 11.878 B params.
        "transformer": 11.9,
        "text_encoder": 8.3,  # Qwen2.5-VL-7B — same class/config as qwen_image
        "vae": 0.08,  # standard 16-channel AutoencoderKL (~84M params)
    },
    "prx": {
        # Meta-instantiated from the diffusers-0.39 PRXTransformer2DModel
        # checkpoint config (== class defaults: 16 blocks, hidden 1792)
        # → 1.17B. TE meta-instantiated from the checkpoint's
        # text_encoder/config.json (T5GemmaEncoder, hidden 2304, 26 layers)
        # → 2.61B. NOTE: the transformer is SMALLER than the generic 2.0B
        # fallback — the dedicated estimate test pins an upper bound to
        # prove this entry (not the default) drives the estimate.
        "transformer": 1.2,
        "text_encoder": 2.6,  # T5Gemma encoder (fp32 on disk, bf16 loaded)
        "vae": 0.08,  # Flux-style AutoencoderKL (84M params)
    },
    "prx_pixel": {
        # Meta-instantiated from the diffusers-0.39 PRXTransformer2DModel with
        # the prxpixel-t2i checkpoint config (PIXEL variant: 24 blocks, hidden
        # 3584, bottleneck img_in, resolution embeds) → 7.00B. TE
        # meta-instantiated from the checkpoint's text_encoder/config.json
        # (Qwen3VLTextModel, hidden 2048, 28 layers) → 1.72B. PIXEL-SPACE:
        # the explicit vae 0.0 overrides the generic ~0.08B fallback in
        # _get_vae_params (there is no VAE — the model denoises raw RGB).
        "transformer": 7.0,
        "text_encoder": 1.7,  # Qwen3-VL text backbone (no vision tower)
        "vae": 0.0,  # none — operates directly in pixel space
    },
    "kandinsky5": {
        # LITE (T2V) sizes — meta-instantiated from the checkpoint's
        # transformer/config.json (model_dim 1792, ff 7168, 32 visual blocks)
        # → 2.008 B. The I2V PRO definition (19.3 B) ships a concrete
        # ``model_size_mb`` (36833) which the estimator prefers, so the family
        # fallback deliberately carries the Lite numbers.
        "transformer": 2.0,
        "text_encoder": 8.3,  # Qwen2.5-VL-7B (same class/config as qwen_image)
        "text_encoder_2": 0.12,  # CLIP ViT-L text tower
        "vae": 0.25,  # AutoencoderKLHunyuanVideo (246M params)
    },
    "ltx2": {
        # Meta-instantiated diffusers LTX2VideoTransformer3DModel with the
        # ltx2_3.yaml arch (48 layers, hidden 4096, joint audio+video streams).
        "transformer": 18.9,
        "text_encoder": 12.0,  # Gemma3-12B (hidden 3840)
        "vae": 1.2,  # AutoencoderKLLTX2Video (1.22B params)
    },
    "microsoft_lens": {
        # lens_base.yaml ships concrete model_size_mb (transformer 7600 MB,
        # TE 40000 MB, VAE 335 MB) which the estimator prefers; these are
        # fallbacks calibrated to those on-disk sizes (size_mb / 2 for bf16).
        "transformer": 3.8,  # Lens Base 3.8B DiT
        "text_encoder": 20.0,  # GPT-OSS-20B
        "vae": 0.17,
    },
    "wan21": {
        # Meta-instantiated diffusers WanTransformer3DModel with the definition
        # arch (40 layers, hidden 5120, ffn 13824). 14B T2V default; the I2V
        # 14B variant is ≈16.4B and the 1.3B variant ≈1.4B.
        "transformer": 14.3,
        "text_encoder": 5.7,  # UMT5-XXL encoder
        "vae": 0.13,  # AutoencoderKLWan (127M params)
    },
    "bernini_r": {
        # 1.3B v2v edit DiT (same WanTransformer3DModel arch family as wan21's
        # ≈1.4B variant). Shares wan21's TE (UMT5-XXL) and Wan VAE verbatim.
        "transformer": 1.4,
        "text_encoder": 5.7,  # UMT5-XXL encoder
        "vae": 0.13,  # AutoencoderKLWan (127M params)
    },
    "hunyuan_video15": {
        # Meta-instantiated diffusers-0.39 HunyuanVideo15Transformer3DModel
        # with the verified 480p checkpoint config (54 dual-stream blocks,
        # inner dim 2048, 2 refiner layers) → 8.33 B params.
        "transformer": 8.3,
        # Dual TE (summed by _get_te_params): Qwen2.5-VL-7B TEXT tower
        # (hidden 3584, 28 layers → 7.07 B meta-measured) + ByT5 glyph
        # encoder (d_model 1472, 12 layers → 0.22 B).
        "text_encoder_qwen": 7.1,
        "text_encoder_byt5": 0.22,
        "vae": 1.26,  # AutoencoderKLHunyuanVideo15 (1.26 B, meta-measured)
    },
    "wan22": {
        # PER-EXPERT size (same arch as wan21 14B). The MoE second expert is
        # added by the dual_expert branch in VRAMEstimator.estimate, not here.
        "transformer": 14.3,
        "text_encoder": 5.7,  # UMT5-XXL encoder
        "vae": 0.13,  # AutoencoderKLWan (127M params)
    },
    "wan22_ti2v_5b": {
        # Meta-instantiated diffusers WanTransformer3DModel with the REAL
        # Wan2.2-TI2V-5B-Diffusers transformer/config.json (30 layers, hidden
        # 24*128=3072, ffn 14336, in/out channels 48) → exactly 5.000 B params
        # (the checkpoint's own "5B" name). Dense — no second expert.
        "transformer": 5.0,
        "text_encoder": 5.7,  # UMT5-XXL encoder — same TE as wan21/wan22
        # NOT the wan21/wan22 0.13 (127M) VAE — TI2V-5B ships a NEW higher-
        # compression AutoencoderKLWan (z_dim 48, base_dim 160, decoder_base_dim
        # 256 vs the older VAE's 16/96/96) meta-instantiated to 0.671 B params.
        "vae": 0.67,
    },
    "boogu_image": {
        # CORRECTED 2026-07 (final-review Finding 1): task-2/3-brief.md's
        # "transformer 10.3 GB, mllm 8.8 GB, vae 0.08 GB" was a transcription
        # error — those are PARAM COUNTS IN BILLIONS (10.29B / 8.77B / ~84M),
        # not on-disk GB, as the brief's own prose confirms elsewhere
        # ("~10.29B... hidden 3360" transformer; "~8.77B, 36 layers" mllm).
        # Verified directly via HfApi(files_metadata=True) shard-size totals
        # on Boogu/Boogu-Image-0.1-Base (identical on -Turbo): transformer
        # 20,585,331,562 bytes / 2 bytes-per-param (bf16) = 10.29B; mllm
        # 17,545,915,828 bytes / 2 (bf16) = 8.77B; vae 335,307,052 bytes / 4
        # bytes-per-param (fp32 on disk) = 0.084B (~84M). Both definitions'
        # model_size_mb now ship the true on-disk MB (19632/16733/320), which
        # the estimator prefers via _get_component_disk_mb; this entry is the
        # true FALLBACK, in billions of params — same convention as
        # ideogram4's identical Qwen3-VL-8B "text_encoder": 8.8 entry.
        "transformer": 10.3,  # BooguImageTransformer2DModel, ~10.29B
        "text_encoder": 8.8,  # Qwen3-VL-8B mllm, ~8.77B (== ideogram4's TE)
        "vae": 0.08,  # FLUX-style AutoencoderKL, ~84M params (fp32 on disk)
    },
    "ace_step15": {
        # Byte-verified against the REAL diffusers-native checkpoints via
        # the HF tree API (tasks C2/C4a — see the C2/C4a report sections and
        # definitions/base.yaml's transformer comment): the transformer figure
        # is derived from the real on-disk bf16 shard bytes,
        # (4,986,971,904 + 3,350,889,672) / 2 bytes-per-param = 4.169B —
        # matching the real `transformer/config.json`
        # (hidden_size=2560/num_hidden_layers=32/num_attention_heads=32),
        # identical shapes on the turbo AND xl-base diffusers repos.
        #
        # HISTORY (task C4a fix): C1 originally shipped "transformer": 1.575,
        # meta-instantiated from the WRONG upstream config — the legacy
        # combined-wrapper `ACE-Step/Ace-Step1.5` repo's root config.json,
        # which describes the differently-scoped
        # `AceStepConditionGenerationModel` wrapper (hidden_size=2048/24L),
        # NOT the standalone diffusers DiT actually loaded at runtime. That
        # understated the family's real DiT by ~2.6x. Both ace_step15
        # definitions now also ship concrete `model_size_mb`, so this table
        # entry is the true fallback-only path (same convention as
        # microsoft_lens/boogu_image).
        #
        # condition_encoder is counted into the text-encoder sum — it's part
        # of the "text encoding" pipeline for offload purposes (see
        # driver.py's get_text_encoders): 1,218,676,312 bytes bf16 = 0.609B.
        # text_encoder is the well-known Qwen3-Embedding-0.6B
        # (1,191,586,416 bytes bf16 = 0.596B).
        "transformer": 4.17,  # AceStepTransformer1DModel, ~4.169B (real DiT)
        "text_encoder": 0.6,  # Qwen3-Embedding-0.6B
        "text_encoder_condition": 0.608,  # AceStepConditionEncoder
        "vae": 0.156,  # AutoencoderOobleck
    },
    "minimax_h3": {
        # All THREE shipped definitions now carry concrete on-disk
        # ``model_size_mb`` (fetched from the HF repo's per-component
        # safetensors index ``metadata.total_size`` via the raw endpoints, no
        # download needed — MiniMaxAI/MiniMax-H3, 2026-08-10), so this table
        # is the fallback-only path; kept in sync so it never contradicts the
        # live path by an order of magnitude if a future definition ships an
        # empty model_size_mb (the ltx2/wan21/wan22 precedent). Before this
        # entry AND the definitions' model_size_mb existed, BOTH preferred
        # paths missed and the estimator fell through to the generic 2.0B /
        # 0.35B / 0.08B defaults for a model whose real footprint is ~66 GB
        # (a ~25x under-report).
        #
        # transformer: 66,280,430,080 bytes bf16 on disk
        # (transformer/diffusion_pytorch_model.safetensors.index.json). The
        # param count here (33.12) is the PR0 report's checkpoint-index-
        # derived total (33,122,992,896), not a naive bytes/2 (which would
        # read 33.14) — the two differ slightly because some tensors
        # (norms/biases) are not stored at 2 bytes/param.
        # text_encoder: Qwen3-VL-32B,
        # text_encoder/model.safetensors.index.json total_size
        # 66,714,780,128 bytes bf16 -> 33.36 B. The real on-disk total is
        # ~66.7 GB, not the "32B"-branding-implied ~64 GB (32B x 2 bytes) —
        # the vision tower + lm_head + embeddings push it slightly above the
        # headline param count. See driver.py / the definitions' text-encoder
        # comment for the corrected "48 GB" -> "~66.7 GB" fix.
        # vae: VIDEO VAE only (vae/diffusion_pytorch_model.safetensors.
        # index.json total_size 10,415,475,936 bytes, fp16 on disk / 2 =
        # 5.21 B) — same convention as ltx2's "vae" entry, which likewise
        # excludes its sibling audio VAE. The separate audio_vae
        # (audio_vae/diffusion_pytorch_model.safetensors, 605,429,340 bytes
        # fp32 on disk, ~0.151 B) is NOT modeled by this estimator — there is
        # no audio_vae lookup in _get_component_disk_mb/_FAMILY_PARAMS at
        # all (a pre-existing gap shared with ltx2, not introduced here); at
        # well under 1% of the transformer term, folding it in would not
        # change the order-of-magnitude fix and a dedicated audio_vae lookup
        # for BOTH families is a separate, out-of-scope change.
        "transformer": 33.12,
        "text_encoder": 33.36,
        "vae": 5.21,
    },
    "minimax_h3_image": {
        # The definition ships concrete on-disk model_size_mb (MiniMaxAI/MiniMax-H3-Image at
        # 00dd081e), so this table is the fallback-only path, kept in sync with it. These are
        # checkpoint sizes, not training peaks.
        #
        # Measured peaks (torch allocated; 20-step probes on a 96 GB card, 2026-11-12; batch 1,
        # the 1024 bucket, rank 16, gradient checkpointing on). The analytic estimate sits 11-17 %
        # above each, never below (test_vram_estimator_minimax_h3_image):
        # - P1 int8, no block swap: 35 139 MB, 1.48 s/step. PASS.
        # - P2 bf16, no block swap: 65 684 MB, 0.97 s/step. PASS.
        # - P3 bf16, 12 of 50 blocks swapped: 51 452 MB, 3.13 s/step. SPILLED: shared GPU
        #   memory rose 21 GiB, 6.6 GiB beyond the pinned swap blocks. The trainer refuses
        #   this setting by name; the estimate alone says it fits.
        # Those ran with distillation handling none. Re-probed 2026-11-13 with adapter (the
        # frozen training adapter attached; the definition's default until it became both,
        # adapter plus contrastive guidance, the same day); the estimate still sits
        # 10-16 % above P1 and P2:
        # - P1 int8: 35 533 MB, 1.76 s/step. PASS.
        # - P2 bf16: 66 040 MB, 0.95 s/step. PASS.
        # - P3 bf16, 12 blocks swapped: 51 739 MB, 3.15 s/step. SPILLED (21.2 GiB shared,
        #   6.7 GiB beyond the pinned blocks): refused with adapter too.
        # And with both, the default (P1 and P2 are peaks of 500-step jobs on those settings):
        # - P1 int8: 35 547 MB, 1.91 s/step. PASS.
        # - P2 bf16: 66 055 MB, 1.35 s/step. PASS.
        # - P3 bf16, 12 blocks swapped: 52 217 MB, 4.54 s/step. SPILLED by its step time
        #   (over twice P2's); refused with both too.
        # The "beyond the pinned blocks" above is the host allocator's rounding: it pins every
        # allocation at a power of two, so 12 blocks seat 14.4 GiB and pin 21.0 GiB. P3's VRAM
        # did not spill; its steps are slow. The swap credit below counts the seated bytes.
        #
        # transformer: the vendored MiniMaxH3ImageTransformer2DModel built on the meta device
        # from transformer_diffusers/config.json has 33,125,224,384 parameters
        # (transformer_diffusers/diffusion_pytorch_model.safetensors.index.json total_size
        # 66,289,356,032 bytes: bf16, with proj_in / time_embedder / pdd_proj_out in fp32).
        # text_encoder: the same Qwen3-VL-32B as minimax_h3,
        # text_encoder/model.safetensors.index.json total_size 66,714,780,128 bytes bf16
        # -> 33.36 B.
        # vae: AutoencoderKLMiniMaxH3Image built the same way from vae_diffusers/config.json
        # has 584,228,408 parameters, stored fp32 (vae_diffusers/diffusion_pytorch_model.
        # safetensors, 2,336,973,400 bytes, no index).
        "transformer": 33.13,
        "text_encoder": 33.36,
        "vae": 0.584,
    },
}

# Bytes-per-param for common dtypes
_DTYPE_BYTES: dict[str, int] = {
    "torch.float32": 4,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.float8_e4m3fn": 1,
    "torch.float8_e5m2": 1,
    "torch.int8": 1,
}

# Bits-per-param after quantization (mirrors QuantizationFactory.bits_map)
_QUANT_BITS: dict[str, float] = {
    "none": 0,  # sentinel — uses native dtype
    "bf16": 16,
    "nvfp4": 4,
    "fp8": 8,
    "nf4": 4,
    "int4": 4,
    "int5": 5,
    "int6": 6,
    "int7": 7,
    "int8": 8,
}

# Plausible band for a per-component VRAM calibration multiplier
# (measured ÷ analytic). Calibration is a modest correction; anything outside
# this band is treated as corrupt/stale and ignored (see § 7b in ``estimate``).
_CALIB_MIN = 0.1
_CALIB_MAX = 4.0

#: Bump whenever an ANALYTIC term changes shape (not when a table entry is
#: recalibrated). Per-definition calibration coefficients are stored as
#: ``measured ÷ analytic``, so a formula change silently invalidates them in a
#: direction the ``_CALIB_MIN``/``_CALIB_MAX`` band cannot detect: a factor
#: learned against an inflated analytic under-estimates once the analytic is
#: corrected. ``definition_stats_service`` stamps the version alongside the
#: coefficients and ignores a whole ``vram`` block whose stamp is stale, so the
#: next completed run (or a stats backfill) re-derives them.
#:
#: v2 — removed the phantom ``depth_single_blocks`` default of 38 from the
#: activation term (42 of 50 definitions have no single blocks and were being
#: charged for 38 of them).
#: v3 — the rank / batch / optimizer / size rows read the names a RUN CONFIG
#: carries (``network_rank``, ``train_batch_size``, ``optimizer_type``, a
#: ``resolutions`` list without a scalar). Calibration is derived against a
#: job's run config, so every v2 coefficient was taken against rows budgeted at
#: rank 16 / batch 1 / AdamW / 1024 px whatever the job stated.
#: v4 — swapped blocks (``block_swap_config``) leave the weights row, and a
#: definition that states ``transformer.residual_stream_dtype`` gets its
#: activation row from the token inventory instead of the rough term (H3: the
#: rough term budgeted 43.8 GB where 29.5 GB was traced).
#: v5 — what a quantized text encoder keeps unquantized is charged at its
#: loaded precision in the caching peak: T5/UMT5's declared float32 ``wo``
#: (about 1 B parameters on an XXL encoder) and its input embedding, which no
#: backend quantizes (about 1.05 B on UMT5-XXL's 256,384-token vocabulary).
#: The weights row and the block-swap credit likewise charge what a quantized
#: transformer keeps unquantized (its ``_keep_in_fp32_modules``) at float32:
#: 2.38 B parameters on Kandinsky 5 Pro.
#: v6 — every quantized text encoder's input embedding (``vocab_size ×
#: hidden_size``, no Linear) is charged at its loaded precision, whatever its
#: class, not T5/UMT5's only (Qwen3 at int8: 371 MB more). An encoder whose
#: config states no vocabulary or width is budgeted at its loaded size with a
#: warning, and an encoder the job trains is never priced quantized.
#: v7 — the transformer is charged per parameter class for the scheme the job runs: its kept
#: modules at float32 unquantized too (Kandinsky 5 Pro: 4.5 GB more at ``none``), what no backend
#: quantizes (norms, convolutions, biases, bare parameters) as loaded, ``bf16`` as loaded (a
#: float32 model at 4 bytes, not 2), and a scheme no backend offers as the fallback that runs.
VRAM_FORMULA_VERSION = 7

#: Bytes per parameter of a module the transformer declares in ``_keep_in_fp32_modules``:
#: diffusers loads it in float32 whatever ``torch_dtype`` the loader asks for, and the
#: quantization factory leaves it as loaded.
_KEPT_BPP = 4


# ---------------------------------------------------------------------------
# Result data-class
# ---------------------------------------------------------------------------


@dataclass
class VRAMReport:
    """Structured VRAM estimation result."""

    # --- Per-category breakdown (MB) ---
    model_weights_mb: float = 0.0
    lora_adapters_mb: float = 0.0
    optimizer_states_mb: float = 0.0
    gradients_mb: float = 0.0
    activations_mb: float = 0.0
    overhead_mb: float = 1024.0  # CUDA context + kernels (~1 GB)

    # --- Phase peaks ---
    caching_peak_mb: float = 0.0  # TE caching phase
    training_peak_mb: float = (
        0.0  # training phase (model + adapters + optim + grads + acts)
    )

    # --- Summary ---
    peak_mb: float = 0.0  # max(caching, training)
    available_mb: float = 0.0  # FREE VRAM (total − used by all processes)
    total_mb: float = 0.0  # total card VRAM
    used_mb: float = 0.0  # already in use by other processes (ComfyUI, browser, …)
    fits: bool = True
    # False when the live GPU query failed, i.e. ``fits`` is the untested
    # default rather than a verdict. Without this a card the estimator could not
    # read reported an unqualified "fits: true" with available_mb == 0.
    fit_known: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_weights_mb": round(self.model_weights_mb),
            "lora_adapters_mb": round(self.lora_adapters_mb),
            "optimizer_states_mb": round(self.optimizer_states_mb),
            "gradients_mb": round(self.gradients_mb),
            "activations_mb": round(self.activations_mb),
            "overhead_mb": round(self.overhead_mb),
            "caching_peak_mb": round(self.caching_peak_mb),
            "training_peak_mb": round(self.training_peak_mb),
            "peak_mb": round(self.peak_mb),
            "available_mb": round(self.available_mb),
            "total_mb": round(self.total_mb),
            "used_mb": round(self.used_mb),
            "fits": self.fits,
            "fit_known": self.fit_known,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


class VRAMEstimator:
    """Estimate peak VRAM for a model + config before loading weights.

    The estimator works from:
    - ``ModelDefinition`` metadata (family, detected_precision, architecture_params)
    - Training config dict (quantization, lora_rank, train_text_encoder, resolution, batch_size, etc.)
    - Live GPU info (optional)
    """

    @staticmethod
    def estimate(
        definition: Any,
        config: dict[str, Any],
        calibration: dict[str, float] | None = None,
        *,
        check_fit: bool = True,
    ) -> VRAMReport:
        """Build a VRAM report for the given model + training config.

        Args:
            definition: ``ModelDefinition`` instance (or dict-like with
                        ``family``, ``detected_precision``, ``architecture_params``).
            config:     Training config dict.
            calibration: Optional per-definition multipliers learned from
                        measured peaks, e.g. ``{"train": 0.9, "cache": 1.1}``.
                        When present, the analytic ``training_peak_mb`` /
                        ``caching_peak_mb`` are scaled toward observed reality.
            check_fit:  ``False`` for a caller that wants the analytic breakdown
                        only (the end-of-job calibration recompute, which runs
                        while the finishing job still holds the device): the
                        GPU is not queried, ``fit_known`` stays ``False`` and
                        the log line states no verdict.

        Returns:
            ``VRAMReport`` with per-category breakdown and fit assessment.
        """
        report = VRAMReport()

        family = getattr(definition, "family", None) or "unknown"
        precision = getattr(definition, "detected_precision", {}) or {}
        arch = getattr(definition, "architecture_params", {}) or {}
        size_mb = getattr(definition, "model_size_mb", {}) or {}

        # ── 1. Model weight size (primary trainable component) ───────────
        primary_key = "unet"
        # ``detected_precision`` keys the primary component by its real name —
        # "transformer" for every DiT family, "unet" only for sdxl/dreamlite. A
        # bare ``precision.get("unet")`` therefore missed and silently defaulted
        # to bf16, so an fp8-on-disk backbone (krea2) derived the wrong
        # bytes-per-param and under-counted its param total 2×, dragging the
        # LoRA / optimizer / gradient rows down with it.
        native_bpp = _bytes_per_param(_precision_for(precision, primary_key))

        # The requested scheme is charged as the scheme the job runs: ``bf16`` is no conversion
        # (the factory returns the module as loaded), and a scheme no backend offers here runs as
        # its fallback.
        quant_scheme = config.get("quantization", "none")
        run_scheme = _run_scheme(config)
        if run_scheme != "none" and run_scheme in _QUANT_BITS:
            effective_bpp = _QUANT_BITS[run_scheme] / 8
        else:
            effective_bpp = native_bpp

        # Use model_size_mb if available (most accurate), else fall back to param estimate
        primary_disk_mb = _get_component_disk_mb(size_mb, primary_key)
        if primary_disk_mb > 0:
            full_mb = primary_disk_mb
            primary_params_b = (primary_disk_mb * 1024 * 1024) / (native_bpp * 1e9)
        else:
            primary_params_b = _get_primary_params(family, arch, primary_key)
            full_mb = primary_params_b * 1e9 * native_bpp / (1024 * 1024)

        # ── 1a. Every parameter at the precision the loader and quantizer leave it in ──
        # From the transformer's parameter inventory: what it keeps in float32, what the scheme
        # quantizes, and what no backend touches (norms, convolutions, biases, bare parameters).
        inventory = _primary_inventory(definition)
        share_cap = (
            _share_cap(full_mb, inventory.off_mb(run_scheme, native_bpp, effective_bpp)) if inventory is not None else 1.0
        )
        try:
            report.model_weights_mb = _primary_weights_mb(
                full_mb, native_bpp, effective_bpp, run_scheme, inventory, share_cap
            )
        except InventoryUnavailable:
            report.model_weights_mb = _uninventoried_weights_mb(full_mb, native_bpp, effective_bpp)
            report.warnings.append(_NO_INVENTORY_WARNING)
            # Every report says it; the log says it once per definition per process.
            # Keyed on reprs: a malformed definition (a list or dict as its class) still logs once.
            stated_class = arch.get("transformer._class_name")
            logged_as = (repr(getattr(definition, "id", None)), repr(family), repr(stated_class))
            if logged_as not in _NO_INVENTORY_LOGGED:
                _NO_INVENTORY_LOGGED.add(logged_as)
                logger.warning(
                    "vram_estimate_no_transformer_inventory",
                    family=family,
                    definition=getattr(definition, "id", None),
                    transformer_class=stated_class if isinstance(stated_class, str) else repr(stated_class),
                )

        # ── 1b. Dual-expert (WAN 2.2 MoE) second transformer ─────────────
        # WAN 2.2 is a Mixture-of-Experts: a high-noise + a low-noise expert,
        # each the same size as ``model_weights_mb`` above. How much extra GPU
        # VRAM the second expert costs depends on the placement mode:
        #   - "resident": BOTH experts live on the GPU → +1× weight term (2×).
        #   - "swap":     one expert on GPU, the other pinned in CPU RAM and
        #                 swapped in on the boundary → ~0 extra GPU bytes.
        #   - "auto":     conservative — assume resident (worst case) so the
        #                 budget never under-promises.
        # Image / single-transformer families never enter this branch (guarded
        # by ``dual_expert``), so their estimate is byte-identical.
        #   A pinned run (``expert_mode`` high/low) loads one transformer only, so
        #   it has no second expert whatever the swap mode says.
        caps = _resolve_caps(definition)
        is_dual_expert = bool(caps.get("dual_expert", False))
        expert_mode = str(config.get("expert_mode") or "both").lower()
        trains_both_experts = is_dual_expert and expert_mode == "both"
        swap_mode = config.get("expert_swap_mode", "auto")
        if trains_both_experts:
            if swap_mode == "swap":
                # GPU holds one expert; the second is pinned in host RAM.
                expert_weights_mb = 0.0
            else:  # "resident" or "auto" (conservative)
                expert_weights_mb = report.model_weights_mb
            report.model_weights_mb += expert_weights_mb

        # ── 1c. Block swap: swapped blocks live in host RAM ──────────────
        # Additive: a config that swaps nothing subtracts exactly 0.0.
        report.model_weights_mb -= min(
            _block_swap_credit_mb(definition, config, run_scheme, native_bpp, effective_bpp, inventory, share_cap),
            report.model_weights_mb,
        )

        # ── 2. LoRA adapters ─────────────────────────────────────────────
        # Names go through cost_model's ONE alias reader: a run config says
        # ``network_rank`` / ``train_batch_size`` / ``optimizer_type``, and the
        # /jobs/estimate-vram route hands the payload through untouched.
        lora_rank = rank_of(config)
        # Rough estimate: each target module gets rank×in + rank×out params
        # Typical ratio: ~1-3% of model params at rank 16
        lora_ratio = min(lora_rank / 16 * 0.015, 0.10)  # cap at 10%
        lora_params = primary_params_b * 1e9 * lora_ratio
        lora_bpp = 2  # adapters always bf16/fp16
        # A run that trains both experts wraps each in its own adapters, which
        # ride with their expert: both on the card, unless swap mode moves one off.
        adapter_sets = 2 if trains_both_experts and swap_mode != "swap" else 1
        report.lora_adapters_mb = (adapter_sets * lora_params * lora_bpp) / (1024 * 1024)

        # ── 3. Optimizer states (AdamW: 2 fp32 moments per trainable param) ──
        # One optimizer holds both experts' LoRA, and its state stays on the card
        # in every swap mode. Gradients are the active expert's only.
        te_trainable = 0.0
        train_te = config.get("train_text_encoder", False)
        if train_te:
            te_params_b = _get_te_params(family)
            te_trainable = te_params_b * 1e9
        trainable_params = (2 if trains_both_experts else 1) * lora_params + te_trainable
        stepping_params = lora_params + te_trainable

        optimizer = optimizer_of(config)
        if optimizer in ("adamw", "adam", "adam8bit", "adamw8bit"):
            # 2 moments × fp32 (4 bytes) = 8 bytes per trainable param
            # 8-bit optimizers halve this
            moment_bytes = 4 if "8bit" not in optimizer else 2
            report.optimizer_states_mb = (trainable_params * 2 * moment_bytes) / (
                1024 * 1024
            )
        elif optimizer in ("prodigy", "prodigyopt"):
            # Prodigy stores ~3× fp32 states per param
            report.optimizer_states_mb = (trainable_params * 12) / (1024 * 1024)
        else:
            # SGD / other — 1 momentum buffer
            report.optimizer_states_mb = (trainable_params * 4) / (1024 * 1024)

        # ── 4. Gradients ─────────────────────────────────────────────────
        report.gradients_mb = (stepping_params * lora_bpp) / (1024 * 1024)

        # ── 5. Activations (highly dependent on resolution + batch) ──────
        # The scalar ``resolution``/``width`` keys (image-archetype defaults)
        # win when present; otherwise the spatial term derives from the
        # resolution LISTS. Phase 3: F=1 stills mixed into a video job bucket at
        # ``still_resolutions`` and can exceed the video ``resolutions`` — fold
        # them in via the shared resolver (single source of truth) so a
        # high-res still isn't silently under-budgeted. The largest STATED size
        # wins (scalar or edge). Image families inherit ``resolutions`` (the field is
        # is_video-gated), so a stale ``still_resolutions`` can't affect them.
        is_video = bool(_is_video_definition(definition))
        # The 1024 default stands in ONLY for a config that states no size at
        # all: a job that states ``resolutions: [768]`` and no scalar is
        # budgeted at 768, not at max(1024, 768).
        stated_scalar = scalar_resolution_of(config)
        resolution = stated_scalar or 1024
        from app.engine.core.pipeline.pipeline_data import resolve_still_resolutions

        bucket_edges = [
            int(r) for r in (config.get("resolutions") or []) if int(r) > 0
        ] + [int(r) for r in resolve_still_resolutions(config, is_video) if int(r) > 0]
        if bucket_edges:
            resolution = max([*bucket_edges, *([stated_scalar] if stated_scalar else [])])
        batch_size = batch_of(config)
        grad_checkpointing = config.get("gradient_checkpointing", True)
        # gradient_accumulation_steps doesn't affect peak VRAM (same batch in memory)

        # ── 5a. Video temporal scaling ───────────────────────────────────
        # A video clip carries a temporal axis: the transformer processes
        # ``latent_frames`` latent timesteps at once, so its activation memory
        # scales ~linearly with the number of *latent* frames. The VAE encodes
        # ``num_frames`` pixel frames to ``latent_frames = (F - 1) / t + 1``
        # latent frames, where ``t`` is the VAE temporal-compression ratio
        # (``video.vae_temporal`` — 4 for WAN, 8 for LTX2).
        #
        # For an IMAGE family ``latent_frames`` collapses to 1 (temporal_ratio
        # defaults to 1 and num_frames defaults to 1), so the activation term —
        # and therefore the whole estimate — stays BYTE-IDENTICAL to before.
        # (``is_video`` resolved above, before the spatial term.)
        latent_frames = 1
        if is_video:
            temporal_ratio = int(arch.get("video.vae_temporal", 1) or 1)
            num_frames = int(config.get("num_frames", 1) or 1)
            if temporal_ratio > 1:
                latent_frames = max((num_frames - 1) // temporal_ratio + 1, 1)
            else:
                latent_frames = max(num_frames, 1)

        # Rough activation estimate:
        # Without grad checkpointing: ~resolution² × depth × hidden × batch × 2 bytes
        # With grad checkpointing: ~1/3 of above
        hidden_size = arch.get("hidden_size", 3072)
        # ``depth_single_blocks`` defaults to 0, not 38: only the flux-lineage
        # families (flux1/flux2/chroma/longcat/ovis — 8 of 50 definitions)
        # actually have single-stream blocks. The old default charged every
        # other definition for 38 blocks it does not have, inflating the
        # activation row 1.6×–3.4× (sdxl read 57 layers instead of 19; prx 54
        # instead of 16). See VRAM_FORMULA_VERSION.
        depth = arch.get("depth", 19) + arch.get("depth_single_blocks", 0)
        pixels = (resolution // 8) ** 2  # latent space
        # Multiply by latent_frames so more frames → more activation memory
        # (image: latent_frames=1 → unchanged).
        act_bytes = (
            pixels * latent_frames * depth * hidden_size * batch_size * 2
        )  # bf16
        act_factor = 0.33 if grad_checkpointing else 1.0
        report.activations_mb = (act_bytes * act_factor) / (1024 * 1024)

        # Cap activations at a reasonable max (empirical). Video clips legitimately
        # need a higher ceiling than stills — scale the cap by latent_frames so a
        # long clip's frame-driven growth isn't immediately clamped away (image:
        # latent_frames=1 → identical caps to before).
        max_act_mb = (8192 if not grad_checkpointing else 4096) * latent_frames
        report.activations_mb = min(report.activations_mb, max_act_mb)

        # ── 5b. Token-inventory activations (a MEASURED block shape) ─────
        # Replaces the rough term above ONLY for a definition that states
        # ``transformer.residual_stream_dtype``; every other family keeps 5/5a.
        token_act_mb = _token_inventory_activations_mb(
            arch, config, resolution, batch_size, bool(grad_checkpointing), report
        )
        if token_act_mb is not None:
            report.activations_mb = token_act_mb

        # ── 6. Training peak ─────────────────────────────────────────────
        report.training_peak_mb = (
            report.model_weights_mb
            + report.lora_adapters_mb
            + report.optimizer_states_mb
            + report.gradients_mb
            + report.activations_mb
            + report.overhead_mb
        )

        # ── 7. Caching peak (TE on GPU during embedding generation) ─────
        te_bpp = _bytes_per_param(_precision_for(precision, "text_encoder"))
        te_quant = config.get("te_quantization", "none")
        # The job skips quantizing an encoder it trains (``_quantize_text_encoders``).
        te_scheme = _te_quant_scheme(config)

        te_disk_mb = _get_component_disk_mb(size_mb, "text_encoder")
        if te_disk_mb > 0:
            te_full_mb = te_disk_mb
        else:
            te_full_mb = (_get_te_params(family) * 1e9 * te_bpp) / (1024 * 1024)
        if te_full_mb <= 0 or te_scheme in ("none", "bf16"):
            te_mb = te_full_mb
        else:
            # What a quantized encoder keeps unquantized (its input embedding, no Linear, and
            # T5's declared-float32 ``wo``) stays at the encoder's loaded precision. An encoder
            # whose config cannot say how much that is gets no quantized price at all.
            try:
                te_mb = quantized_te_mb(te_full_mb, _te_unquantized_params(arch), te_bpp, te_scheme)
            except TextEncoderConfigIncomplete as exc:
                te_mb = te_full_mb
                report.warnings.append(str(exc))

        # During caching: TE on GPU + VAE might be loaded too
        vae_disk_mb = _get_component_disk_mb(size_mb, "vae")
        if vae_disk_mb > 0:
            vae_mb = vae_disk_mb
        else:
            vae_mb = (_get_vae_params(family) * 1e9 * 2) / (1024 * 1024)
        report.caching_peak_mb = te_mb + vae_mb + report.overhead_mb

        # ── 7b. Calibration (measured ÷ analytic, learned from local runs) ──
        # Per-component multipliers refine each analytic row toward measured
        # reality; the training peak is re-summed from the calibrated parts.
        # ``caching_peak_mb`` scales the (single-number) caching-phase peak.
        #
        # A calibration coefficient is a MODEST correction — measured VRAM is
        # within a small factor of the (conservative, worst-case) analytic
        # estimate. A multiplier well outside ``[_CALIB_MIN, _CALIB_MAX]`` is
        # not "reality is 10× bigger" — it signals STALE / ORPHANED / unit-
        # corrupt stats (e.g. a definition whose ``job_history`` rows were
        # deleted so ``recompute`` can never self-correct the coefficients).
        # Applying such a value unbounded produced the live 587 GB ltx2 estimate
        # (caching_peak 26 GB × 22.9 → 601 GB). Reject the implausible ones so
        # the affected component reverts to its uncalibrated analytic value.
        if calibration:
            # ``comp`` not ``field`` — the latter shadows the dataclasses.field
            # imported at module scope.
            for comp in (
                "model_weights_mb",
                "lora_adapters_mb",
                "optimizer_states_mb",
                "gradients_mb",
                "activations_mb",
                "overhead_mb",
            ):
                k = _sane_calibration(calibration.get(comp), comp, report)
                if k is not None:
                    setattr(report, comp, getattr(report, comp) * k)
            report.training_peak_mb = (
                report.model_weights_mb
                + report.lora_adapters_mb
                + report.optimizer_states_mb
                + report.gradients_mb
                + report.activations_mb
                + report.overhead_mb
            )
            cache_k = _sane_calibration(
                calibration.get("caching_peak_mb"), "caching_peak_mb", report
            )
            if cache_k is not None:
                report.caching_peak_mb *= cache_k

        # ── 8. Overall peak ──────────────────────────────────────────────
        report.peak_mb = max(report.training_peak_mb, report.caching_peak_mb)

        # ── 9. GPU availability ──────────────────────────────────────────
        # Fit against ACTUALLY FREE VRAM (total − used). NVML's ``used`` is
        # device-wide, so VRAM held by other processes (ComfyUI, the browser,
        # another training run) is already accounted for — our analytic peak
        # only models our own consumption, so the headroom must come from the
        # live device free figure, not the card's total capacity.
        # ``check_fit=False``: the caller holds the device itself (or has none
        # to ask about), so "free" says nothing about this config — no query,
        # and the zeroed device rows keep the section-10 warnings silent.
        try:
            from app.core.system_monitor import system_monitor

            snap = system_monitor.snapshot() if check_fit else None
            if snap is not None and snap.gpus:
                gpu = snap.gpus[0]
                report.total_mb = gpu.vram_total_mb
                report.used_mb = gpu.vram_used_mb
                report.available_mb = max(gpu.vram_total_mb - gpu.vram_used_mb, 0)
                report.fits = report.peak_mb < report.available_mb * 0.95  # 5% headroom
                report.fit_known = True
        except Exception:
            report.warnings.append("Could not query GPU — fit check skipped")

        # ── 10. Warnings ─────────────────────────────────────────────────
        # Flag significant VRAM already held by other apps (>1 GB) so a tight
        # fit is explainable ("would fit on an empty card, but ComfyUI…").
        if report.used_mb > 1024:
            report.warnings.append(
                f"{round(report.used_mb / 1024, 1)} GB VRAM is already in use by "
                f"other processes — only {round(report.available_mb / 1024, 1)} GB "
                f"of {round(report.total_mb / 1024, 1)} GB is free. Close other GPU "
                f"apps (e.g. ComfyUI) to reclaim it."
            )

        if report.peak_mb > 0 and report.available_mb > 0:
            ratio = report.peak_mb / report.available_mb
            if ratio > 1.0:
                overshoot_mb = round(report.peak_mb - report.available_mb)
                report.warnings.append(
                    f"Estimated peak VRAM ({round(report.peak_mb)} MB) exceeds "
                    f"free ({round(report.available_mb)} MB) by {overshoot_mb} MB. "
                    f"Consider quantization, lower resolution, or smaller batch size."
                )
            elif ratio > 0.85:
                report.warnings.append(
                    f"Estimated VRAM usage is {round(ratio * 100)}% of free VRAM — "
                    f"tight fit. May OOM under activation spikes."
                )

        if not config.get("gradient_checkpointing", True):
            report.warnings.append(
                "Gradient checkpointing is OFF — activation memory will be significantly higher."
            )

        # ── Quantization arch compatibility ──────────────────────────
        _check_quant_compat(
            quant_scheme, "Model quantization", report, config,
            backend_key="quantization_backend",
        )
        _check_quant_compat(
            te_quant, "TE quantization", report, config,
            backend_key="te_quantization_backend",
        )

        logger.info(
            "vram_estimate",
            family=family,
            peak_mb=round(report.peak_mb),
            available_mb=round(report.available_mb),
            fits=report.fits if check_fit else None,
        )

        return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class InventoryUnavailable(Exception):
    """The transformer has no parameter inventory: its class is not stated, found or buildable."""


_NO_INVENTORY_WARNING = (
    "No parameter inventory for this model's transformer: the weights estimate assumes one "
    "precision for every parameter."
)

#: The definitions whose missing inventory has been logged in this process: the reprs of
#: (id, family, stated class). Bounded by the registry; every report states the warning.
_NO_INVENTORY_LOGGED: set[tuple[str, str, str]] = set()


def _run_scheme(config: dict[str, Any]) -> str:
    """The scheme the job runs for the requested ``quantization``; ``none`` for no conversion.

    ``none`` and ``bf16`` convert nothing. With a card, the job's own call decides
    (``QuantizationFactory.validate_and_fallback``). Without one the hardware cannot be asked:
    the first of the scheme and its fallback chain that a registered backend offers, else
    ``none``. A resolver that raises (an unknown backend name) leaves the requested scheme.
    """
    scheme = str(config.get("quantization", "none") or "none").lower().strip()
    if scheme in ("none", "bf16"):
        return "none"
    try:
        import torch

        from app.engine.factories.quantization import _FALLBACK_MAP, QuantizationFactory

        if torch.cuda.is_available():
            backend = str(config.get("quantization_backend", "auto") or "auto")
            run = QuantizationFactory.validate_and_fallback(scheme, backend)[1]
        else:
            offered = {s for b in QuantizationFactory._backends.values() for s in b.supported_schemes()}
            run = next((s for s in [scheme, *_FALLBACK_MAP.get(scheme, [])] if s in offered), "none")
    except Exception:  # the estimator must answer for every input
        return scheme
    return "none" if run in ("none", "bf16") else run


def _share_cap(full_mb: float, off_mb: float) -> float:
    """The share of the inventory's off-size parameters the stated size can hold: at most all of it."""
    return 1.0 if off_mb <= 0 else min(1.0, full_mb / off_mb)


def _primary_weights_mb(
    full_mb: float,
    native_bpp: float,
    effective_bpp: float,
    scheme: str,
    inventory: _PrimaryInventory | None,
    cap: float | None = None,
) -> float:
    """MB the transformer holds once the job runs ``scheme``: the stated size at ``effective_bpp``
    per parameter, plus what each parameter class holds beyond that (``bytes_above``), capped
    so the off-size share never exceeds the stated size (``cap``, the ``_share_cap`` of the
    inventory; computed here when not given). Raises ``InventoryUnavailable``."""
    if inventory is None:
        raise InventoryUnavailable
    if cap is None:
        cap = _share_cap(full_mb, inventory.off_mb(scheme, native_bpp, effective_bpp))
    return full_mb * effective_bpp / native_bpp + cap * inventory.bytes_above(
        scheme, native_bpp, effective_bpp
    ) / (1024 * 1024)


def _uninventoried_weights_mb(full_mb: float, native_bpp: float, effective_bpp: float) -> float:
    """One precision for every parameter: only for a transformer with no inventory, with a warning."""
    return full_mb * effective_bpp / native_bpp


def _block_swap_credit_mb(
    definition: Any,
    config: dict[str, Any],
    scheme: str,
    native_bpp: float,
    effective_bpp: float,
    inventory: _PrimaryInventory | None,
    cap: float = 1.0,
) -> float:
    """MB of backbone weights that ``block_swap_config`` moves off the device.

    ``block_swap_config`` maps a ``block_topology`` group name to a PERCENT of
    that group's blocks; the count is ``round(count * pct / 100)`` — the same
    expression ``PipelineOptimization._configure_block_swapping`` swaps by.
    ``approx_vram_mb`` is the group's stated size of ONE block at the native
    dtype, so a quantized backbone is credited at ``effective_bpp / native_bpp`` of
    it. A block leaves with its share of what the weights row charges off that size
    (``bytes_above`` under the group's ``attr_path``, scaled by the row's own ``cap``):
    every parameter at the precision it was charged. With no inventory (the row's
    one-precision branch) the first term alone.
    """
    swap_config = config.get("block_swap_config") or {}
    if not isinstance(swap_config, dict) or not swap_config:
        return 0.0
    credit = 0.0
    for group in getattr(definition, "block_topology", None) or []:
        if not isinstance(group, dict):
            group = getattr(group, "__dict__", {})
        try:
            pct = int(swap_config.get(group.get("name"), 0) or 0)
            count = int(group.get("count", 0) or 0)
            block_mb = float(group.get("approx_vram_mb", 0) or 0)
        except (TypeError, ValueError):
            continue
        if pct <= 0 or count <= 0 or block_mb <= 0:
            continue
        on_card_mb = block_mb * effective_bpp / native_bpp
        attr_path = str(group.get("attr_path") or "")
        if inventory is not None and attr_path:
            above = inventory.bytes_above(scheme, native_bpp, effective_bpp, prefix=f"{attr_path}.")
            on_card_mb += cap * above / inventory.blocks(attr_path, count) / (1024 * 1024)
        credit += min(round(count * pct / 100), count) * on_card_mb
    return credit


#: Bytes per element of the bias of a Linear whose weight a scheme quantizes, where the scheme
#: leaves it at another precision than the one it was loaded in (every other scheme: as loaded).
#: int4: ``quantizers/torchao.py`` ``_quantize_in_bf16`` casts each whole non-bf16 Linear to bf16
#: and casts back only a layer left unquantized, so a quantized layer's bias ends bf16.
#: nf4: ``quantizers/bitsandbytes.py`` ``_quantize_nf4`` builds a new ``Linear4bit`` in the default
#: dtype and ``_transfer_weights`` copies the bias into it: float32 until the layer's first forward
#: narrows it to the compute dtype. The row budgets the float32 bias.
#: int8, fp8, nvfp4: ``quantize_`` replaces the weight alone; the bias stays as loaded.
_LINEAR_BIAS_BPP: dict[str, float] = {"int4": 2, "nf4": 4}


@dataclass(frozen=True)
class _PrimaryInventory:
    """Every parameter of a transformer with its class, from a meta-device instance of its class.

    ``params`` is each parameter's qualified name, element count and class: ``kept`` (loaded in
    float32 and never quantized), ``linear`` (the weight of a Linear every scheme quantizes),
    ``linear_no_nvfp4`` (the weight of a Linear nvfp4 leaves as loaded: 16 does not divide a
    dim), ``linear_bias`` (the bias of a Linear of either class) and ``other`` (norms,
    convolutions, embeddings, bare parameters: no backend quantizes them). ``lengths`` is the
    length of every ``ModuleList`` of the instance, by qualified name.
    """

    params: tuple[tuple[str, int, str], ...] = ()
    lengths: tuple[tuple[str, int], ...] = ()

    @staticmethod
    def bpp(cls: str, scheme: str, native_bpp: float, effective_bpp: float) -> float:
        """Bytes per element a parameter of class ``cls`` holds once the job runs ``scheme``."""
        if cls == "kept":
            return _KEPT_BPP
        if cls == "linear":
            return effective_bpp
        if cls == "linear_no_nvfp4":
            return native_bpp if scheme == "nvfp4" else effective_bpp
        if cls == "linear_bias":
            return _LINEAR_BIAS_BPP.get(scheme, native_bpp)
        return native_bpp

    def bytes_above(self, scheme: str, native_bpp: float, effective_bpp: float, prefix: str = "") -> float:
        """Bytes the parameters under ``prefix`` hold beyond ``effective_bpp`` each."""
        return sum(
            numel * (self.bpp(cls, scheme, native_bpp, effective_bpp) - effective_bpp)
            for name, numel, cls in self.params
            if name.startswith(prefix)
        )

    def off_mb(self, scheme: str, native_bpp: float, effective_bpp: float) -> float:
        """Native MB of the parameters ``bytes_above`` charges at another size than ``effective_bpp``."""
        return sum(
            numel * native_bpp
            for _, numel, cls in self.params
            if self.bpp(cls, scheme, native_bpp, effective_bpp) != effective_bpp
        ) / (1024 * 1024)

    def blocks(self, attr_path: str, count: int) -> int:
        """The length of the ``ModuleList`` at ``attr_path``, else ``count``."""
        return dict(self.lengths).get(attr_path) or count


def _transformer_class(family: str, name: str) -> type | None:
    """The transformer class ``name``: diffusers' own, else the family's vendored export."""
    try:
        import diffusers

        cls = getattr(diffusers, name, None)
    except Exception:
        cls = None
    if cls is None:
        try:
            cls = getattr(importlib.import_module(f"app.engine.models.families.{family}.vendor"), name, None)
        except Exception:
            cls = None
    return cls if isinstance(cls, type) else None


def _primary_inventory(definition: Any) -> _PrimaryInventory | None:
    """Every parameter of the definition's transformer with its class, or ``None``.

    The class is ``transformer._class_name`` from ``architecture_params``, built on the meta
    device from the ``transformer.*`` config there (keys the class does not take are left out,
    and a key the definition does not state takes the class default). ``None`` when no class is
    stated, or it cannot be found or built.
    """
    arch = getattr(definition, "architecture_params", {}) or {}
    name = arch.get("transformer._class_name")
    family = getattr(definition, "family", None) or ""
    if not isinstance(name, str) or not name:
        return None
    cls = _transformer_class(family, name)
    if cls is None:
        return None
    config = {k[len("transformer."):]: v for k, v in arch.items() if k.startswith("transformer.")}
    try:
        accepted = set(inspect.signature(cls.__init__).parameters)
        key = json.dumps({k: v for k, v in config.items() if k in accepted}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    return _meta_inventory(cls, key)


def _inventory_of(model: Any) -> _PrimaryInventory:
    """The class of every parameter of a built ``model``, by the rules its loader and quantizer apply.

    A parameter is ``kept`` when the factory skips its module (``fp32_module_names``) or when a
    declared name is a whole segment of its own path: diffusers loads such a parameter in float32
    even when it is no module's (WAN's ``scale_shift_table``), and no backend quantizes a bare one.
    A Linear is quantized where torchao's own filter takes it (``_default_filter``); nvfp4 takes
    only those ``_nvfp4_quantizable`` passes.
    """
    from torch import nn

    from app.engine.factories.quantization import fp32_module_names
    from app.engine.factories.quantizers.torchao import _default_filter, _nvfp4_quantizable

    kept_modules = fp32_module_names(model)
    declared = [str(n) for n in (getattr(type(model), "_keep_in_fp32_modules", None) or []) if n]
    linear: dict[str, str] = {}
    for name, module in model.named_modules():
        if name in kept_modules or not _default_filter(module, name):
            continue
        linear[name] = "linear" if _nvfp4_quantizable(module, name) else "linear_no_nvfp4"
    params = []
    for name, p in model.named_parameters():
        owner, _, leaf = name.rpartition(".")
        if owner in kept_modules or any(m in name.split(".") for m in declared):
            cls = "kept"
        elif owner in linear and leaf == "weight":
            cls = linear[owner]
        elif owner in linear and leaf == "bias":
            cls = "linear_bias"
        else:
            cls = "other"
        params.append((name, p.numel(), cls))
    lengths = tuple(
        (name, len(module)) for name, module in model.named_modules() if name and isinstance(module, nn.ModuleList)
    )
    return _PrimaryInventory(tuple(params), lengths)


@functools.lru_cache(maxsize=128)  # keyed on the config JSON, which a definition edit can change
def _meta_inventory(cls: type, config_json: str) -> _PrimaryInventory | None:
    try:
        import torch

        with torch.device("meta"):
            model = cls.from_config(json.loads(config_json))
        return _inventory_of(model)
    except Exception as exc:  # the estimator must answer for every input
        logger.warning("vram_estimate_inventory_failed", cls=getattr(cls, "__name__", str(cls)), error=str(exc))
        return None


def _latent_frames_for_rule(num_frames: int, rule: str | None, temporal_ratio: int) -> int:
    """Latent frames of a clip under the definition's ``Nn+M`` frame rule.

    The VAE encodes a head of ``M`` pixel frames and then chunks of ``N``; each
    piece costs ``ceil(piece / t)`` latent frames. ``4n+1`` at t=4 gives
    ``n + 1`` (the familiar ``(F-1)//4 + 1``); ``17n+5`` at t=4 gives
    ``5n + 2`` — 32 latent frames at 107, where ``(F-1)//4 + 1`` says 27.
    """
    t = max(int(temporal_ratio or 1), 1)
    frames = max(int(num_frames or 1), 1)
    from app.engine.components.bucketing import BucketManager

    parsed = BucketManager._parse_frame_step(rule)
    if parsed is None or frames < parsed[1]:
        return max((frames - 1) // t + 1, 1)
    step, offset = parsed
    return (frames - offset) // step * -(-step // t) + -(-offset // t)


def _token_inventory_activations_mb(
    arch: dict,
    config: dict[str, Any],
    resolution: int,
    batch_size: int,
    grad_checkpointing: bool,
    report: VRAMReport,
) -> float | None:
    """Activation MB from the sequence the transformer really sees, or ``None``
    when the definition does not state ``transformer.residual_stream_dtype``.

    Every factor is stated by the definition or the run config:

    * rows = latent frames (``video.frame_rule`` / ``video.vae_temporal``) x
      ``(resolution / video.vae_spatial / patch)²`` + audio rows
      (``num_frames / video.frame_rate x audio.latent_rate``, the trainer's
      ``packing.audio_latent_num_frames``) + ``te.max_length`` text rows — the
      stated CEILING; a short caption packs fewer.
    * checkpointing ON keeps one residual-stream boundary per layer
      (``depth x rows x hidden x stream bytes``) plus ONE block's working set
      for the recompute; OFF keeps every block's working set.

    The working set is an INVENTORY, not a fitted scalar: the tensors one H3
    block keeps for backward, counted per width class off the allocator
    snapshot of the measured step (``gate5-memprofile.json``, artifact of commit
    7cabd483: 18 805 rows; 2 x 1028.4 MB, 5 x 514.2, 2 x 385.6, 5 x 257.1,
    11 x 192.8). 514.2 MB is both ``2 B x ffn_dim`` and ``4 B x heads x
    head_dim`` on H3 (28 672 either way) — the snapshot cannot tell them apart
    and the class is booked as FFN-wide. The rope tables of that snapshot
    (~735 MB) have no stated derivation and are left out.
    """
    stated = arch.get("transformer.residual_stream_dtype")
    if not stated:
        return None
    dtype_key = str(stated) if str(stated).startswith("torch.") else f"torch.{stated}"
    stream_bytes = _DTYPE_BYTES.get(dtype_key)
    if stream_bytes is None:
        report.warnings.append(
            f"Unknown transformer.residual_stream_dtype '{stated}' — activation estimate "
            f"falls back to the generic term."
        )
        return None

    hidden = int(arch.get("transformer.hidden_size") or arch.get("hidden_size") or 0)
    depth = int(arch.get("depth") or 0)
    ffn = int(arch.get("transformer.ffn_dim") or 0)
    attn = int(arch.get("transformer.num_attention_heads") or 0) * int(
        arch.get("transformer.attention_head_dim") or 0
    )
    if min(hidden, depth, ffn, attn) <= 0:
        report.warnings.append(
            "transformer.residual_stream_dtype is stated without hidden_size / depth / "
            "ffn_dim / attention dims — activation estimate falls back to the generic term."
        )
        return None

    patch = [*list(arch.get("transformer.patch_size") or []), 1, 1, 1][:3]
    pt, ph, pw = (max(int(v), 1) for v in patch)
    vae_spatial = max(int(arch.get("video.vae_spatial", 8) or 8), 1)
    num_frames = int(config.get("num_frames", 1) or 1)
    latent_frames = _latent_frames_for_rule(
        num_frames, arch.get("video.frame_rule"), int(arch.get("video.vae_temporal", 1) or 1)
    )
    rows = (
        max(latent_frames // pt, 1)
        * (resolution // vae_spatial // ph)
        * (resolution // vae_spatial // pw)
    )
    fps = float(arch.get("video.frame_rate") or 0)
    audio_rate = float(arch.get("audio.latent_rate") or 0)
    if arch.get("has_audio") and fps > 0 and audio_rate > 0:
        rows += max(int(round(num_frames / fps * audio_rate)), 1)
    rows += int(arch.get("te.max_length") or 0)

    block_bytes_per_row = (
        2 * 4 * ffn  # fp32, FFN-wide
        + 5 * 2 * ffn  # bf16, FFN-wide (see the docstring on this class)
        + 2 * stream_bytes * hidden  # residual-stream copies
        + 5 * 2 * attn  # bf16 q / k / v / attention output
        + 11 * 2 * hidden  # bf16, hidden-wide
    )
    boundary_bytes_per_row = stream_bytes * hidden
    if grad_checkpointing:
        per_row = depth * boundary_bytes_per_row + block_bytes_per_row
    else:
        per_row = depth * block_bytes_per_row
    return rows * per_row * max(int(batch_size), 1) / (1024 * 1024)


def _resolve_caps(definition: Any) -> dict:
    """Resolve the merged capability descriptor for *definition*.

    Returns the ``capabilities`` sub-dict from
    :func:`app.engine.core.archetypes.resolve_capabilities` (which merges the
    archetype template with the family's ``capability_overrides``), or an empty
    dict when the definition can't be resolved (unknown family, dict stub in a
    unit test, registry not initialised). Best-effort and never raises — the
    estimator must keep working for every input.
    """
    try:
        from app.engine.core.archetypes import resolve_capabilities

        return resolve_capabilities(definition).get("capabilities", {}) or {}
    except Exception:
        return {}


def _is_video_definition(definition: Any) -> bool:
    """True when *definition* describes a video family.

    Prefers the resolved ``is_video`` capability flag; falls back to the
    presence of a ``video.vae_temporal`` architecture param so the temporal
    scaling still kicks in even if the family lookup fails. Image families have
    neither, so this returns False and the estimate is unchanged.
    """
    if _resolve_caps(definition).get("is_video", False):
        return True
    arch = getattr(definition, "architecture_params", {}) or {}
    return "video.vae_temporal" in arch


#: Interchangeable names for the PRIMARY trainable component. The alias walk is
#: valid only within this group — a definition that calls its backbone
#: ``transformer`` still answers a lookup for ``unet`` and vice versa.
_PRIMARY_KEYS: tuple[str, ...] = ("transformer", "unet", "model")


def _get_component_disk_mb(size_mb: dict, key: str) -> float:
    """Look up on-disk component size in MB from model_size_mb dict.

    For the primary component, any of :data:`_PRIMARY_KEYS` answers. For every
    OTHER component (``text_encoder``, ``vae``, …) only the exact key answers.
    Returns 0 when not found, which sends the caller to the param-count
    fallback table.

    The alias walk used to be unconditional — ``(key, "transformer", "unet")``
    for every key — so a definition shipping a primary size but no
    ``text_encoder``/``vae`` had the TRANSFORMER size returned as both. Two
    shipped definitions matched (``bernini_r_14b``, ``k5_i2v_pro_sft_5s``) and
    reported caching peaks of 55.6 GB / 74.7 GB against real figures of roughly
    12.6 GB / 18.3 GB; since ``peak_mb = max(training, caching)`` that surfaced
    as a false "won't fit" on cards that fit the run comfortably.
    """
    candidates = _PRIMARY_KEYS if key in _PRIMARY_KEYS else (key,)
    for k in candidates:
        val = size_mb.get(k, 0)
        if val > 0:
            return float(val)
    return 0.0


def _get_primary_params(family: str, arch: dict, key: str = "unet") -> float:
    """Get primary model param count in billions (fallback only)."""
    # Try architecture params first (from introspection)
    total_params = arch.get("total_params", 0)
    if total_params > 0:
        return total_params / 1e9

    # Fall back to well-known sizes
    family_data = _FAMILY_PARAMS.get(family, {})
    for k in (key, "transformer", "unet", "model"):
        if k in family_data:
            return family_data[k]
    return 2.0  # conservative default


def _get_te_params(family: str) -> float:
    """Get total text encoder param count in billions (fallback only).

    A *known* family that declares one or more ``text_encoder*`` keys is
    authoritative — including the case where they sum to 0.0 (e.g. unified
    pixel-space models like HiDream-O1 that have no external text encoder).
    Only fall back to the generic ~350M default for families we don't know.
    """
    family_data = _FAMILY_PARAMS.get(family, {})
    te_keys = [v for k, v in family_data.items() if "text_encoder" in k]
    if te_keys:
        return sum(te_keys)
    return 0.35  # default ~350M for unknown families


class TextEncoderConfigIncomplete(ValueError):
    """A text encoder's config states too little to price its quantized size."""

    def __init__(self, prefix: str, missing: str) -> None:
        super().__init__(
            f"Text encoder config '{prefix}' states no {missing} — the quantized encoder is budgeted at its loaded size."
        )


def _positive_int(value: Any) -> int | None:
    """``value`` as a positive whole number, or None: NaN, infinities and fractions count as unstated."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not (math.isfinite(value) and value.is_integer()):
        return None
    return int(value) if value > 0 else None


def _sub_config(config: dict[str, Any], name: str) -> dict[str, Any]:
    """``config[name]`` as a dict, completed by its flattened ``name.<field>`` keys."""
    dotted = {key[len(name) + 1:]: value for key, value in config.items() if key.startswith(f"{name}.")}
    nested = config.get(name)
    return {**dotted, **nested} if isinstance(nested, dict) else dotted


def _te_config_field(config: dict[str, Any], names: tuple[str, ...]) -> int | None:
    """The first positive value of ``names``: top level first, then ``text_config``, then ``text_config_dict``."""
    for source in (config, _sub_config(config, "text_config"), _sub_config(config, "text_config_dict")):
        for name in names:
            value = _positive_int(source.get(name))
            if value is not None:
                return value
    return None


def _te_embedding_params(config: dict[str, Any], prefix: str) -> int:
    """``vocab_size × width`` of a text encoder's input embedding, from its config.

    The input embedding is no Linear, so no quantization backend converts it: it stays at the
    encoder's loaded precision whatever its class. Raises ``TextEncoderConfigIncomplete`` when the
    config states no positive vocabulary or width.
    """
    vocab = _te_config_field(config, ("vocab_size",))
    if vocab is None:
        raise TextEncoderConfigIncomplete(prefix, "vocab_size")
    width = _te_config_field(config, ("hidden_size", "d_model"))
    if width is None:
        raise TextEncoderConfigIncomplete(prefix, "hidden_size")
    return vocab * width


def _t5_wo_params(config: dict[str, Any]) -> int:
    """T5's and UMT5's ``wo``, which the model declares float32: one ``d_ff × d_model`` matrix (no bias) per layer.

    Raises ``KeyError`` naming the first field the config does not state as a positive number.
    """
    values = [_positive_int(config.get(name)) for name in ("num_layers", "d_model", "d_ff")]
    for name, value in zip(("num_layers", "d_model", "d_ff"), values):
        if value is None:
            raise KeyError(name)
    return math.prod(values)


#: Text-encoder classes that keep parameters unquantized under QuantizationFactory BEYOND their
#: input embedding (which every class keeps), with that parameter count from the encoder's config.
_TE_KEPT_PARAMS: dict[str, Any] = {
    "T5EncoderModel": _t5_wo_params,
    "UMT5EncoderModel": _t5_wo_params,
}

_TE_PREFIX = re.compile(r"te\d*")


def _te_extra_params(class_name: str, config: dict[str, Any], label: str) -> int:
    """What ``_TE_KEPT_PARAMS`` lists for ``class_name`` (0 for a class it does not list)."""
    extra = _TE_KEPT_PARAMS.get(class_name)
    if extra is None:
        return 0
    try:
        return extra(config)
    except KeyError as exc:
        raise TextEncoderConfigIncomplete(label, str(exc.args[0])) from exc


def _te_class_name(arch: dict[str, Any], prefix: str) -> str | None:
    classes = arch.get(f"{prefix}.architectures")
    name = classes[0] if isinstance(classes, list) and classes else arch.get(f"{prefix}._class_name")
    return name if isinstance(name, str) else None


def _te_unquantized_params(arch: dict[str, Any]) -> int:
    """The parameters every text encoder of a definition keeps unquantized, summed.

    Each encoder's config sits in ``architecture_params`` under its own prefix (``te.``,
    ``te2.``, ...), its class in ``<prefix>.architectures`` or ``<prefix>._class_name``: its input
    embedding, plus what ``_TE_KEPT_PARAMS`` lists for its class. Raises
    ``TextEncoderConfigIncomplete`` for the first encoder it cannot price, and when ``arch`` states
    no encoder config at all.
    """
    prefixes = sorted(
        {head for key in arch if (head := key.partition(".")[0]) != key and _TE_PREFIX.fullmatch(head)}
    )
    if not prefixes:
        raise TextEncoderConfigIncomplete("te", "vocab_size")
    total = 0
    for prefix in prefixes:
        config = _sub_config(arch, prefix)
        total += _te_embedding_params(config, prefix)
        total += _te_extra_params(_te_class_name(arch, prefix) or "", config, prefix)
    return total


def quantized_te_mb(full_mb: float, unquantized_params: int, loaded_bpp: float, scheme: str) -> float:
    """MB of a text encoder of ``full_mb`` at its loaded precision once quantized to ``scheme``.

    The only place a quantized text encoder is priced: ``unquantized_params`` (its input embedding
    and what its class keeps float32) stay at ``loaded_bpp``, the rest takes the scheme's bits.
    ``none``, ``bf16`` and an unknown scheme leave the encoder as loaded.
    """
    if scheme in ("none", "bf16") or scheme not in _QUANT_BITS:
        return full_mb
    kept_mb = min(unquantized_params * loaded_bpp / (1024 * 1024), full_mb)
    return (full_mb - kept_mb) * ((_QUANT_BITS[scheme] / 8) / loaded_bpp) + kept_mb


def te_unquantized_params_of(module: Any) -> int:
    """What a live text encoder keeps unquantized: the count ``_te_unquantized_params`` reads from its config.

    Its input embedding's parameters, plus what ``_TE_KEPT_PARAMS`` lists for its class. A class's
    other declared-float32 modules are in neither count. Raises ``TextEncoderConfigIncomplete``
    when the module has no input embedding.
    """
    name = type(module).__name__
    try:
        weight = getattr(module.get_input_embeddings(), "weight", None)
    except (AttributeError, NotImplementedError):
        weight = None
    if weight is None:
        raise TextEncoderConfigIncomplete(name, "input embedding")
    extra = _te_extra_params(name, module.config.to_dict(), name) if name in _TE_KEPT_PARAMS else 0
    return int(weight.numel()) + extra


def quantized_te_report(module: Any, scheme: str) -> dict[str, Any]:
    """The before / after MB of quantizing a live text encoder to ``scheme``, priced by ``quantized_te_mb``.

    An encoder that cannot be priced keeps ``after_mb == before_mb`` and says why under ``unpriced``:
    the report only fills a log line on the load path, so nothing it cannot read stops the job.
    """
    params = list(module.parameters())
    if not params:
        return {"before_mb": 0.0, "after_mb": 0.0, "savings_pct": 0}
    loaded_bpp = params[0].element_size()
    before_mb = sum(p.numel() * p.element_size() for p in params) / (1024 * 1024)
    if scheme not in ("none", "bf16") and scheme not in _QUANT_BITS:
        return {"before_mb": before_mb, "after_mb": before_mb, "savings_pct": 0,
                "unpriced": f"scheme {scheme!r} has no priced bit width"}
    try:
        after_mb = quantized_te_mb(before_mb, te_unquantized_params_of(module), loaded_bpp, scheme)
    except (TextEncoderConfigIncomplete, AttributeError, NotImplementedError, TypeError) as exc:
        return {"before_mb": before_mb, "after_mb": before_mb, "savings_pct": 0, "unpriced": f"{type(exc).__name__}: {exc}"}
    savings = round((1 - after_mb / before_mb) * 100, 1) if before_mb > 0 else 0
    return {"before_mb": before_mb, "after_mb": after_mb, "savings_pct": savings}


def _te_quant_scheme(config: dict[str, Any]) -> str:
    """The scheme the job quantizes its text encoders to: none while it trains them."""
    if config.get("train_text_encoder"):
        return "none"
    return config.get("te_quantization", "none")


def _get_vae_params(family: str) -> float:
    """Get VAE param count in billions (fallback only)."""
    return _FAMILY_PARAMS.get(family, {}).get("vae", 0.08)


def _bytes_per_param(dtype_str: str) -> int:
    """Get bytes per parameter for a dtype string."""
    return _DTYPE_BYTES.get(dtype_str, 2)  # default bf16


def _precision_for(precision: dict, key: str) -> str:
    """Detected dtype for *key*, honouring the primary-component aliases.

    ``detected_precision`` names the backbone "transformer" on DiT families and
    "unet" on sdxl/dreamlite; a caller asking for either must find whichever the
    definition actually recorded. Falls back to bf16 (the near-universal load
    dtype) when nothing matches.
    """
    candidates = _PRIMARY_KEYS if key in _PRIMARY_KEYS else (key,)
    for k in candidates:
        val = precision.get(k)
        if val:
            return str(val)
    return "torch.bfloat16"


def _sane_calibration(k: Any, field: str, report: VRAMReport) -> float | None:
    """Validate a per-component calibration multiplier.

    Returns the multiplier when it is a positive number inside the plausible
    ``[_CALIB_MIN, _CALIB_MAX]`` band, else ``None`` (caller leaves the
    component uncalibrated). An out-of-band value indicates stale/orphaned or
    unit-corrupt stats, so it is ignored and a warning is recorded rather than
    inflating the estimate by an order of magnitude.
    """
    try:
        k = float(k)
    except (TypeError, ValueError):
        return None
    if k <= 0:
        return None
    if k < _CALIB_MIN or k > _CALIB_MAX:
        report.warnings.append(
            f"Ignored an implausible VRAM calibration factor for {field} "
            f"({k:.2f}× — outside {_CALIB_MIN}–{_CALIB_MAX}×). The stored "
            f"per-definition stats look stale or corrupt; using the analytic "
            f"estimate for this component."
        )
        return None
    return k


def _check_quant_compat(
    scheme: str,
    label: str,
    report: VRAMReport,
    config: dict[str, Any],
    *,
    backend_key: str = "quantization_backend",
) -> None:
    """Add a warning to *report* if *scheme* isn't supported on this GPU.

    ``backend_key`` names the config key holding the backend preference for
    THIS scheme — the two branches below used to read each other's key
    (the nvfp4 branch read ``te_quantization_backend`` even when checking the
    model, and the fp8 branch read ``quantization_backend`` even when checking
    the TE), so one of the two callers always resolved its fallback against the
    wrong backend preference.
    """
    if scheme in ("none", "bf16"):
        return

    try:
        import torch

        if not torch.cuda.is_available():
            return
        cap = torch.cuda.get_device_capability()
        sm = cap[0] * 10 + cap[1]
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        return

    requirement: str | None = None
    if scheme == "nvfp4" and sm < 100:
        requirement = "Blackwell (SM ≥ 100)"
    elif scheme == "fp8" and sm < 89:
        requirement = "Ada/Hopper/Blackwell (SM ≥ 89)"
    if requirement is None:
        return

    from app.engine.factories.quantization import QuantizationFactory

    # validate_and_fallback returns (BACKEND, SCHEME). Unpacking it as
    # (fallback, scheme) swapped the two: the message then named the backend as
    # the fallback scheme AND rewrote ``scheme`` to the resolved fallback, so it
    # claimed the fallback itself required Blackwell ("'nf4' requires
    # Blackwell…"). Keep the REQUESTED scheme for the requirement clause and
    # report the resolved scheme as the fallback.
    _backend, fallback_scheme = QuantizationFactory.validate_and_fallback(
        scheme, config.get(backend_key, "auto")
    )
    report.warnings.append(
        f"{label} '{scheme}' requires {requirement} but {gpu_name} has SM {sm}. "
        f"Will fall back to '{fallback_scheme}' at runtime."
    )
