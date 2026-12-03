"""Cross-family trainer→driver seam contract (B-TEST-6).

The historical bug class (only ever regression-tested for krea2, see
``backend/app/engine/tests/test_krea2_family.py``): a family trainer's
overrides — ``_update_primary_model`` (must sync the DRIVER's primary-model
reference, which the base method does NOT do), the ``encode_text`` return-shape
contract, and the primary-model alias — silently drift and unit mocks hide it
until GPU UAT.

This pins those contracts for every remaining override-carrying family with a
PARAMETRIZED real-seam test: the REAL trainer method runs against the REAL
driver (real classes, real bound methods); the only stubs are leaf models /
pre-seeded caches — nothing mocks the trainer→driver boundary under test.

Per-family capability table below (``FAMILIES``): each entry declares which
driver attribute holds the primary model, the trainer alias name, and the
documented ``encode_text`` return contract (or ``None`` where the family does
not override encode — hidream_o1 uses the base encode path).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch
import torch.nn as nn

from app.engine.core.text_encoding import TextEncoderOutput


# ── Leaf stub model (a real nn.Module, never a mock) ──────────────────────
class _Stub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tag = nn.Parameter(torch.zeros(1))


_DT = torch.float32
_D = 8   # feature dim
_L = 4   # sequence length
_P = 6   # pooled dim
_CAPS = ["a caption", "another caption"]  # B = 2


# ── encode_text cache seeders (one per documented contract) ───────────────
def _seed_tuple_emb_mask(caps: list[str]) -> dict[str, Any]:
    """(emb[L,D], mask[L]) — ernie / ideogram."""
    return {c: (torch.randn(_L, _D), torch.ones(_L, dtype=torch.long)) for c in caps}


def _seed_tuple_layered(caps: list[str]) -> dict[str, Any]:
    """(feat[4,L,D], mask[L]) — microsoft_lens (extra leading layer dim)."""
    return {c: (torch.randn(4, _L, _D), torch.ones(_L, dtype=torch.long)) for c in caps}


def _seed_tensor(caps: list[str]) -> dict[str, Any]:
    """[1,L,D] raw tensor — flux2 / wan21 / wan22."""
    return {c: torch.randn(1, _L, _D) for c in caps}


def _seed_teo_triple(caps: list[str]) -> dict[str, Any]:
    """(emb[1,L,D], pooled[1,P], mask[1,L]) — ltx2 TextEncoderOutput."""
    return {
        c: (torch.randn(1, _L, _D), torch.randn(1, _P), torch.ones(1, _L, dtype=torch.long))
        for c in caps
    }


def _seed_tuple4(caps: list[str]) -> dict[str, Any]:
    """(emb[1,L,D], mask[1,L], emb2[1,L,D], mask2[1,L]) — hunyuan_video15
    (dual TE: Qwen2.5-VL + ByT5 glyph channel, batched by cat)."""
    return {
        c: (
            torch.randn(1, _L, _D),
            torch.ones(1, _L, dtype=torch.long),
            torch.randn(1, _L, _D),
            torch.zeros(1, _L, dtype=torch.long),
        )
        for c in caps
    }


def _seed_teo_k5_triple(caps: list[str]) -> dict[str, Any]:
    """(emb[1,L,D], pooled[1,P], cu_seqlens[2] int32) — kandinsky5's dual-TE
    triple (te3 is cu_seqlens, the family's padding-mask replacement)."""
    return {
        c: (
            torch.randn(1, _L, _D),
            torch.randn(1, _P),
            torch.tensor([0, _L], dtype=torch.int32),
        )
        for c in caps
    }


def _seed_tensor_no_batch(caps: list[str]) -> dict[str, Any]:
    """[L,D] raw tensor (no leading batch dim) — sdxl (its cache stacks, not cats)."""
    return {c: torch.randn(_L, _D) for c in caps}


def _seed_variable_tensor(caps: list[str]) -> dict[str, Any]:
    """[Li,D] raw tensor — zimage (variable-length, non-padded per-sample)."""
    return {c: torch.randn(_L, _D) for c in caps}


def _seed_ming_streams(caps: list[str]) -> dict[str, Any]:
    """(query[Q,D], direct[Li,D]) — ming_image's two caption streams."""
    return {c: (torch.randn(_L, _D), torch.randn(_L + 1, _D)) for c in caps}


def _seed_tuple2_batched(caps: list[str]) -> dict[str, Any]:
    """(emb[1,L,D], mask[1,L]) — ace_step15's (encoder_hidden_states,
    encoder_attention_mask) cache; batch-dim-1 per entry (each item is
    encoded ALONE, mirroring the LatentManager-style per-item TE cache)."""
    return {c: (torch.randn(1, _L, _D), torch.ones(1, _L, dtype=torch.bool)) for c in caps}


# ── encode_extra seeders (secondary per-caption caches some families keep
# alongside ``text_cache`` — e.g. a split-out CLIP-pooled cache) ───────────
def _seed_pooled_1d_batch(caps: list[str]) -> dict[str, Any]:
    """[1,P] pooled — flux1's ``_clip_pooled_cache`` (cat-assembled)."""
    return {c: torch.randn(1, _P) for c in caps}


def _seed_pooled_no_batch(caps: list[str]) -> dict[str, Any]:
    """[P] pooled — sdxl's ``_pooled_cache`` (stack-assembled)."""
    return {c: torch.randn(_P) for c in caps}


# ── encode_text return-contract checks ────────────────────────────────────
def _check_tuple2_3d(out: Any) -> None:
    assert isinstance(out, tuple) and len(out) == 2, f"expected 2-tuple, got {type(out)}"
    emb, mask = out
    assert emb.ndim == 3 and emb.shape[0] == 2, f"emb must be [B,S,D], got {tuple(emb.shape)}"
    assert mask.ndim == 2 and mask.shape[0] == 2


def _check_tuple2_4d(out: Any) -> None:
    assert isinstance(out, tuple) and len(out) == 2, f"expected 2-tuple, got {type(out)}"
    emb, mask = out
    assert emb.ndim == 4 and emb.shape[0] == 2, f"emb must be [B,4,S,D], got {tuple(emb.shape)}"
    assert mask.ndim == 2 and mask.shape[0] == 2


def _check_tensor_3d(out: Any) -> None:
    assert isinstance(out, torch.Tensor), f"expected raw Tensor, got {type(out)}"
    assert out.ndim == 3 and out.shape[0] == 2, f"expected [B,L,D], got {tuple(out.shape)}"


def _check_teo(out: Any) -> None:
    assert isinstance(out, TextEncoderOutput), f"expected TextEncoderOutput, got {type(out)}"
    assert out.embeddings.shape[0] == 2
    assert out.attention_mask is not None and out.pooled is not None


def _check_teo_emb_mask(out: Any) -> None:
    """TextEncoderOutput(embeddings [B,S,D], attention_mask [B,S]), no pooled — minimax_h3."""
    assert isinstance(out, TextEncoderOutput), f"expected TextEncoderOutput, got {type(out)}"
    assert out.embeddings.ndim == 3 and out.embeddings.shape[0] == 2
    assert out.attention_mask is not None and out.attention_mask.shape == out.embeddings.shape[:2]
    assert out.pooled is None


def _check_tuple4(out: Any) -> None:
    assert isinstance(out, tuple) and len(out) == 4, f"expected 4-tuple, got {type(out)}"
    emb, mask, emb2, mask2 = out
    assert emb.ndim == 3 and emb.shape[0] == 2, f"emb must be [B,L,D], got {tuple(emb.shape)}"
    assert mask.ndim == 2 and mask.shape[0] == 2
    assert emb2.ndim == 3 and emb2.shape[0] == 2, f"emb2 must be [B,L,D], got {tuple(emb2.shape)}"
    assert mask2.ndim == 2 and mask2.shape[0] == 2


def _check_teo_k5(out: Any) -> None:
    assert isinstance(out, TextEncoderOutput), f"expected TextEncoderOutput, got {type(out)}"
    assert out.embeddings.ndim == 3 and out.embeddings.shape[0] == 2
    assert out.pooled is not None and out.pooled.shape == (2, _P)
    # attention_mask carries cu_seqlens: int32 [B+1], left-padded with 0.
    cu = out.attention_mask
    assert cu is not None and cu.dtype == torch.int32
    assert cu.shape == (3,) and int(cu[0]) == 0


def _check_ming_conditioning(out: Any) -> None:
    from app.engine.models.families.ming_image.driver import MingConditioning

    assert isinstance(out, MingConditioning), f"expected MingConditioning, got {type(out)}"
    assert [tuple(q.shape) for q in out.query] == [(_L, _D)] * 2
    assert [tuple(d.shape) for d in out.direct] == [(_L + 1, _D)] * 2


def _check_list_tensor(out: Any) -> None:
    assert isinstance(out, list) and len(out) == 2, f"expected list[Tensor] len 2, got {type(out)}"
    for t in out:
        assert isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[-1] == _D, (
            f"expected per-sample [Li,D], got {tuple(t.shape)}"
        )


@dataclass
class FamilySpec:
    id: str
    trainer_path: str          # "module:ClassName"
    driver_path: str
    driver_primary_attr: str   # attr get_primary_model reads / _update writes on driver
    trainer_alias: str         # trainer-side alias attr (settable — never a property)
    expert_slots: bool = False  # wan22: also mirrors onto the active-expert slot
    # Read-only property (e.g. qwen_image's ``transformer`` delegating to
    # ``self.model``) that must ALSO resolve to the new model post-update —
    # a stale property is exactly the historical krea2 bug class.
    property_alias: str | None = None
    encode_kind: str | None = None
    encode_seed: Callable[[list[str]], dict[str, Any]] | None = None
    encode_check: Callable[[Any], None] | None = None
    # Cache-key transform applied to each caption when SEEDING text_cache —
    # identity for every family whose cache is keyed by the raw caption
    # string. ace_step15 composes (caption, lyrics) into one key (see its
    # trainer's ``_compose_key``); the test always calls ``encode_text``
    # with no ``batch=`` kwarg, so lyrics resolves to "" for every caption.
    cache_key_fn: Callable[[str], str] | None = None
    # Secondary per-caption caches some families keep alongside ``text_cache``
    # (e.g. a split-out CLIP-pooled cache) — {attr_name: seeder_fn}.
    encode_extra: dict[str, Callable[[list[str]], dict[str, Any]]] = field(
        default_factory=dict
    )


FAMILIES: list[FamilySpec] = [
    FamilySpec(
        "ernie_image",
        "app.engine.models.families.ernie_image.trainer:ErnieImageTrainer",
        "app.engine.models.families.ernie_image.driver:ErnieImageDriver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "flux2",
        "app.engine.models.families.flux2.trainer:Flux2Trainer",
        "app.engine.models.families.flux2.driver:Flux2Driver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    FamilySpec(
        "flux3",
        "app.engine.models.families.flux3.trainer:Flux3Trainer",
        "app.engine.models.families.flux3.driver:Flux3Driver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    FamilySpec(
        # The cache holds one [S_i, D] row per caption (variable length); encode_text pads the
        # batch to a TextEncoderOutput(embeddings [B,S,D], mask [B,S]), no pooled.
        "moss_image",
        "app.engine.models.families.moss_image.trainer:MossImageTrainer",
        "app.engine.models.families.moss_image.driver:MossImageDriver",
        "transformer", "transformer",
        encode_kind="teo_emb_mask", encode_seed=_seed_variable_tensor, encode_check=_check_teo_emb_mask,
    ),
    FamilySpec(
        # The cache holds one (query, direct) pair per caption; encode_text returns them per
        # sample as a MingConditioning (both streams variable-length lists).
        "ming_image",
        "app.engine.models.families.ming_image.trainer:MingImageTrainer",
        "app.engine.models.families.ming_image.driver:MingImageDriver",
        "model", "model",
        encode_kind="ming", encode_seed=_seed_ming_streams, encode_check=_check_ming_conditioning,
    ),
    FamilySpec(
        "ideogram4",
        "app.engine.models.families.ideogram4.trainer:IdeogramV4Trainer",
        "app.engine.models.families.ideogram4.driver:IdeogramV4Driver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "ltx2",
        "app.engine.models.families.ltx2.trainer:Ltx2Trainer",
        "app.engine.models.families.ltx2.driver:Ltx2Driver",
        "transformer", "transformer",
        encode_kind="teo", encode_seed=_seed_teo_triple, encode_check=_check_teo,
    ),
    FamilySpec(
        "minimax_h3",
        "app.engine.models.families.minimax_h3.trainer:MiniMaxH3Trainer",
        "app.engine.models.families.minimax_h3.driver:MiniMaxH3Driver",
        "transformer", "transformer",
        encode_kind="teo_emb_mask", encode_seed=_seed_tuple_emb_mask, encode_check=_check_teo_emb_mask,
    ),
    FamilySpec(
        # The image sibling: per-caption [L, D] rows padded to a TextEncoderOutput, no pooled.
        "minimax_h3_image",
        "app.engine.models.families.minimax_h3_image.trainer:MiniMaxH3ImageTrainer",
        "app.engine.models.families.minimax_h3_image.driver:MiniMaxH3ImageDriver",
        "transformer", "transformer",
        encode_kind="teo_emb_mask", encode_seed=_seed_variable_tensor, encode_check=_check_teo_emb_mask,
    ),
    FamilySpec(
        "microsoft_lens",
        "app.engine.models.families.microsoft_lens.trainer:MicrosoftLensTrainer",
        "app.engine.models.families.microsoft_lens.driver:MicrosoftLensDriver",
        "transformer", "transformer",
        encode_kind="tuple2_layered", encode_seed=_seed_tuple_layered, encode_check=_check_tuple2_4d,
    ),
    FamilySpec(
        "hidream_o1",
        "app.engine.models.families.hidream_o1.trainer:HiDreamO1Trainer",
        "app.engine.models.families.hidream_o1.driver:HiDreamO1Driver",
        "model", "model",
        # No encode_text override — uses the base encode path (nothing to pin here).
        encode_kind=None,
    ),
    FamilySpec(
        "hunyuan_video15",
        "app.engine.models.families.hunyuan_video15.trainer:Hv15Trainer",
        "app.engine.models.families.hunyuan_video15.driver:Hv15Driver",
        "transformer", "transformer",
        encode_kind="tuple4", encode_seed=_seed_tuple4, encode_check=_check_tuple4,
    ),
    FamilySpec(
        "wan21",
        "app.engine.models.families.wan21.trainer:Wan21Trainer",
        "app.engine.models.families.wan21.driver:Wan21Driver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    FamilySpec(
        "wan22",
        "app.engine.models.families.wan22.trainer:Wan22Trainer",
        "app.engine.models.families.wan22.driver:Wan22Driver",
        "transformer", "transformer", expert_slots=True,
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    FamilySpec(
        "wan22_ti2v_5b",
        "app.engine.models.families.wan22_ti2v_5b.trainer:Wan22Ti2v5bTrainer",
        "app.engine.models.families.wan22_ti2v_5b.driver:Wan22Ti2v5bDriver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    # ── bernini_r: Wan-lineage trainer (WanTextCacheMixin → raw-tensor UMT5
    # encode, driver stores its model on ``.transformer``); overrides
    # _update_primary_model to sync the driver like wan21/wan22.
    FamilySpec(
        "bernini_r",
        "app.engine.models.families.bernini_r.trainer:BerniniRTrainer",
        "app.engine.models.families.bernini_r.driver:BerniniRDriver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
    ),
    # ── P2a-delegated families (each overrides _update_primary_model itself
    # instead of inheriting the base no-op driver-sync — the exact bug class
    # this contract exists to pin) ─────────────────────────────────────────
    FamilySpec(
        "flux1",
        "app.engine.models.families.flux1.trainer:Flux1Trainer",
        "app.engine.models.families.flux1.driver:Flux1Driver",
        "transformer", "transformer",
        encode_kind="tensor", encode_seed=_seed_tensor, encode_check=_check_tensor_3d,
        encode_extra={"_clip_pooled_cache": _seed_pooled_1d_batch},
    ),
    # ── chroma: flux1-lineage attrs (driver stores its model on
    # ``.transformer``, not ``.model`` like ovis_image), but ovis-style
    # tuple2 encode_text (Chroma's transformer DOES consume an attention
    # mask, unlike flux1) — a genuine hybrid of the two existing patterns.
    FamilySpec(
        "chroma",
        "app.engine.models.families.chroma.trainer:ChromaTrainer",
        "app.engine.models.families.chroma.driver:ChromaDriver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    # ── lumina2: flux1/chroma-lineage attrs (driver stores its model on
    # ``.transformer``, not ``.model`` like ovis_image), ovis/chroma-style
    # tuple2 encode_text (the transformer DOES consume an
    # ``encoder_attention_mask``).
    FamilySpec(
        "lumina2",
        "app.engine.models.families.lumina2.trainer:Lumina2Trainer",
        "app.engine.models.families.lumina2.driver:Lumina2Driver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    # ── omnigen2: lumina2/chroma-lineage attrs (driver stores its model on
    # ``.transformer``), ovis/boogu-style ragged tuple2 encode_text
    # (padding="longest" -> trimmed cache entries, padded reassembly).
    FamilySpec(
        "omnigen2",
        "app.engine.models.families.omnigen2.trainer:OmniGen2Trainer",
        "app.engine.models.families.omnigen2.driver:OmniGen2Driver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    # ── nucleus_image: lumina2/chroma-lineage attrs (driver stores its model
    # on ``.transformer``, not ``.model`` like ovis_image), ovis/omnigen2-
    # style ragged tuple2 encode_text (Qwen3-VL processor's padding="longest"
    # -> trimmed cache entries, padded reassembly — see driver.py/trainer.py
    # module docstrings).
    FamilySpec(
        "nucleus_image",
        "app.engine.models.families.nucleus_image.trainer:NucleusImageTrainer",
        "app.engine.models.families.nucleus_image.driver:NucleusImageDriver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "qwen_image",
        "app.engine.models.families.qwen_image.trainer:QwenImageTrainer",
        "app.engine.models.families.qwen_image.driver:QwenImageDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "qwen_image2",
        "app.engine.models.families.qwen_image2.trainer:QwenImage2Trainer",
        "app.engine.models.families.qwen_image2.driver:QwenImage2Driver",
        "transformer", "transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "ovis_image",
        "app.engine.models.families.ovis_image.trainer:OvisImageTrainer",
        "app.engine.models.families.ovis_image.driver:OvisImageDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "sdxl",
        "app.engine.models.families.sdxl.trainer:SDXLTrainer",
        "app.engine.models.families.sdxl.driver:SDXLDriver",
        "unet", "unet",
        encode_kind="tensor", encode_seed=_seed_tensor_no_batch, encode_check=_check_tensor_3d,
        encode_extra={"_pooled_cache": _seed_pooled_no_batch},
    ),
    FamilySpec(
        "zimage",
        "app.engine.models.families.zimage.trainer:ZImageTrainer",
        "app.engine.models.families.zimage.driver:ZImageDriver",
        "model", "model",
        encode_kind="list", encode_seed=_seed_variable_tensor, encode_check=_check_list_tensor,
    ),
    # ── krea2: the ORIGINAL bug class this whole contract exists to pin (see
    # module docstring + ``test_krea2_family.py``'s C3/C4). Its encode_text
    # return-contract is already pinned in that dedicated test file, so only
    # the _update_primary_model / alias / property-alias aspects run here.
    FamilySpec(
        "krea2",
        "app.engine.models.families.krea2.trainer:Krea2Trainer",
        "app.engine.models.families.krea2.driver:Krea2Driver",
        "model", "model", property_alias="transformer",
        encode_kind=None,
    ),
    # ── dreamlite: encode_kind=None like krea2 — its encode_text transforms
    # cache keys (the pipeline's "[Generate]: " positive-prompt prefix), so
    # the generic raw-caption cache seeding here would only miss; the
    # (emb, mask) tuple contract + prefix semantics are pinned in
    # ``test_dreamlite_family.py``. The _update_primary_model / alias /
    # property-alias aspects run here.
    FamilySpec(
        "dreamlite",
        "app.engine.models.families.dreamlite.trainer:DreamLiteTrainer",
        "app.engine.models.families.dreamlite.driver:DreamLiteDriver",
        "model", "model", property_alias="transformer",
        encode_kind=None,
    ),
    # ── kandinsky5: dual-TE (Qwen2.5-VL + CLIP pooled) with cu_seqlens in the
    # attention_mask slot; cache entries are (emb, pooled, cu) triples ────────
    # ── ace_step15: composite (caption, lyrics) cache key; encode_text
    # returns a plain (encoder_hidden_states[B,L,D], encoder_attention_mask
    # [B,L]) tuple, batch-reassembled from per-item batch-1 cache entries ──
    FamilySpec(
        "ace_step15",
        "app.engine.models.families.ace_step15.trainer:AceStep15Trainer",
        "app.engine.models.families.ace_step15.driver:AceStep15Driver",
        "transformer", "transformer",
        encode_kind="tuple2_batched",
        encode_seed=_seed_tuple2_batched,
        encode_check=_check_tuple2_3d,
        cache_key_fn=lambda cap: f"{cap}␞",  # AceStep15Trainer._compose_key(cap, "")
    ),
    FamilySpec(
        "kandinsky5",
        "app.engine.models.families.kandinsky5.trainer:Kandinsky5Trainer",
        "app.engine.models.families.kandinsky5.driver:Kandinsky5Driver",
        "transformer", "transformer",
        encode_kind="teo_k5", encode_seed=_seed_teo_k5_triple, encode_check=_check_teo_k5,
    ),
    FamilySpec(
        "prx",
        "app.engine.models.families.prx.trainer:PRXTrainer",
        "app.engine.models.families.prx.driver:PRXDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "prx_pixel",
        "app.engine.models.families.prx_pixel.trainer:PRXPixelTrainer",
        "app.engine.models.families.prx_pixel.driver:PRXPixelDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    FamilySpec(
        "longcat_image",
        "app.engine.models.families.longcat_image.trainer:LongCatImageTrainer",
        "app.engine.models.families.longcat_image.driver:LongCatImageDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
    # ── boogu_image: INVERTED flow-match convention (x0-noise target, raw
    # [0,1) t) delegated at the trainer level; Qwen3-VL full-VLM encode_text
    # returns the (embeddings, mask) tuple contract like krea2/ernie/
    # ideogram4/longcat_image. Convention-delegation load-bearing test lives
    # in test_boogu_image_trainer.py; only the _update_primary_model /
    # alias / property-alias + encode_text shape aspects run here.
    FamilySpec(
        "boogu_image",
        "app.engine.models.families.boogu_image.trainer:BooguImageTrainer",
        "app.engine.models.families.boogu_image.driver:BooguImageDriver",
        "model", "model", property_alias="transformer",
        encode_kind="tuple2", encode_seed=_seed_tuple_emb_mask, encode_check=_check_tuple2_3d,
    ),
]

_IDS = [f.id for f in FAMILIES]


def _load(path: str) -> type:
    mod_name, cls_name = path.split(":")
    import importlib
    return getattr(importlib.import_module(mod_name), cls_name)


def _make_driver(spec: FamilySpec, primary: nn.Module):
    """Real driver instance (methods are real) pre-loaded with ``primary`` in
    its primary-model slot — the state after ``assign_components``."""
    DriverCls = _load(spec.driver_path)
    drv = object.__new__(DriverCls)  # real class, skip heavy __init__
    setattr(drv, spec.driver_primary_attr, primary)
    if spec.expert_slots:  # wan22 active-expert bookkeeping
        drv.transformer_high = primary
        drv.transformer_low = None
        drv._active_expert = "high"
    return drv


def _make_trainer(spec: FamilySpec, driver, primary: nn.Module):
    TrainerCls = _load(spec.trainer_path)
    t = object.__new__(TrainerCls)
    t.device = torch.device("cpu")
    t.driver = driver
    t.components = {"unet": primary}
    setattr(t, spec.trainer_alias, primary)  # alias set live by _assign_components
    return t


# ── Aspect 1 + 3: _update_primary_model syncs the driver + the alias ──────
@pytest.mark.parametrize("spec", FAMILIES, ids=_IDS)
def test_update_primary_model_syncs_driver_and_alias(spec: FamilySpec):
    TrainerCls = _load(spec.trainer_path)
    loaded, wrapped = _Stub(), _Stub()
    drv = _make_driver(spec, loaded)
    t = _make_trainer(spec, drv, loaded)

    # Pre-state: the alias the pipeline assigned resolves to the loaded model.
    assert drv.get_primary_model() is loaded

    # Run the REAL override (PEFT/quant wrapping hands over a new module).
    TrainerCls._update_primary_model(t, wrapped)

    # Driver's primary reference must follow — the base method does NOT do this,
    # so a family that forgets to override strands the driver on the old graph.
    assert drv.get_primary_model() is wrapped, (
        f"{spec.id}: driver primary not synced after _update_primary_model"
    )
    # Alias + components dict resolve to the SAME wrapped object.
    assert getattr(t, spec.trainer_alias) is wrapped
    assert t.components["unet"] is wrapped
    if spec.expert_slots:  # wan22: active-expert slot must also flip
        assert drv.transformer_high is wrapped
    if spec.property_alias:  # e.g. qwen_image's read-only `transformer` property
        assert getattr(t, spec.property_alias) is wrapped, (
            f"{spec.id}: {spec.property_alias} property stale after "
            "_update_primary_model"
        )


# ── Aspect 2: encode_text returns the family's documented contract shape ───
@pytest.mark.parametrize(
    "spec", [f for f in FAMILIES if f.encode_kind], ids=[f.id for f in FAMILIES if f.encode_kind]
)
def test_encode_returns_documented_contract(spec: FamilySpec):
    TrainerCls = _load(spec.trainer_path)
    t = object.__new__(TrainerCls)
    t.device = torch.device("cpu")
    t.config = {"cache_text_embeddings": True}
    seeded = spec.encode_seed(_CAPS)
    if spec.cache_key_fn:
        seeded = {spec.cache_key_fn(c): v for c, v in seeded.items()}
    t.text_cache = seeded
    t.text_encoder = None                       # untouched: every caption pre-cached
    t.driver = SimpleNamespace(text_encoder=None)
    for attr, seeder in spec.encode_extra.items():
        setattr(t, attr, seeder(_CAPS))          # secondary per-caption caches

    out = TrainerCls.encode_text(t, list(_CAPS), _DT)
    spec.encode_check(out)


def _discover_override_families() -> set[str]:
    """Walk every ``app.engine.models.families.<family>.trainer*`` module and
    collect the family ids of trainer classes that override
    ``_update_primary_model`` (i.e. define it in their own ``__dict__``,
    not merely inherit ``PipelineBaseMixin``'s no-op-on-the-driver base).

    This is the DYNAMIC replacement for a hardcoded required-set: it fails
    the moment a new family adds an override without a matching
    :class:`FamilySpec`, instead of relying on someone remembering to update
    a literal set by hand (the exact miss that let flux1/qwen_image/sdxl/
    zimage go uncovered after P2a).
    """
    import glob
    import importlib
    import inspect
    import os

    from app.engine.core.pipeline import GenericTrainingPipeline
    from app.engine.core.pipeline.pipeline_base import PipelineBaseMixin

    base_method = PipelineBaseMixin._update_primary_model

    families_dir = os.path.dirname(
        importlib.import_module("app.engine.models.families").__file__
    )
    found: set[str] = set()
    for family_name in sorted(os.listdir(families_dir)):
        family_path = os.path.join(families_dir, family_name)
        if not os.path.isdir(family_path) or family_name == "__pycache__":
            continue
        for trainer_file in glob.glob(os.path.join(family_path, "trainer*.py")):
            mod_name = (
                f"app.engine.models.families.{family_name}."
                f"{os.path.splitext(os.path.basename(trainer_file))[0]}"
            )
            module = importlib.import_module(mod_name)
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if cls.__module__ != mod_name:
                    continue  # only classes DEFINED in this module, not re-exports
                if not issubclass(cls, GenericTrainingPipeline):
                    continue
                override = cls.__dict__.get("_update_primary_model")
                if override is not None and override is not base_method:
                    found.add(family_name)
    return found


def test_all_override_families_covered():
    """Guard: every family whose trainer overrides ``_update_primary_model``
    (the historical krea2 bug class — see module docstring) must have a
    :class:`FamilySpec` exercising the real seam, discovered by introspection
    rather than a hand-maintained literal set."""
    discovered = _discover_override_families()
    assert discovered, "introspection found zero override families — probably broken"
    missing = discovered - set(_IDS)
    assert not missing, (
        f"family/families {missing} override _update_primary_model but have "
        "no FamilySpec in FAMILIES above — add one"
    )
