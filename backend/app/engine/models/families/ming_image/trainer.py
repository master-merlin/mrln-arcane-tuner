"""Ming-Image Trainer -- family-specific hooks for the generic training pipeline.

All shared logic (optimizer, EMA, timestep sampling, latents, checkpointing, logging) lives in
:class:`GenericTrainingPipeline`. This module implements only the Ming-Image surface:

* The caption encoder is three parts (the BailingMoeV2 LLM, the Qwen2 connector and the caption
  projector, about 33 GB in bf16). Before the TE phase moves them, the trainer decides once
  whether they fit on the training device (free VRAM at least 1.1x their weight); if not they
  stay on the CPU and encode there, with a WARNING naming both numbers.
* Each caption caches two streams: the 256-token query stream (``te1/<tag>``) and the per-token
  direct stream (``te2/<tag>``) of every dataset that uses it, keyed by the caption alone;
  ``text_cache`` holds ``(query, direct)`` tuples on the CPU. The tag names the encoder weights'
  identity and the directory the quantization actually used. When every caption is already
  cached, or the encoder falls back to the CPU, no pre-cache step (quantization included) puts
  the encoder parts on the training device.
* Text-embedding caching is required and the encoder is always unloaded after the precache:
  a caption missing from the cache afterwards is an error naming it.
"""

from __future__ import annotations

import os
from pathlib import Path

import structlog
import torch

from app.engine.core.pipeline import GenericTrainingPipeline
from app.engine.core.pipeline.pipeline_loading import _module_bytes

from .driver import MingConditioning, MingImageDriver
from .loader import ENCODER_KEYS, MingImageLoader
from .saver import MingImageSaver
from .source_identity import encoder_source_id

logger = structlog.get_logger(__name__)

_CPU = torch.device("cpu")
# The disk filename's fixed source part: an entry's identity is the caption (hashed in the
# filename) and the layer set (the directory's tag), never the image that first carried it.
_TE_CACHE_HINT = "ming"
# The checkpoint folders the encoder parts and the tokenizer load (the cache tag hashes all of
# them), and the memo that keeps each file's hash per (path, size, mtime) across runs.
_ENCODER_SOURCE_FOLDERS = ("mllm", "connector", "mlp")
_SOURCE_HASH_MEMO = Path(__file__).resolve().parents[5] / "models" / ".source_hashes" / "ming_image.json"


def _free_vram_mb(device: torch.device) -> float:
    """Free memory on ``device`` in MiB (the CUDA driver's own figure)."""
    free_bytes, _total = torch.cuda.mem_get_info(device)
    return free_bytes / 2**20


def encoder_device(free_mb: float, need_mb: float, device: torch.device) -> torch.device:
    """``device`` when ``free_mb >= 1.1 * need_mb``, else the CPU (with a WARNING naming both)."""
    if free_mb * 10 >= need_mb * 11:
        return device
    logger.warning(
        "encoder_kept_on_cpu",
        free_mb=free_mb,
        need_mb=need_mb,
        device=str(device),
        hint="the caption encoder does not fit beside the headroom; captions encode on the CPU",
    )
    return _CPU


def _module_mb(module: torch.nn.Module) -> float:
    return _module_bytes(module) / 2**20


def _save_streams(
    caption: str, entry: tuple[torch.Tensor, torch.Tensor], dirs: tuple[str, str],
) -> None:
    from app.engine.components.text_embeddings import TextEmbeddingCache

    for tensor, cache_dir in zip(entry, dirs):
        TextEmbeddingCache.save(caption, tensor, cache_dir, _TE_CACHE_HINT)


class MingImageTrainer(GenericTrainingPipeline):
    """inclusionAI Ming-Image 0.2 Design LoRA trainer."""

    # Every caption is cached before training: the encoder parts are never needed again.
    always_unload_text_encoder = True

    # -- Setup --

    def _setup_family(self) -> None:
        if not self.config.get("cache_text_embeddings", True):
            raise ValueError(
                "Ming-Image needs cache_text_embeddings: true -- its caption encoder is unloaded "
                "after the precache, so captions cannot be encoded during training",
            )
        self.driver = MingImageDriver(self.definition, self.device)
        self.loader = MingImageLoader(self.device)
        self.saver = MingImageSaver()
        self._encoder_target: torch.device | None = None
        # Whether any caption needs the encoder, decided once before the parts would move.
        self._encode_needed: bool | None = None
        self._source_id: str | None = None

    def _create_sampler(self):
        if int(self.config.get("sample_every_n_steps", 0)) > 0:
            from .sampler import MingImageSampler

            return MingImageSampler(self)
        return None

    def _assign_components(self) -> None:
        super()._assign_components()
        self.model = self.components.get("unet")

    def compute_target(
        self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """The driver's ``latents - noise`` (inverted time), wired here: the base default is the
        opposite sign, ``noise - latents``."""
        return self.driver.compute_target(latents, noise, timesteps)

    def _update_primary_model(self, new_model: torch.nn.Module) -> None:
        self.model = new_model
        self.components["unet"] = new_model
        self.driver.model = new_model

    # -- Encoder placement --

    def _encoder_device(self) -> torch.device:
        """Where the three encoder parts go for the precache, decided once per run."""
        if self._encoder_target is None:
            device = torch.device(self.device)
            if device.type != "cuda":
                self._encoder_target = device
            else:
                need_mb = sum(_module_mb(m) for m in self.driver.get_text_encoders().values())
                self._encoder_target = encoder_device(_free_vram_mb(device), need_mb, device)
        return self._encoder_target

    def _encoder_falls_back(self) -> bool:
        """True when training runs on CUDA but the placement rule keeps the encoder on the CPU."""
        return torch.device(self.device).type == "cuda" and self._encoder_device() == _CPU

    def _encoder_stays_put(self) -> str | None:
        """Why the encoder parts must not reach the training device, or None when they may.

        The one gate for every pre-cache step that would put them there (quantization moves the
        whole unquantized module first; the TE move itself): the placement rule chose the CPU, or
        nothing needs encoding.
        """
        if self._encoder_falls_back():
            return "the encoder does not fit on the training device"
        if self._encode_needed is None:
            self._encode_needed = bool(self._captions_to_encode())
        if not self._encode_needed:
            return "every caption is cached"
        return None

    def _quantize_text_encoders(self) -> None:
        reason = self._encoder_stays_put()
        if reason is not None:
            logger.info("encoder_quantization_skipped", reason=reason)
            self._te_quantization_applied = True
            return
        super()._quantize_text_encoders()

    def _move_component_to_gpu(self, *names: str) -> None:
        for name in names:
            if name in ENCODER_KEYS:
                reason = self._encoder_stays_put()
                if reason is not None:
                    logger.info("encoder_part_not_moved", name=name, reason=reason)
                    continue
            super()._move_component_to_gpu(name)

    # -- Caption cache --

    def _te_quant(self) -> str:
        """The encoder quantization the streams are made with: ``none`` when nothing is configured
        or the encoder falls back to the CPU (quantization is skipped there), else the scheme the
        shared quantization resolves to on this host (``_resolve_te_quantization``), the same one
        it then quantizes with."""
        if self.config.get("te_quantization", "none") == "none" or self._encoder_falls_back():
            return "none"
        return self._resolve_te_quantization()[1]

    def _encoder_source_id(self) -> str:
        """The full content identity of the encoder's source files, computed once per run."""
        if self._source_id is None:
            root = getattr(self.loader, "_root_path", None)
            if not root:
                raise RuntimeError("Ming-Image caption cache needs the resolved checkpoint folder")
            self._source_id = encoder_source_id(root, _ENCODER_SOURCE_FOLDERS, _SOURCE_HASH_MEMO)
        return self._source_id

    def _te_source_identity(self, name: str) -> str:
        """Every stored quantized encoder part is bound to the full source identity of the three
        encoder folders (the shared store's fingerprint looks for weights in a folder named after
        the component, which this checkpoint does not have)."""
        return self._encoder_source_id()

    def _te_dirs(self, base_dir: str) -> tuple[str, str]:
        """The two stream dirs under one dataset's cache base: ``embeddings/<quant>/te{1,2}/<tag>``."""
        root = os.path.join(base_dir, "embeddings", self._te_quant())
        tag = self.driver.te_cache_tag(self._encoder_source_id())
        return os.path.join(root, "te1", tag), os.path.join(root, "te2", tag)

    def _with_inventory(self, items: list[dict], fn):
        """Run ``fn()`` with ``self.inventory`` narrowed to ``items`` (restored in ``finally``)."""
        full = self.inventory
        self.inventory = items
        try:
            return fn()
        finally:
            self.inventory = full

    def _te_cache_owners(self) -> dict[str, list[tuple[str, str]]]:
        """Each pre-cache caption -> the stream dirs of every dataset that needs it.

        The inventory is grouped by its owning dataset (the shared ``_resolve_te_cache_dirs`` on a
        one-item inventory); each group's captions are what that dataset trained alone needs (its
        captions, the empty string, the sample prompts). Without an inventory: memory only.
        """
        groups: dict[str, list[dict]] = {}
        for item in self.inventory:
            bases = self._with_inventory([item], self._resolve_te_cache_dirs)
            groups.setdefault(bases[0] if bases else "", []).append(item)
        if not groups:
            return {caption: [] for caption in self._build_caption_hints()}
        owners: dict[str, list[tuple[str, str]]] = {}
        for base_dir, items in groups.items():
            pair = self._te_dirs(base_dir) if base_dir else None
            for caption in self._with_inventory(items, self._build_caption_hints):
                pairs = owners.setdefault(caption, [])
                if pair and pair not in pairs:
                    pairs.append(pair)
        return owners

    def _load_cached_streams(self, owners: dict[str, list[tuple[str, str]]]) -> int:
        """Load each caption not in memory from any owner's disk (copying it to the owners that
        lack it); returns how many came from disk."""
        from app.engine.components.text_embeddings import TextEmbeddingCache

        from_disk = 0
        for caption, pairs in owners.items():
            if caption in self.text_cache:
                continue
            entry = None
            missing: list[tuple[str, str]] = []
            for te1_dir, te2_dir in pairs:
                query = TextEmbeddingCache.load(caption, te1_dir, _TE_CACHE_HINT)
                direct = TextEmbeddingCache.load(caption, te2_dir, _TE_CACHE_HINT)
                if query is None or direct is None:
                    missing.append((te1_dir, te2_dir))
                elif entry is None:
                    entry = (query, direct)
            if entry is None:
                continue
            self.text_cache[caption] = entry
            from_disk += 1
            for pair in missing:
                _save_streams(caption, entry, pair)
        return from_disk

    def _captions_to_encode(self) -> list[str]:
        """The captions neither in memory nor on any owner's disk (loading the cached ones)."""
        owners = self._te_cache_owners()
        self._load_cached_streams(owners)
        return [c for c in owners if c not in self.text_cache]

    def _pre_cache_text_embeddings(self) -> None:
        """Load both streams of every caption from disk; encode the rest and save them to every
        owning dataset's dirs."""
        owners = self._te_cache_owners()
        from_disk = self._load_cached_streams(owners)
        need = [c for c in owners if c not in self.text_cache]
        self.logger.info(
            "te_disk_cache_status", total=len(owners), from_disk=from_disk, need_encode=len(need),
        )
        log_writer = getattr(self, "_log_writer", None)
        for i, caption in enumerate(need):
            entry = self._encode_one(caption)
            for pair in owners[caption]:
                _save_streams(caption, entry, pair)
            if log_writer:
                log_writer.status(f"Caching Text Embeddings ({int((i + 1) / len(need) * 100)}%)")
        self.logger.info("text_embedding_cache_complete", cached=len(self.text_cache))

    def _encode_one(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        query, direct = self.driver.encode_caption(caption)
        entry = (query.cpu(), direct.cpu())
        self.text_cache[caption] = entry
        return entry

    def _offload_text_encoders(self) -> None:
        """The shared unload (``always_unload_text_encoder``), and the tokenizer with it."""
        super()._offload_text_encoders()
        self.components.pop("tokenizer", None)
        self.tokenizer = None

    def encode_text(
        self, captions: list[str], dtype: torch.dtype, batch: dict | None = None,
    ) -> MingConditioning:
        missing = [c for c in captions if c not in self.text_cache]
        if missing:
            if self._te_unloaded or not self.driver.get_text_encoders():
                raise RuntimeError(
                    "Ming-Image captions missing from the text cache after the encoder was "
                    f"unloaded: {missing!r}",
                )
            for caption in dict.fromkeys(missing):
                self._encode_one(caption)
        entries = [self.text_cache[c] for c in captions]
        cond = MingConditioning(query=[q for q, _ in entries], direct=[d for _, d in entries])
        return cond.to(self.device, dtype)
