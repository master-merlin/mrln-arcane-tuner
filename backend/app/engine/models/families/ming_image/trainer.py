"""Ming-Image Trainer -- family-specific hooks for the generic training pipeline.

All shared logic (optimizer, EMA, timestep sampling, latents, checkpointing, logging) lives in
:class:`GenericTrainingPipeline`. This module implements only the Ming-Image surface:

* The caption encoder is three parts (the BailingMoeV2 LLM, the Qwen2 connector and the caption
  projector, about 33 GB in bf16). Before the TE phase moves them, the trainer decides once
  whether they fit on the training device (free VRAM at least 1.1x their weight); if not they
  stay on the CPU and encode there, with a WARNING naming both numbers.
* Each caption caches two streams: the 256-token query stream (``te1/<tag>``) and the per-token
  direct stream (``te2/<tag>``); ``text_cache`` holds ``(query, direct)`` tuples on the CPU.
* Text-embedding caching is required and the encoder is always unloaded after the precache:
  a caption missing from the cache afterwards is an error naming it.
"""

from __future__ import annotations

import os

import structlog
import torch

from app.engine.core.pipeline import GenericTrainingPipeline

from .driver import MingConditioning, MingImageDriver
from .loader import ENCODER_KEYS, MingImageLoader
from .saver import MingImageSaver

logger = structlog.get_logger(__name__)

_CPU = torch.device("cpu")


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
    return sum(p.numel() * p.element_size() for p in module.parameters()) / 2**20


class MingImageTrainer(GenericTrainingPipeline):
    """inclusionAI Ming-Image 0.2 Design LoRA trainer."""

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

    def _create_sampler(self):
        if int(self.config.get("sample_every_n_steps", 0)) > 0:
            from .sampler import MingImageSampler

            return MingImageSampler(self)
        return None

    def _assign_components(self) -> None:
        super()._assign_components()
        self.model = self.components.get("unet")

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

    def _move_component_to_gpu(self, *names: str) -> None:
        for name in names:
            if name in ENCODER_KEYS and self._encoder_device() == _CPU:
                logger.info("encoder_part_stays_on_cpu", name=name)
                continue
            super()._move_component_to_gpu(name)

    # -- Caption cache --

    def _te_dirs(self) -> tuple[str, str]:
        bases = self._resolve_te_cache_dirs()
        if not bases:
            return "", ""
        te_quant = self.config.get("te_quantization", "none")
        root = os.path.join(bases[0], "embeddings", te_quant)
        tag = self.driver.te_cache_tag()
        return os.path.join(root, "te1", tag), os.path.join(root, "te2", tag)

    def _pre_cache_text_embeddings(self) -> None:
        """Load both streams of every caption from disk; encode and save the rest."""
        from app.engine.components.text_embeddings import TextEmbeddingCache

        te1_dir, te2_dir = self._te_dirs()
        hints = self._build_caption_hints()
        need: list[tuple[str, str]] = []
        from_disk = 0
        for caption, hint in hints.items():
            if caption in self.text_cache:
                continue
            if te1_dir:
                query = TextEmbeddingCache.load(caption, te1_dir, hint)
                direct = TextEmbeddingCache.load(caption, te2_dir, hint)
                if query is not None and direct is not None:
                    self.text_cache[caption] = (query, direct)
                    from_disk += 1
                    continue
            need.append((caption, hint))
        self.logger.info(
            "te_disk_cache_status", total=len(hints), from_disk=from_disk, need_encode=len(need),
        )
        log_writer = getattr(self, "_log_writer", None)
        for i, (caption, hint) in enumerate(need):
            query, direct = self._encode_one(caption)
            if te1_dir:
                TextEmbeddingCache.save(caption, query, te1_dir, hint)
                TextEmbeddingCache.save(caption, direct, te2_dir, hint)
            if log_writer:
                log_writer.status(f"Caching Text Embeddings ({int((i + 1) / len(need) * 100)}%)")
        self.logger.info("text_embedding_cache_complete", cached=len(self.text_cache))

    def _encode_one(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        query, direct = self.driver.encode_caption(caption)
        entry = (query.cpu(), direct.cpu())
        self.text_cache[caption] = entry
        return entry

    def _offload_text_encoders(self) -> None:
        """Always unload the encoder parts (and the tokenizer): every caption is cached."""
        asked = self.config.get("unload_text_encoder", False)
        self.config["unload_text_encoder"] = True
        try:
            super()._offload_text_encoders()
        finally:
            self.config["unload_text_encoder"] = asked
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
        return MingConditioning(
            query=[q.to(self.device, dtype=dtype) for q, _ in entries],
            direct=[d.to(self.device, dtype=dtype) for _, d in entries],
        )
