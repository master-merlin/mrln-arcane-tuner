"""Ming-Image model driver -- family-specific training behaviour.

The DiT (vendored ``DiffusionTransformer``) takes two caption streams: the 256-token query stream
through its ``cap_embedder`` (``cap_feats``, width ``cap_feat_dim``) and the per-token direct stream
appended raw (``cap_feats_2``, already width ``dim``). Its time input is the inverted flow time
``(1000 - t) / 1000`` (t = 1 clean, 0 noise), which it scales by ``t_scale`` itself; the target is
``latents - noise`` and only the sampler negates the output (the ``zimage`` family's convention,
the same loss as the reference's ``-out`` against ``noise - x0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from app.engine.core.definitions import ModelDefinition
from app.engine.core.interfaces import IModelDriver

from .encoder import NUM_QUERY_TOKENS
from .loader import ENCODER_KEYS

# One bf16 main DiT block, in MiB (the definition's block_topology declares the same value).
BLOCK_VRAM_MB = 340


@dataclass
class MingConditioning:
    """Per-sample caption streams: ``query[i]`` ``[256, cap_feat_dim]``, ``direct[i]`` ``[T_i, dim]``."""

    query: list[torch.Tensor]
    direct: list[torch.Tensor]

    def to(self, device: torch.device, dtype: torch.dtype) -> MingConditioning:
        return MingConditioning(
            query=[q.to(device=device, dtype=dtype) for q in self.query],
            direct=[d.to(device=device, dtype=dtype) for d in self.direct],
        )


class MingImageDriver(IModelDriver):
    """Ming-Image 0.2 Design driver (vendored DiT, three-part caption encoder)."""

    def __init__(self, definition: ModelDefinition, device: torch.device):
        self.definition = definition
        self.device = device
        self.model: nn.Module | None = None
        self.vae: nn.Module | None = None
        self.tokenizer: Any = None
        self.text_encoder: nn.Module | None = None
        self.connector: nn.Module | None = None
        self.caption_projector: nn.Module | None = None
        self._components: dict[str, Any] = {}
        self._weights_id: str | None = None

    # --- Loading & component access ---

    def assign_components(self, components: dict[str, Any]) -> None:
        self._components = components
        self.model = components.get("unet")
        self.vae = components.get("vae")
        self.tokenizer = components.get("tokenizer", self.tokenizer)
        for key in ENCODER_KEYS:
            setattr(self, key, components.get(key, getattr(self, key)))
        if self.caption_projector is not None:
            self._check_selected_layers(self.caption_projector.selected_layers)
        if self.vae is not None:
            self._check_vae_has_no_norm_stats(self.vae)

    def _check_vae_has_no_norm_stats(self, vae: Any) -> None:
        """The family scales latents by the scalar ``vae_scaling_factor`` both ways; a VAE with
        per-channel ``latents_mean``/``latents_std`` would switch the shared encode to per-channel
        normalisation while the preview decode stays scalar."""
        from app.engine.components.latents import LatentManager

        if LatentManager._resolve_norm_stats(vae) is not None:
            raise ValueError(
                f"{self.definition.id}: the loaded VAE carries latents_mean/latents_std; Ming-Image "
                "scales latents by the scalar vae_scaling_factor and expects neither (both null in "
                "vae/config.json)",
            )

    def _check_selected_layers(self, loaded: list[int]) -> None:
        """The cache tag names the definition's layer set: it must be the one the projector uses."""
        declared = self.selected_layers()
        if declared != list(loaded):
            raise ValueError(
                f"{self.definition.id}: te.selected_hidden_states_layers {declared} differs from "
                f"the caption projector's selected_hidden_states_layers {list(loaded)}",
            )

    def get_components(self) -> dict[str, Any]:
        return self._components

    def get_primary_model(self) -> nn.Module:
        return self.model

    def get_text_encoders(self) -> dict[str, nn.Module]:
        return {k: getattr(self, k) for k in ENCODER_KEYS if getattr(self, k) is not None}

    def release_text_encoders(self) -> None:
        """Null every attribute ``get_text_encoders`` reads, and the tokenizer with them."""
        for key in ENCODER_KEYS:
            setattr(self, key, None)
        self.tokenizer = None

    def get_lora_targets(self) -> list[str]:
        targets = list(getattr(self.definition, "lora_targetable_modules", None) or [])
        if not targets:
            raise ValueError(
                f"{self.definition.id}: the definition lists no lora_targetable_modules",
            )
        return targets

    def init_scheduler(self) -> Any:
        """Flow matching -- no external scheduler."""
        return None

    def resolve_loading_dtype(self) -> torch.dtype:
        return torch.bfloat16

    def get_te_lora_targets(self) -> list[str]:
        return []

    def get_layer_manifest(self) -> Any:
        from app.engine.core.layer_manifest import BlockInfo, ModelLayerManifest

        blocks: list[BlockInfo] = []
        layers = getattr(self.get_primary_model(), "layers", None)
        for i, block in enumerate(layers or []):
            blocks.append(BlockInfo(
                name=f"layers.{i}", block_type="joint",
                param_count=sum(p.numel() for p in block.parameters()), depth_index=i,
            ))
        return ModelLayerManifest(
            transformer_blocks=blocks,
            lora_targets=self.get_lora_targets(),
            te_lora_targets=self.get_te_lora_targets(),
        )

    # --- Text encoding ---

    def selected_layers(self) -> list[int]:
        arch = getattr(self.definition, "architecture_params", {}) or {}
        return [int(i) for i in arch["te.selected_hidden_states_layers"]]

    def te_cache_tag(self) -> str:
        """The disk-cache key of the two streams: the query count, the layer set and the encoder
        weights' identity (``encoder.weights_fingerprint``)."""
        layers = "-".join(str(i) for i in self.selected_layers())
        return f"ming-q{NUM_QUERY_TOKENS}-L{layers}-w{self.weights_id()}"

    def weights_id(self) -> str:
        """The encoder weights' fingerprint, read once from the parts as loaded (before any
        quantization or move) and kept for the run."""
        if self._weights_id is None:
            from .encoder import weights_fingerprint

            parts = {key: getattr(self, key) for key in ENCODER_KEYS}
            missing = [key for key, part in parts.items() if part is None]
            if missing:
                raise RuntimeError(
                    f"Ming-Image caption cache tag needs the loaded encoder parts; missing {missing}",
                )
            self._weights_id = weights_fingerprint(self.tokenizer, parts)
        return self._weights_id

    def encode_caption(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        """``(query, direct)`` for one caption through the loaded encoder parts."""
        from .encoder import encode_caption

        missing = [k for k in ("tokenizer", *ENCODER_KEYS) if getattr(self, k) is None]
        if missing:
            raise RuntimeError(f"Ming-Image caption encoder parts are not loaded: {missing}")
        with torch.no_grad():
            return encode_caption(
                caption, tokenizer=self.tokenizer, llm=self.text_encoder,
                connector=self.connector, projector=self.caption_projector,
            )

    def encode_text(self, captions: list[str], dtype: torch.dtype) -> MingConditioning:
        pairs = [self.encode_caption(c) for c in captions]
        return MingConditioning(
            query=[q.to(dtype) for q, _ in pairs], direct=[d.to(dtype) for _, d in pairs],
        )

    # --- Training loop hooks ---

    def forward_pass(
        self,
        noisy_input: torch.Tensor,
        timesteps: torch.Tensor,
        text_embeddings: MingConditioning,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        """``[B, C, H, W]`` prediction; ``timesteps`` on the pipeline's [0, 1000] scale."""
        model_timesteps = (1000.0 - timesteps) / 1000.0
        x_list = [noisy_input[i].unsqueeze(1) for i in range(noisy_input.shape[0])]
        output = self.get_primary_model()(
            x=x_list,
            t=model_timesteps,
            cap_feats=text_embeddings.query,
            cap_feats_2=text_embeddings.direct,
            return_dict=False,
        )
        sample_list = output[0] if isinstance(output, tuple) else output
        return torch.stack([s.squeeze(1) for s in sample_list], dim=0)

    def compute_target(
        self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Velocity toward the data (inverted time): ``latents - noise``."""
        return latents - noise

    # --- Save & memory ---

    def get_saver(self):
        from .saver import MingImageSaver

        return MingImageSaver()

    def get_block_topology(self) -> list[dict[str, Any]]:
        layers = getattr(self.get_primary_model(), "layers", None)
        if layers is None:
            return []
        return [{"name": "layers", "attr_path": "layers", "count": len(layers), "approx_vram_mb": BLOCK_VRAM_MB}]
