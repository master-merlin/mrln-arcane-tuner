"""Ming-Image loader -- manifest-driven via GenericComponentLoader.

Components of ``inclusionAI/Ming-Image-0.2-Design`` (no ``model_index.json``; one folder each):
- ``tokenizer``: ``transformers.PreTrainedTokenizerFast`` from ``mllm/`` -- the concrete class,
  never an Auto mapping and never remote code.
- ``text_encoder``: the LLM of the MLLM, the family's prefill-only port
  (``vendor/bailing_moe_v2.py``), reading only ``model.model.*`` of ``mllm/``'s shards.
- ``connector``: ``transformers.Qwen2Model`` from ``connector/`` (saved as ``Qwen2ForCausalLM``; the
  base model's keys load, the tied ``lm_head`` is not used).
- ``caption_projector``: ``encoder.MingCaptionProjector`` from ``mlp/`` (query tokens, ``proj_in``,
  ``proj_out``, ``proj_directvlm``).
- ``vae``: ``diffusers.AutoencoderKLQwenImage`` from ``vae/`` (``input_channels 4``, RGBA).
- ``unet``: the VENDORED ``DiffusionTransformer`` from ``transformer/`` (``vendor/README.md``).

Where the three encoder parts sit during the caption pre-cache is decided by the trainer
(``MingImageTrainer._move_component_to_gpu``), not here.
"""

from __future__ import annotations

from app.engine.core.definitions import ModelDefinition
from app.engine.core.pipeline.loader_base import ComponentSpec, GenericComponentLoader

_FAMILY = "app.engine.models.families.ming_image"
VENDORED_TRANSFORMER = f"{_FAMILY}.vendor.transformer_ming_image.DiffusionTransformer"
VENDORED_LLM = f"{_FAMILY}.vendor.bailing_moe_v2.BailingMoeV2Encoder"
CAPTION_PROJECTOR = f"{_FAMILY}.encoder.MingCaptionProjector"

# The three components the caption pre-cache needs and the trainer unloads after it.
ENCODER_KEYS = ("text_encoder", "connector", "caption_projector")


class MingImageLoader(GenericComponentLoader):
    """Load Ming-Image 0.2 Design from its component-folder repository."""

    def get_component_manifest(
        self, definition: ModelDefinition,
    ) -> list[ComponentSpec]:
        return [
            ComponentSpec(
                key="tokenizer",
                hf_class="transformers.PreTrainedTokenizerFast",
                subfolder="mllm",
                is_torch_model=False,
            ),
            ComponentSpec(key="text_encoder", hf_class=VENDORED_LLM, subfolder="mllm"),
            ComponentSpec(key="connector", hf_class="transformers.Qwen2Model", subfolder="connector"),
            ComponentSpec(key="caption_projector", hf_class=CAPTION_PROJECTOR, subfolder="mlp"),
            ComponentSpec(key="vae", hf_class="diffusers.AutoencoderKLQwenImage", subfolder="vae"),
            ComponentSpec(key="unet", hf_class=VENDORED_TRANSFORMER, subfolder="transformer"),
        ]
