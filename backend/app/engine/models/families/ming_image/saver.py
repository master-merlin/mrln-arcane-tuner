"""Ming-Image LoRA saver -- ``diffusion_model.{module}.lora_A/B.weight`` (ai-toolkit / ComfyUI
layout; the module names are the checkpoint's own ``DiffusionTransformer`` names)."""

from app.engine.core.pipeline.saver_base import GenericLoRASaver


class MingImageSaver(GenericLoRASaver):
    """Saves Ming-Image LoRA weights as safetensors."""

    architecture_name = "ming_image"
