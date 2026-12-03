"""Ming-Image preview sampler -- the reference pipeline as it executes (diffusion/pipeline.py and
diffusion/generator.py at inclusionAI/Ming-Image 041945f5).

* Schedule: ``FlowMatchEulerDiscreteScheduler`` with the checkpoint's static shift 6.0 and
  ``sigma_min = 0``. The reference sets ``config["use_dynamic_shifting"] = True`` and passes a
  ``mu``, but that item never reaches ``config.use_dynamic_shifting`` (the attribute the scheduler
  reads), so its executed schedule ignores ``mu``; this sampler reproduces the executed one.
* The DiT takes the inverted time ``(1000 - t) / 1000`` (``MingImageDriver.forward_pass``); its
  output is negated once before the scheduler step.
* CFG (``guidance_scale > 1``): the unconditional inputs are zeros of both caption streams, in one
  batch after the conditional ones; ``pos + g * (pos - neg)``.
* Precision: the latent trajectory stays float32 and is cast to the DiT's own dtype per forward;
  no autocast anywhere (an autocast region collapses few-step flow sampling).
* Decode: ``z / scaling_factor + shift_factor`` through the 4-channel (RGBA) VAE; alpha dropped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from PIL import Image
from torch import Tensor

from app.engine.core.sampling import GenericSamplingPipeline

from .driver import MingConditioning

if TYPE_CHECKING:
    from .trainer import MingImageTrainer

_DEFAULT_RESOLUTION = 1024
_DEFAULT_STEPS = 12
_DEFAULT_GUIDANCE = 1.0


class MingImageSampler(GenericSamplingPipeline):
    """Euler flow sampler with the reference's schedule, time, negation and zero-stream CFG."""

    pipeline: MingImageTrainer

    def __init__(self, pipeline: MingImageTrainer) -> None:
        super().__init__(pipeline)
        self._scheduler = None

    def _arch(self) -> dict[str, Any]:
        return getattr(self.pipeline.definition, "architecture_params", {}) or {}

    def _sample_prompt_fallbacks(self) -> dict[str, Any]:
        """The definition's inference defaults (12 steps, CFG 1.0) for an unset field."""
        defaults = getattr(self.pipeline.definition, "defaults", {}) or {}
        resolution = int(defaults.get("resolution", _DEFAULT_RESOLUTION))
        return {
            "width": resolution,
            "height": resolution,
            "num_inference_steps": int(defaults.get("num_inference_steps", _DEFAULT_STEPS)),
            "guidance_scale": float(defaults.get("guidance_scale", _DEFAULT_GUIDANCE)),
        }

    # -- Schedule --

    def _get_scheduler(self):
        if self._scheduler is None:
            from diffusers import FlowMatchEulerDiscreteScheduler

            arch = self._arch()
            self._scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=int(arch.get("scheduler.num_train_timesteps", 1000)),
                shift=float(arch.get("scheduler.shift", 6.0)),
                use_dynamic_shifting=bool(arch.get("scheduler.use_dynamic_shifting", False)),
            )
            self._scheduler.sigma_min = 0.0
        return self._scheduler

    def timesteps(self, num_steps: int) -> Tensor:
        """Set the scheduler for ``num_steps`` and return its timesteps (first 1000, last sigma 0)."""
        scheduler = self._get_scheduler()
        scheduler.set_timesteps(num_steps, device=self.device)
        return scheduler.timesteps

    # -- Text --

    def encode_prompt(self, prompt: str) -> MingConditioning:
        dtype = next(self.pipeline.model.parameters()).dtype
        return self.pipeline.encode_text([prompt], dtype=dtype)

    # -- Latents --

    def _vae_scale_factor(self) -> int:
        temporal = getattr(self.pipeline.vae.config, "temperal_downsample", None)
        return 2 ** len(temporal) if temporal is not None else 8

    def _create_initial_noise(self, width: int, height: int, generator: torch.Generator) -> Tensor:
        """Float32 noise ``[1, C, H/8, W/8]`` drawn on the CPU from the seed, as the reference's
        ``randn_tensor`` draws it, then moved to the sampling device."""
        factor = self._vae_scale_factor() * 2
        shape = (1, int(self._arch().get("in_channels", 16)), 2 * (height // factor), 2 * (width // factor))
        cpu_generator = torch.Generator(device="cpu").manual_seed(generator.initial_seed())
        noise = torch.randn(shape, generator=cpu_generator, dtype=torch.float32)
        return noise.to(self.device)

    def denoise(
        self, noise: Tensor, prompt_embedding: Any, num_steps: int, guidance_scale: float, seed: int,
    ) -> Tensor:
        driver = self.pipeline.driver
        model = self.pipeline.model
        dtype = next(model.parameters()).dtype
        cond = prompt_embedding.to(self.device, dtype)
        do_cfg = guidance_scale > 1.0
        if do_cfg:
            cond = MingConditioning(
                query=cond.query + [torch.zeros_like(q) for q in cond.query],
                direct=cond.direct + [torch.zeros_like(d) for d in cond.direct],
            )
        scheduler = self._get_scheduler()
        timesteps = self.timesteps(num_steps)
        latents = noise.to(device=self.device, dtype=torch.float32)

        self._ensure_transformer_on_device(model)
        with torch.no_grad():
            for step_i, t in enumerate(timesteps, 1):
                if getattr(self, "_log_writer", None):
                    self._log_writer.status(f"Sampling {step_i}/{len(timesteps)}")
                x = latents.to(dtype)
                if do_cfg:
                    x = x.repeat(2, 1, 1, 1)
                out = driver.forward_pass(x, t.expand(x.shape[0]), cond, {}).float()
                if do_cfg:
                    pos, neg = out.chunk(2)
                    out = pos + guidance_scale * (pos - neg)
                latents = scheduler.step(-out, t, latents, return_dict=False)[0]
        return latents

    def decode_latents(self, latents: Any) -> Image.Image:
        vae = self.pipeline.vae
        # The encode's sources (LatentManager): the definition's scaling, the VAE config's shift.
        scaling = float(self._arch()["vae_scaling_factor"])
        shift = float(getattr(vae.config, "shift_factor", None) or 0.0)
        z = latents.to(device=self.device, dtype=next(vae.parameters()).dtype)
        if getattr(vae.config, "temperal_downsample", None) is not None:
            z = z.unsqueeze(2)
        with torch.no_grad():
            image = vae.decode(z / scaling + shift, return_dict=False)[0]
        if image.dim() == 5:
            image = image.squeeze(2)
        rgb = (image[0, :3].float() / 2 + 0.5).clamp(0, 1)
        array = (rgb.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        return Image.fromarray(array, mode="RGB")
