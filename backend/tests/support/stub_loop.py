"""A bare CPU trainer for driving the real ``PipelineTrainMixin.train()``, and its parts.

``StubLoop`` answers every hook the loop calls with a constant and records the index of each
step it trains in ``self._trained``; a subclass sets up the state (``config``, ``optimizer``,
``checkpoint_manager`` and the rest) the loop reads. ``StopAt`` is the signal manager that asks
for a soft stop at the top of one step, and ``tiny_lora`` a four-wide LoRA model of any LoRA config.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from app.engine.core.pipeline.pipeline_train import PipelineTrainMixin


def tiny_lora(fill: float = 0.5, *, adapter_name: str = "default", **config: Any) -> Any:
    """A one-layer LoRA model whose ``lora_B`` is filled with ``fill``, so it trains from the start."""
    torch.manual_seed(0)
    lora = LoraConfig(**{"r": 2, "lora_alpha": 2, "target_modules": ["0"], **config})
    model = get_peft_model(nn.Sequential(nn.Linear(4, 4)), lora, adapter_name=adapter_name)
    with torch.no_grad():
        model.base_model.model[0].lora_B[adapter_name].weight.fill_(fill)
    return model


class StopAt:
    """``handle_signals`` answers "soft_stop" at the top of ``stop_at``, and nothing else."""

    def __init__(self, trainer: Any, stop_at: int | None) -> None:
        self.trainer = trainer
        self.stop_at = stop_at

    def handle_signals(self):
        if self.stop_at is not None and self.trainer.global_step == self.stop_at:
            return "soft_stop"
        return None


class StubLoop(PipelineTrainMixin):
    """The loop's hooks on a constant batch of one image; ``self._model`` is what trains."""

    _model: nn.Module
    _trained: list[int]

    def _get_primary_model(self):
        return self._model

    def _build_trainable_components(self):
        return {"unet": self._model}

    def _iter_training_batches(self, batch_size):
        while True:
            yield [{"id": 0}]

    def _get_batch(self, batch_items, decode_pixels=True):
        return {"images": torch.ones(1, 3, 8, 8), "ids": [0], "paths": ["a.png"], "captions": ["a"]}

    def _load_control_latents(self, batch):
        pass

    def _attach_conditioning(self, batch, latents):
        pass

    def encode_text(self, captions, dtype, batch=None):
        return torch.zeros(1, 4)

    def prepare_latents_for_training(self, latents):
        return latents

    def prepare_noise_for_training(self, noise):
        return noise

    def sample_timesteps(self, batch_size, latents):
        return torch.zeros(batch_size)

    def add_noise(self, latents, noise, timesteps):
        return latents

    def forward_pass(self, noisy_input, timesteps, text_emb, batch):
        self._trained.append(self.global_step)
        return self._model(noisy_input)

    def compute_target(self, latents, noise, timesteps):
        return torch.zeros_like(latents)

    def _compute_step_loss(self, pred, target, timesteps, batch, grad_accum):
        return (pred - target).pow(2).mean()

    def on_epoch_end(self, epoch_num):
        pass

    def get_te_cache(self):
        return None

    def _build_cache_manifest(self):
        return None
