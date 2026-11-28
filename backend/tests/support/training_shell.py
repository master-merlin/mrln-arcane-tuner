"""A definition's own trainer, built as a training job builds it, on the CPU and without weights.

The noise map's base config, then ``config``, with ``max_train_steps`` ``steps``; the family and
the trainer from their own constructors; the shared ``setup()``; then, with ``noise_path``, the
noise path a job builds once the model is loaded, on the trainer's own scheduler (one that raises
is kept as the noise map keeps it). For the tests of the opt-in noise samplers.
"""
from __future__ import annotations

import asyncio
import copy

import torch

from app.engine.core import noise_map
from app.engine.models.registry import registry


def job_trainer(definition, config: dict, *, steps: int = 1000, noise_path: bool = True):
    """``definition`` (an id or a definition)'s trainer, set up as a job sets it up."""
    if isinstance(definition, str):
        definition = registry.get_definition(definition)
    run_config = {**copy.deepcopy(noise_map._BASE_CONFIG), **config, "max_train_steps": steps}
    family = registry.get_family_class(definition.family)(definition, run_config)
    trainer = family.get_trainer_class()(definition=definition, run_config=run_config)
    trainer.device = torch.device("cpu")
    trainer.max_train_steps = steps
    asyncio.run(trainer.setup())
    if noise_path:
        try:
            scheduler = noise_map._init_scheduler(trainer)
        except Exception as exc:  # noqa: BLE001 -- as the noise map's shell keeps it
            scheduler = noise_map._FailedScheduler(exc)
        trainer._init_noise_path(scheduler)
    return trainer
