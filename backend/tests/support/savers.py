"""One saver per saver class the registry's definitions name, and tiny LoRA components it accepts.

Shared by the tests that drive every family's real save path.
"""
from __future__ import annotations

import functools

import torch
from peft import LoraConfig, get_peft_model

from app.engine.core import noise_map
from app.engine.core.training_adapter import USER_ADAPTER
from app.engine.models.registry import registry


@functools.cache
def savers() -> dict[str, object]:
    """One saver per class, as each definition's own driver builds it."""
    registry.initialize()
    found: dict[str, object] = {}
    for definition_id in sorted(registry.list_models()):
        definition = registry.get_definition(definition_id)
        saver = noise_map.sampling_shell(definition, {}, 10).driver.get_saver()
        found.setdefault(type(saver).__name__, saver)
    return found


# The module path a saver's key conversion accepts; every other saver takes the default.
_MODULE_PATHS = {
    "MossImageSaver": "layers.0.proj.q",
    "MiniMaxH3Saver": "transformer_blocks.0.ff.net.2",
    "MiniMaxH3ImageSaver": "transformer_blocks.0.ff.net.2",
    "Wan21Saver": "blocks.0.attn1.to_q",
    "Wan22Saver": "blocks.0.attn1.to_q",
    "Wan22Ti2v5bSaver": "blocks.0.attn1.to_q",
    "BerniniRSaver": "blocks.0.attn1.to_q",
    "BerniniRDualSaver": "blocks.0.attn1.to_q",
}
_DEFAULT_PATH = "blocks.0.attn.to_q"


def _tiny(path: str) -> torch.nn.Module:
    root = torch.nn.Module()
    node = root
    *parents, leaf = path.split(".")
    for name in parents:
        child = torch.nn.Module()
        node.add_module(name, child)
        node = child
    node.add_module(leaf, torch.nn.Linear(4, 4))
    return root


def components(saver_name: str) -> dict:
    """Tiny LoRA-wrapped components the named saver's key conversion accepts."""
    if saver_name == "HiDreamO1Saver":
        from app.engine.models.families.hidream_o1.lora_wrapper import inject_lora_layers

        model = torch.nn.Module()
        model.language_model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        inject_lora_layers(model, rank=2, alpha=2.0)
        return {"unet": model}
    path = _MODULE_PATHS.get(saver_name, _DEFAULT_PATH)
    leaf = path.rsplit(".", 1)[-1]

    def peft():
        return get_peft_model(_tiny(path), LoraConfig(r=2, lora_alpha=2, target_modules=[leaf]),
                              adapter_name=USER_ADAPTER)

    high = peft()
    return {"unet": high, "unet_high": high, "unet_low": peft()}
