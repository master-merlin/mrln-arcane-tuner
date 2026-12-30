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


def saver_key(cls: type) -> str:
    """Module and class name: two families' classes with one short name stay two entries."""
    return f"{cls.__module__}.{cls.__qualname__}"


@functools.cache
def savers() -> dict[str, object]:
    """One saver per class, as each definition's own driver builds it, by ``saver_key``."""
    registry.initialize()
    found: dict[str, object] = {}
    for definition_id in sorted(registry.list_models()):
        definition = registry.get_definition(definition_id)
        saver = noise_map.sampling_shell(definition, {}, 10).driver.get_saver()
        found.setdefault(saver_key(type(saver)), saver)
    return found


# The module path a saver's key conversion accepts; every other saver takes the default.
_FAMILIES = "app.engine.models.families."
_HIDREAM_O1 = _FAMILIES + "hidream_o1.saver.HiDreamO1Saver"
_MODULE_PATHS = {
    _FAMILIES + "moss_image.saver.MossImageSaver": "layers.0.proj.q",
    _FAMILIES + "minimax_h3.saver.MiniMaxH3Saver": "transformer_blocks.0.ff.net.2",
    _FAMILIES + "minimax_h3_image.saver.MiniMaxH3ImageSaver": "transformer_blocks.0.ff.net.2",
    _FAMILIES + "wan21.saver.Wan21Saver": "blocks.0.attn1.to_q",
    _FAMILIES + "wan22.saver.Wan22Saver": "blocks.0.attn1.to_q",
    _FAMILIES + "wan22_ti2v_5b.saver.Wan22Ti2v5bSaver": "blocks.0.attn1.to_q",
    _FAMILIES + "bernini_r.saver.BerniniRSaver": "blocks.0.attn1.to_q",
    _FAMILIES + "bernini_r.saver.BerniniRDualSaver": "blocks.0.attn1.to_q",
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


def _fill(model: torch.nn.Module, seed: int = 0) -> None:
    """Fixed nonzero multiples of 0.125, exact in fp16 and bf16 also once scaled; PEFT's own lora_B is 0."""
    weights = [p for name, p in model.named_parameters() if "lora_" in name]
    with torch.no_grad():
        for index, weight in enumerate(weights):
            steps = torch.arange(weight.numel(), dtype=torch.float32).reshape(weight.shape) + seed
            weight.copy_((steps % (5 + index % 4) + 1) * 0.125)


def components(saver_key: str, rank: int = 2, alpha: float = 2.0, first_adapter: str | None = None) -> dict:
    """Tiny LoRA-wrapped components the named saver's key conversion accepts, with nonzero weights.

    ``unet`` (a dual-expert run's active expert) and the two experts each hold different weights, so a
    file made from the wrong one shows. ``first_adapter`` names another PEFT adapter, of rank and
    alpha 8, that the model carries ahead of the user's.
    """
    if saver_key == _HIDREAM_O1:
        from app.engine.models.families.hidream_o1.lora_wrapper import inject_lora_layers

        model = torch.nn.Module()
        model.language_model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        inject_lora_layers(model, rank=rank, alpha=alpha)
        _fill(model)
        return {"unet": model}
    path = _MODULE_PATHS.get(saver_key, _DEFAULT_PATH)
    leaf = path.rsplit(".", 1)[-1]

    def peft(seed: int):
        user = LoraConfig(r=rank, lora_alpha=alpha, target_modules=[leaf])
        if first_adapter is None:
            model = get_peft_model(_tiny(path), user, adapter_name=USER_ADAPTER)
        else:
            other = LoraConfig(r=8, lora_alpha=8, target_modules=[leaf])
            model = get_peft_model(_tiny(path), other, adapter_name=first_adapter)
            model.add_adapter(USER_ADAPTER, user)
        _fill(model, seed)
        return model

    return {"unet": peft(1), "unet_high": peft(0), "unet_low": peft(2)}


def trained_delta(model: torch.nn.Module) -> torch.Tensor:
    """The weight change the one LoRA layer of a ``components`` model trains, from the live layer itself."""
    for module in model.modules():
        if hasattr(module, "lora_up") and hasattr(module, "lora_down"):
            return (module.scaling * module.lora_up @ module.lora_down).detach()
        if hasattr(module, "lora_B") and USER_ADAPTER in module.lora_B:
            down, up = module.lora_A[USER_ADAPTER].weight, module.lora_B[USER_ADAPTER].weight
            return (module.scaling[USER_ADAPTER] * up @ down).detach()
    raise AssertionError("the model carries no LoRA layer")
