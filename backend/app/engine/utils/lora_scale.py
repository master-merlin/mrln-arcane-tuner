"""The trained LoRA strength, folded into an exported file's weights.

PEFT applies ``scaling * lora_B @ lora_A``. A file with ``lora_A``/``lora_B`` keys and no ``.alpha``
tensor is read at scale 1 by ComfyUI, diffusers and ai-toolkit, and none of them reads the header's
``ss_network_alpha``, so every such export multiplies the scale into ``lora_B`` and records the rank
as its alpha.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from peft import get_peft_model_state_dict

from app.engine.core.training_adapter import USER_ADAPTER


def scale_of(rank: int, alpha: float, use_rslora: bool = False) -> float:
    """PEFT's LoRA scale: ``alpha / rank``, or ``alpha / sqrt(rank)`` for rsLoRA."""
    return alpha / math.sqrt(rank) if use_rslora else alpha / rank


def export_scale(peft_cfg: Any) -> float:
    """The one scale that carries this adapter's trained strength.

    Raises:
        ValueError: The adapter has no single scale to fold (DoRA, a rank or alpha pattern, no rank).
    """
    if getattr(peft_cfg, "use_dora", False) is True:
        raise ValueError("cannot export this LoRA: DoRA is not a plain scaled lora_B @ lora_A")
    for name in ("rank_pattern", "alpha_pattern"):
        pattern = getattr(peft_cfg, name, None)
        if isinstance(pattern, dict) and pattern:
            raise ValueError(f"cannot export this LoRA: {name} gives its modules different scales")
    rank = int(getattr(peft_cfg, "r", 0) or 0)
    if rank <= 0:
        raise ValueError(f"cannot export this LoRA: its rank is {rank}")
    alpha = float(getattr(peft_cfg, "lora_alpha", rank))
    return scale_of(rank, alpha, getattr(peft_cfg, "use_rslora", False) is True)


def fold_scale(state_dict: Mapping[str, torch.Tensor], scale: float) -> dict[str, torch.Tensor]:
    """``state_dict`` with every ``lora_B`` tensor scaled in fp32.

    Never in place: a PEFT state dict holds the live parameters. At scale 1 the tensors pass through
    untouched, so the file stays what it was.
    """
    if scale == 1.0:
        return dict(state_dict)
    return {
        key: value.detach().float() * scale if ".lora_B." in key else value
        for key, value in state_dict.items()
    }


def export_adapter(model: Any) -> tuple[dict[str, torch.Tensor], int]:
    """The user's LoRA as a file carries it: PEFT-named tensors with the scale folded in, and the rank.

    The rank is also the file's alpha, since the folded weights are read at scale 1.

    Raises:
        ValueError: The model has no user adapter, or :func:`export_scale` refuses it. A caller that
            writes several files calls this for each before it writes one.
    """
    config = model.peft_config.get(USER_ADAPTER)
    if config is None:
        raise ValueError(f"cannot export this LoRA: the model has no adapter named {USER_ADAPTER!r}")
    scale = export_scale(config)
    return fold_scale(get_peft_model_state_dict(model, adapter_name=USER_ADAPTER), scale), int(config.r)
