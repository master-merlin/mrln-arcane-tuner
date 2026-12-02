"""Tiny Ming-Image fixtures shared by the family's tests (CPU, float32, never real weights)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

# The checkpoint's LLM shape, shrunk. head_dim 128 x partial_rotary_factor 0.5 keeps the 64-wide
# rotary block the reference's fixed mrope section [8, 12, 12] needs; MultiRouter, video_rope and
# the dense first layer are the checkpoint's.
TINY_LLM = {
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "partial_rotary_factor": 0.5,
    "hidden_act": "silu",
    "use_qkv_bias": False,
    "use_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 600000,
    "rope_scaling": {"factor": None, "type": "video_rope"},
    "pad_token_id": 0,
    "num_experts": 8,
    "num_shared_experts": 1,
    "num_experts_per_tok": 2,
    "n_group": 2,
    "topk_group": 1,
    "routed_scaling_factor": 2.5,
    "moe_intermediate_size": 8,
    "first_k_dense_replace": 1,
    "router_type": "MultiRouter",
    "max_position_embeddings": 4096,
    "image_patch_token": 60,
    "image_start_token": 61,
    "image_end_token": 62,
    "video_patch_token": 63,
    "video_start_token": 58,
    "video_end_token": 59,
}


def reference_llm(seed: int = 0):
    """The pinned reference ``BailingMoeV2Model`` on TINY_LLM, every tensor seeded non-trivially."""
    from tests.engine.families.ming_image.vendor.reference.configuration_bailing_moe_v2 import (
        BailingMoeV2Config,
    )
    from tests.engine.families.ming_image.vendor.reference.modeling_bailing_moe_v2 import (
        BailingMoeV2Model,
    )

    config = BailingMoeV2Config(**TINY_LLM, _attn_implementation="eager")
    torch.manual_seed(seed)
    model = BailingMoeV2Model(config).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("expert_bias"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.1)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return model


# The checkpoint's mlp/config.json with the widths shrunk: c_dim 24 (the tiny DiT's cap_feat_dim),
# inner 32 (the tiny DiT's dim), the tiny LLM's layers 1, 2, 3 (3 = its normalised output).
TINY_MLP = {
    "use_identity_mlp": True,
    "use_vlm_directvlm_condition": True,
    "use_learnable_token_condition": True,
    "diffusion_c_input_dim": 24,
    "text_encoder_norm": False,
    "connector_norm": False,
    "img_gen_scales": [16],
    "selected_hidden_states_layers": [1, 2, 3],
    "diffusion_inner_dim": 32,
}
TINY_CONNECTOR = {
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}

# Word-level vocabulary: the specials at the tiny LLM's ids, then the words the tests use.
_SPECIALS = {
    "[UNK]": 1,
    "<|role_end|>": 2,
    "<role>": 3,
    "</role>": 4,
    "<imagePatch>": TINY_LLM["image_patch_token"],
    "<image>": TINY_LLM["image_start_token"],
    "</image>": TINY_LLM["image_end_token"],
}
_WORDS = [
    "SYSTEM", "HUMAN", "ASSISTANT", "detailed", "thinking", "off", "a", "cat", "red", "poster",
    "with", "the", "word", "SALE", ".", "。",
]


def tiny_tokenizer():
    """A ``PreTrainedTokenizerFast`` whose image tokens carry the tiny LLM's ids."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = dict(_SPECIALS)
    for i, word in enumerate(_WORDS):
        vocab[word] = 5 + i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([k for k in _SPECIALS if k != "[UNK]"])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", eos_token="<|role_end|>", pad_token="<|role_end|>",
    )


def projector_state(seed: int = 0) -> dict[str, torch.Tensor]:
    """``mlp/model.safetensors`` of the tiny shapes: the four key groups of the checkpoint."""
    g = torch.Generator().manual_seed(seed)
    llm, conn = TINY_LLM["hidden_size"], TINY_CONNECTOR["hidden_size"]
    c_dim, inner = TINY_MLP["diffusion_c_input_dim"], TINY_MLP["diffusion_inner_dim"]
    direct_in = llm * len(TINY_MLP["selected_hidden_states_layers"])
    return {
        "query_tokens_dict.16x16": torch.randn(256, llm, generator=g),
        "proj_in.weight": torch.randn(conn, llm, generator=g) * 0.3,
        "proj_in.bias": torch.randn(conn, generator=g) * 0.1,
        "proj_out.weight": torch.randn(c_dim, conn, generator=g) * 0.3,
        "proj_out.bias": torch.randn(c_dim, generator=g) * 0.1,
        "proj_directvlm.0.weight": 1.0 + torch.randn(direct_in, generator=g) * 0.1,
        "proj_directvlm.1.weight": torch.randn(inner, direct_in, generator=g) * 0.3,
        "proj_directvlm.1.bias": torch.randn(inner, generator=g) * 0.1,
    }


def write_mlp_dir(path: Path, state: dict[str, torch.Tensor], config: dict | None = None) -> Path:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config or TINY_MLP), encoding="utf-8")
    return path


def reference_connector(seed: int = 0):
    """A tiny ``Qwen2ForCausalLM``, the class the reference loads ``connector/`` with."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(Qwen2Config(**TINY_CONNECTOR)).eval()
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.1)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


def write_mllm_dir(
    path: Path, state_dict: dict[str, torch.Tensor], *, decoys: bool = True,
) -> Path:
    """Write ``state_dict`` (LLM keys, no prefix) as a two-shard ``mllm/`` like the checkpoint's:
    keys under ``model.model.``, plus decoy ``vision.*`` / ``linear_proj.*`` / ``model.lm_head.*``
    tensors and the checkpoint's ``audio_gate`` tensors."""
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    full = {f"model.model.{k}": v.contiguous() for k, v in state_dict.items()}
    if decoys:
        full["vision.blocks.0.attn.qkv.weight"] = torch.full((4, 4), 7.0)
        full["linear_proj.0.weight"] = torch.full((16, 4), 7.0)
        full["model.lm_head.weight"] = torch.full((TINY_LLM["vocab_size"], 16), 7.0)
    keys = sorted(full)
    half = len(keys) // 2
    shards = {
        "model-00001-of-00002.safetensors": keys[:half],
        "model-00002-of-00002.safetensors": keys[half:],
    }
    weight_map = {}
    for shard, shard_keys in shards.items():
        save_file({k: full[k] for k in shard_keys}, str(path / shard))
        weight_map.update({k: shard for k in shard_keys})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({
            "architectures": ["BailingMM2NativeForConditionalGeneration"],
            "llm_config": {**TINY_LLM, "architectures": ["BailingMoeV2ForCausalLM"]},
        }),
        encoding="utf-8",
    )
    return path
