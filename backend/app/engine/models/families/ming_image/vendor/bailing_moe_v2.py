# coding=utf-8
# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified: a prefill-only port of `modeling_bailing_moe_v2.py` and the rope index of
# `get_t_scale_rope_index` from the GitHub repository inclusionAI/Ming-Image at commit
# 041945f5c36d20cbf0fc6debc0a810a747e19644 (that file's Apache-2.0 header above; the repository is
# MIT). What the port keeps, under the checkpoint's own module names so `model.model.*` of
# `mllm/` loads strict with only the prefix stripped: the word embeddings, the attention (fused
# `query_key_value`, per-head RMS q/k norms, video_rope on the first `head_dim *
# partial_rotary_factor` channels with the fixed section [8, 12, 12]), the dense first layer, the
# grouped sigmoid top-k MoE with shared experts and the MultiRouter's text `gate` and `image_gate`,
# and the final norm. What it drops: KV cache, generation, `lm_head`, the audio router
# (`audio_gate`, its tensors skipped at load by name), flash-attention, gradient checkpointing and
# every vision path. Attention runs through `torch.nn.functional.scaled_dot_product_attention` with
# the reference's additive causal + padding mask. `BailingMoeV2Config` is a plain dataclass read
# from `mllm/config.json`'s `llm_config`, not a transformers config.
"""Prefill-only BailingMoeV2 (Ling-mini-2.0) encoder for Ming-Image caption conditioning."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# The reference attention hard-codes this section (`BailingMoeV2Attention.__init__`); its video_rope
# layout needs a rotary width of 2 * sum(section) channels.
MROPE_SECTION = (8, 12, 12)
ROTARY_DIM = 2 * sum(MROPE_SECTION)
# The reference's `get_t_scale_rope_index(..., scale_factor=2.0)` and `spatial_merge_size = 2`.
TIME_SCALE = 2
SPATIAL_MERGE = 2
_SKIPPED_KEYS = (".mlp.audio_gate.",)
_PREFIX = "model.model."


@dataclass(frozen=True)
class BailingMoeV2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rms_norm_eps: float
    rope_theta: float
    num_experts: int
    num_shared_experts: int | None
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    moe_intermediate_size: int
    first_k_dense_replace: int
    router_type: str
    use_qkv_bias: bool
    use_bias: bool
    hidden_act: str

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_llm_config(cls, d: dict) -> BailingMoeV2Config:
        rope = d.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type"))
        if rope_type != "video_rope":
            raise ValueError(f"rope_scaling type must be 'video_rope', got {rope_type!r}")
        router = d.get("router_type", "topN")
        if router not in ("topN", "MultiRouter"):
            raise ValueError(f"router_type must be 'topN' or 'MultiRouter', got {router!r}")
        heads = int(d["num_attention_heads"])
        head_dim = int(d.get("head_dim") or int(d["hidden_size"]) // heads)
        config = cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(d["num_key_value_heads"]),
            head_dim=head_dim,
            partial_rotary_factor=float(d.get("partial_rotary_factor", 0.5)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(d.get("rope_theta", 10000.0)),
            num_experts=int(d["num_experts"]),
            num_shared_experts=d.get("num_shared_experts"),
            num_experts_per_tok=int(d["num_experts_per_tok"]),
            n_group=int(d.get("n_group", 8)),
            topk_group=int(d.get("topk_group", 4)),
            routed_scaling_factor=float(d.get("routed_scaling_factor", 2.5)),
            moe_intermediate_size=int(d["moe_intermediate_size"]),
            first_k_dense_replace=int(d.get("first_k_dense_replace", 0)),
            router_type=router,
            use_qkv_bias=bool(d.get("use_qkv_bias", False)),
            use_bias=bool(d.get("use_bias", True)),
            hidden_act=str(d.get("hidden_act", "silu")),
        )
        if config.rotary_dim != ROTARY_DIM:
            raise ValueError(
                f"rotary width head_dim * partial_rotary_factor = {config.rotary_dim}; the fixed "
                f"video_rope section {list(MROPE_SECTION)} needs {ROTARY_DIM}",
            )
        return config


class BailingMoeV2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _act(name: str):
    if name != "silu":
        raise ValueError(f"hidden_act must be 'silu', got {name!r}")
    return F.silu


class BailingMoeV2MLP(nn.Module):
    def __init__(self, config: BailingMoeV2Config, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = _act(config.hidden_act)

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class BailingMoeV2Gate(nn.Module):
    """Sigmoid scores, bias-corrected grouped top-k, renormalised and scaled routing weights."""

    def __init__(self, config: BailingMoeV2Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty((config.num_experts, config.hidden_size)))
        self.expert_bias = nn.Parameter(torch.zeros(config.num_experts), requires_grad=False)

    def _group_limited_topk(self, scores: torch.Tensor) -> torch.Tensor:
        num_tokens = scores.shape[0]
        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, self.n_group, self.num_experts // self.n_group)
            .reshape(num_tokens, -1)
        )
        masked = scores.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(hidden_states.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        topk_idx = self._group_limited_topk(scores + self.expert_bias)
        weights = torch.gather(scores, dim=1, index=topk_idx)
        if self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, weights * self.routed_scaling_factor


class BailingMoeV2SparseMoeBlock(nn.Module):
    def __init__(self, config: BailingMoeV2Config):
        super().__init__()
        self.router_type = config.router_type
        self.experts = nn.ModuleList(
            BailingMoeV2MLP(config, config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.gate = BailingMoeV2Gate(config)
        if self.router_type == "MultiRouter":
            self.image_gate = BailingMoeV2Gate(config)
        self.shared_experts = (
            BailingMoeV2MLP(config, config.moe_intermediate_size * config.num_shared_experts)
            if config.num_shared_experts is not None
            else None
        )

    def forward(self, hidden_states: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, hidden = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        if self.router_type == "MultiRouter" and image_mask is not None:
            # The reference computes both gates for every token and picks the image gate's choice
            # where the token is an image (query) slot.
            image_idx, image_weight = self.image_gate(hidden_states)
            pick = image_mask.reshape(-1, 1).to(torch.bool)
            topk_idx = torch.where(pick, image_idx, topk_idx)
            topk_weight = torch.where(pick, image_weight, topk_weight)

        flat = hidden_states.reshape(-1, hidden)
        n_tokens, top_k = topk_idx.shape
        # Sort the (token, slot) pairs by expert; a stable sort keeps each expert's tokens in
        # token order, so every expert sees the same rows in the same order as a per-expert scan.
        flat_idx = topk_idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        counts = torch.bincount(flat_idx, minlength=len(self.experts)).tolist()
        out = torch.zeros(n_tokens * top_k, hidden, dtype=flat.dtype, device=flat.device)
        start = 0
        for e, count in enumerate(counts):
            if count == 0:
                continue
            pairs = order[start:start + count]
            out[pairs] = self.experts[e](flat[pairs // top_k])
            start += count
        out = out.view(n_tokens, top_k, hidden)
        y = (out.to(topk_weight.dtype) * topk_weight.unsqueeze(-1)).sum(dim=1).to(flat.dtype)
        y = y.view(bsz, seq_len, hidden)
        if self.shared_experts is not None:
            y = y + self.shared_experts(hidden_states)
        return y


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _video_rope_rows() -> list[int]:
    """Source row (t 0, h 1, w 2) of each rotary channel, the reference's video_rope order:
    sections reversed to (24, 8, 24, 8); the 24-wide ones alternate the h and w rows one channel at
    a time, the 8-wide ones take the t row. Channel ``c`` reads channel ``c`` of its row."""
    section = [MROPE_SECTION[0], MROPE_SECTION[1] + MROPE_SECTION[2]] * 2
    return [
        (1 if j % 2 == 0 else 2) if i % 2 == 0 else 0
        for i, width in enumerate(section[::-1])
        for j in range(width)
    ]


_ROPE_ROWS = _video_rope_rows()


def _video_rope_cos_sin(
    position_ids: torch.Tensor, config: BailingMoeV2Config, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin ``[B, 1, L, rotary_dim]`` for 3-row position ids ``[3, B, L]``."""
    device = position_ids.device
    dim = config.rotary_dim
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq  # [3, B, L, dim / 2]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    rows = torch.tensor(_ROPE_ROWS, device=device)
    cols = torch.arange(len(_ROPE_ROWS), device=device)
    return cos[rows, ..., cols].permute(1, 2, 0).unsqueeze(1), sin[rows, ..., cols].permute(1, 2, 0).unsqueeze(1)


class BailingMoeV2Attention(nn.Module):
    def __init__(self, config: BailingMoeV2Config):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.query_key_value = nn.Linear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=config.use_qkv_bias,
        )
        self.q_norm = BailingMoeV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = BailingMoeV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.dense = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.use_bias)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        qkv = self.query_key_value(hidden_states).view(
            bsz, q_len, self.num_heads + 2 * self.num_kv_heads, self.head_dim,
        )
        q, k, v = qkv.split([self.num_heads, self.num_kv_heads, self.num_kv_heads], dim=-2)
        q = self.q_norm(q.transpose(1, 2).contiguous())
        k = self.k_norm(k.transpose(1, 2).contiguous())
        v = v.transpose(1, 2).contiguous()

        cos, sin = cos_sin
        rot = cos.shape[-1]
        q_rot, q_pass = q[..., :rot], q[..., rot:]
        k_rot, k_pass = k[..., :rot], k[..., rot:]
        q = torch.cat([q_rot * cos + _rotate_half(q_rot) * sin, q_pass], dim=-1)
        k = torch.cat([k_rot * cos + _rotate_half(k_rot) * sin, k_pass], dim=-1)

        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=0.0, scale=1.0 / math.sqrt(self.head_dim),
        )
        return self.dense(out.transpose(1, 2).reshape(bsz, q_len, -1))


class BailingMoeV2DecoderLayer(nn.Module):
    def __init__(self, config: BailingMoeV2Config, layer_idx: int):
        super().__init__()
        self.attention = BailingMoeV2Attention(config)
        self.mlp = (
            BailingMoeV2SparseMoeBlock(config)
            if layer_idx >= config.first_k_dense_replace
            else BailingMoeV2MLP(config, config.intermediate_size)
        )
        self.input_layernorm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask, cos_sin, image_mask):
        residual = hidden_states
        hidden_states = residual + self.attention(self.input_layernorm(hidden_states), attention_mask, cos_sin)
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states), image_mask)


def _additive_causal_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``[B, 1, L, L]``: 0 where a query may attend, the dtype's minimum elsewhere (causal and key
    padding), as the reference's eager path builds it."""
    bsz, length = attention_mask.shape
    device = attention_mask.device
    allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    allowed = allowed.unsqueeze(0) & attention_mask.bool()[:, None, :]
    mask = torch.zeros(bsz, 1, length, length, dtype=dtype, device=device)
    return mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


class BailingMoeV2Encoder(nn.Module):
    """The LLM's prefill pass: embeddings in, normalised final state and captured layers out."""

    def __init__(self, config: BailingMoeV2Config):
        super().__init__()
        self.config = config
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            BailingMoeV2DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.norm.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.norm.weight.device

    def get_input_embeddings(self) -> nn.Embedding:
        return self.word_embeddings

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        capture_layers: Sequence[int] = (),
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run every layer once.

        ``capture_layers`` uses the reference's ``output_hidden_states`` numbering: ``i`` is the
        input of layer ``i`` (``0`` the embeddings) and ``num_hidden_layers`` the normalised output.
        ``image_mask`` ``[B, L]`` marks the query slots the MultiRouter routes through ``image_gate``.
        """
        n_layers = self.config.num_hidden_layers
        wanted = set(capture_layers)
        bad = sorted(i for i in wanted if not 0 <= i <= n_layers)
        if bad:
            raise ValueError(f"capture_layers {bad} outside 0..{n_layers}")
        hidden = inputs_embeds
        mask = _additive_causal_mask(attention_mask, hidden.dtype)
        cos_sin = _video_rope_cos_sin(position_ids, self.config, hidden.dtype)
        captured: dict[int, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            if i in wanted:
                captured[i] = hidden
            hidden = layer(hidden, mask, cos_sin, image_mask)
        hidden = self.norm(hidden)
        if n_layers in wanted:
            captured[n_layers] = hidden
        return hidden, captured

    @classmethod
    def from_pretrained(
        cls, mllm_dir: str | Path, torch_dtype: torch.dtype = torch.bfloat16, **_: object,
    ) -> BailingMoeV2Encoder:
        """Read ``config.json``'s ``llm_config`` and only the ``model.model.*`` tensors of the
        shards (never the vision tower or ``lm_head``); every module key must be present."""
        from safetensors import safe_open

        mllm_dir = Path(mllm_dir)
        raw = json.loads((mllm_dir / "config.json").read_text(encoding="utf-8"))
        config = BailingMoeV2Config.from_llm_config(raw.get("llm_config", raw))
        index = mllm_dir / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = mllm_dir / "model.safetensors"
            with safe_open(str(single), framework="pt") as f:
                weight_map = {k: single.name for k in f.keys()}
        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(_PREFIX) and not any(s in key for s in _SKIPPED_KEYS):
                by_shard.setdefault(shard, []).append(key)

        with torch.device("meta"):
            model = cls(config)
        state: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(mllm_dir / shard), framework="pt") as f:
                for key in keys:
                    state[key[len(_PREFIX):]] = f.get_tensor(key).to(torch_dtype)
        missing = sorted(set(model.state_dict()) - set(state))
        unexpected = sorted(set(state) - set(model.state_dict()))
        if missing or unexpected:
            raise RuntimeError(
                f"BailingMoeV2 weights in {mllm_dir} do not match the module: "
                f"missing {missing[:20]}, unexpected {unexpected[:20]}",
            )
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()


def text_position_ids(
    attention_mask: torch.Tensor, query_grid: tuple[int, int, int],
) -> torch.Tensor:
    """``[3, B, L]`` video_rope position ids for rows laid out as text, ``<image>``, the query
    block of ``query_grid`` (t, h, w before the 2x2 merge) and ``</image>``, as the reference's
    ``get_t_scale_rope_index(..., scale_factor=2.0)`` gives them. Padding positions hold 1."""
    t, h, w = query_grid[0], query_grid[1] // SPATIAL_MERGE, query_grid[2] // SPATIAL_MERGE
    n_query = t * h * w
    bsz, length = attention_mask.shape
    position_ids = torch.ones(3, bsz, length, dtype=torch.long, device=attention_mask.device)
    for row in range(bsz):
        valid = attention_mask[row] == 1
        n = int(valid.sum())
        text_len = n - n_query - 1  # the text and the `<image>` token before the first query slot
        if text_len < 1:
            raise ValueError(
                f"row {row} has {n} valid tokens, too few for the {n_query}-token query block",
            )
        text = torch.arange(text_len).view(1, -1).expand(3, -1)
        t_index = torch.arange(t).view(-1, 1).expand(-1, h * w).flatten() * TIME_SCALE + text_len
        h_index = torch.arange(h).view(1, -1, 1).expand(t, -1, w).flatten() - (h - 1) // 2 + t_index
        w_index = torch.arange(w).view(1, 1, -1).expand(t, h, -1).flatten() - (w - 1) // 2 + t_index
        tail_start = int(t_index.max()) + 1
        tail = torch.arange(n - text_len - n_query).view(1, -1).expand(3, -1) + tail_start
        positions = torch.cat([text, torch.stack([t_index, h_index, w_index]), tail], dim=1)
        position_ids[:, row, valid] = positions.to(position_ids.device)
    return position_ids
