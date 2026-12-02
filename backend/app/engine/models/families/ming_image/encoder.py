"""Ming-Image caption conditioning: two streams from one prefill pass of the MLLM's LLM.

The reference (``inclusionAI/Ming-Image`` @ ``041945f5``, ``modeling_bailingmm2.py``
``get_condition_embeds_for_image_gen`` and ``processing_bailingmm2.py`` ``apply_chat_template``)
builds the chat prompt, appends ``<image>``, 256 ``<imagePatch>`` slots and ``</image>``, puts the
256 learned query tokens into the slot embeddings and runs the LLM once, causally, with the slots
routed through the MoE's ``image_gate``. Then:

* **query stream** ``[256, diffusion_c_input_dim]``: the normalised final states at the slots ->
  ``proj_in`` -> the Qwen2 connector, bidirectional -> ``proj_out``; the DiT embeds it
  (``cap_feats``, through ``cap_embedder``);
* **direct stream** ``[T, diffusion_inner_dim]``: the states of the configured layers
  (``selected_hidden_states_layers``, the reference's ``output_hidden_states`` numbering) at the
  ``T`` text tokens before ``<image>``, concatenated in that order -> ``proj_directvlm``; the DiT
  appends it raw (``cap_feats_2``).

Numerical equality with the reference is ``tests/engine/families/ming_image/
test_ming_image_caption_parity.py``. Nothing here imports torch-heavy modules at import time
beyond torch itself; the loader builds these classes on first use.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

SYSTEM_PROMPT = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
USER_PREFIX = "<role>HUMAN</role>"
ASSISTANT_PREFIX = "<role>ASSISTANT</role>"
IMAGE_START = "<image>"
IMAGE_PATCH = "<imagePatch>"
IMAGE_END = "</image>"
QUERY_SCALE = 16
NUM_QUERY_TOKENS = QUERY_SCALE * QUERY_SCALE
# The reference's image_grid_thw row for one query scale: [1, 2, scale * scale * 2].
QUERY_GRID = (1, 2, NUM_QUERY_TOKENS * 2)

# The mlp/config.json values this family supports, each the 0.2 checkpoint's; any other value is
# a branch of the reference no test here covers, so it is refused by name.
_REQUIRED_MLP = {
    "use_identity_mlp": True,
    "use_vlm_directvlm_condition": True,
    "use_learnable_token_condition": True,
    "text_encoder_norm": False,
    "connector_norm": False,
    "img_gen_scales": [QUERY_SCALE],
}


def build_prompt(caption: str, eos: str) -> str:
    """The reference chat prompt for one caption, with the query block appended."""
    return (
        SYSTEM_PROMPT + eos + USER_PREFIX + caption + eos + ASSISTANT_PREFIX
        + IMAGE_START + IMAGE_PATCH * NUM_QUERY_TOKENS + IMAGE_END
    )


class MingCaptionProjector(nn.Module):
    """The ``mlp/`` component: learned query tokens and the three projections."""

    def __init__(self, mlp_config: dict, llm_hidden: int, connector_hidden: int):
        super().__init__()
        for key, want in _REQUIRED_MLP.items():
            if mlp_config.get(key) != want:
                raise ValueError(
                    f"mlp/config.json {key}={mlp_config.get(key)!r} is not supported "
                    f"(this family implements {key}={want!r}, the Ming-Image 0.2 value)",
                )
        from diffusers.models.normalization import RMSNorm

        self.selected_layers = [int(i) for i in mlp_config["selected_hidden_states_layers"]]
        c_dim = int(mlp_config["diffusion_c_input_dim"])
        inner = int(mlp_config["diffusion_inner_dim"])
        direct_in = llm_hidden * len(self.selected_layers)
        self.query_tokens_dict = nn.ParameterDict(
            {f"{QUERY_SCALE}x{QUERY_SCALE}": nn.Parameter(torch.zeros(NUM_QUERY_TOKENS, llm_hidden))},
        )
        self.proj_in = nn.Linear(llm_hidden, connector_hidden)
        self.proj_out = nn.Linear(connector_hidden, c_dim)
        self.proj_directvlm = nn.Sequential(RMSNorm(direct_in, eps=1e-5), nn.Linear(direct_in, inner, bias=True))

    @property
    def query_tokens(self) -> torch.Tensor:
        return self.query_tokens_dict[f"{QUERY_SCALE}x{QUERY_SCALE}"]

    @property
    def dtype(self) -> torch.dtype:
        return self.proj_in.weight.dtype

    @classmethod
    def from_pretrained(
        cls, mlp_dir: str | Path, torch_dtype: torch.dtype = torch.float32, **_: object,
    ) -> MingCaptionProjector:
        """Read ``config.json`` and ``model.safetensors`` strictly (widths from the tensors)."""
        from safetensors.torch import load_file

        mlp_dir = Path(mlp_dir)
        config = json.loads((mlp_dir / "config.json").read_text(encoding="utf-8"))
        state = load_file(str(mlp_dir / "model.safetensors"))
        query = state.get(f"query_tokens_dict.{QUERY_SCALE}x{QUERY_SCALE}")
        proj_in = state.get("proj_in.weight")
        if query is None or proj_in is None:
            raise RuntimeError(
                f"{mlp_dir / 'model.safetensors'} lacks query_tokens_dict.{QUERY_SCALE}x{QUERY_SCALE} "
                "or proj_in.weight",
            )
        model = cls(config, llm_hidden=int(query.shape[1]), connector_hidden=int(proj_in.shape[0]))
        missing = sorted(set(model.state_dict()) - set(state))
        unexpected = sorted(set(state) - set(model.state_dict()))
        if missing or unexpected:
            raise RuntimeError(
                f"caption projector weights in {mlp_dir} do not match: "
                f"missing {missing}, unexpected {unexpected}",
            )
        model.load_state_dict(state, strict=True)
        return model.to(torch_dtype).eval()


def run_connector(connector: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """The Qwen2 connector over ``[B, L, H]``, bidirectional as the reference runs it: every layer's
    ``is_causal`` off and an all-ones ``[B, 1, L, L]`` mask; returns the normalised last state."""
    for layer in connector.layers:
        layer.self_attn.is_causal = False
    bsz, length, _ = hidden.shape
    mask = torch.ones(bsz, 1, length, length, device=hidden.device)
    return connector(inputs_embeds=hidden, attention_mask=mask).last_hidden_state


_FINGERPRINT_SAMPLES = 1024  # values read per tensor: a strided sample across the whole tensor


def weights_fingerprint(tokenizer, parts: dict[str, nn.Module]) -> str:
    """A short identity of the encoder weights: every tensor's name, shape and dtype and a strided
    sample of its values, plus the tokenizer's vocabulary. Another revision or checkpoint of any
    part (even with the same shapes) gives another value; reading it costs seconds, not a pass
    over the 33 GB of weights."""
    digest = hashlib.sha256()
    if hasattr(tokenizer, "get_vocab"):
        vocab = sorted(tokenizer.get_vocab().items())
        digest.update(json.dumps(vocab, ensure_ascii=False).encode("utf-8"))
    for key, module in parts.items():
        for name, tensor in module.state_dict().items():
            flat = tensor.detach().reshape(-1)
            step = max(1, flat.numel() // _FINGERPRINT_SAMPLES)
            sample = flat[::step][:_FINGERPRINT_SAMPLES].to("cpu", torch.float32)
            digest.update(f"{key}.{name}:{tuple(tensor.shape)}:{tensor.dtype};".encode())
            digest.update(sample.numpy().tobytes())
    return digest.hexdigest()[:16]


def _param_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    p = next(module.parameters())
    return p.device, p.dtype


def encode_caption(
    caption: str, *, tokenizer, llm: nn.Module, connector: nn.Module, projector: MingCaptionProjector,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(query [256, c_dim], direct [T, inner_dim])`` for one caption, on the LLM's device."""
    from .vendor.bailing_moe_v2 import text_position_ids

    ids = tokenizer(
        build_prompt(caption, tokenizer.eos_token), add_special_tokens=False,
    ).input_ids
    start, patch, end = tokenizer.convert_tokens_to_ids([IMAGE_START, IMAGE_PATCH, IMAGE_END])
    tail = [start] + [patch] * NUM_QUERY_TOKENS + [end]
    n_text = len(ids) - len(tail)
    if n_text < 1 or ids[n_text:] != tail or patch in ids[:n_text]:
        raise ValueError(
            f"tokenizer did not keep {IMAGE_START}/{IMAGE_PATCH}/{IMAGE_END} as single tokens "
            f"for caption {caption[:50]!r}",
        )

    device, dtype = _param_device_dtype(llm)
    input_ids = torch.tensor([ids], device=device)
    query_mask = input_ids == patch
    embeds = llm.word_embeddings(input_ids)
    embeds = embeds.masked_scatter(
        query_mask.unsqueeze(-1).expand_as(embeds),
        projector.query_tokens.to(device=device, dtype=embeds.dtype),
    )
    attention_mask = torch.ones_like(input_ids)
    layers = projector.selected_layers
    final, captured = llm(
        embeds, attention_mask=attention_mask,
        position_ids=text_position_ids(attention_mask, query_grid=QUERY_GRID),
        capture_layers=layers, image_mask=query_mask,
    )

    p_device, p_dtype = _param_device_dtype(projector)
    direct_in = torch.cat([captured[i][:, :n_text] for i in layers], dim=-1)
    direct = projector.proj_directvlm(direct_in.to(p_device, p_dtype))

    query = final[query_mask].view(1, NUM_QUERY_TOKENS, -1)
    query = projector.proj_in(query.to(p_device, p_dtype))
    c_device, c_dtype = _param_device_dtype(connector)
    query = run_connector(connector, query.to(c_device, c_dtype))
    query = projector.proj_out(query.to(p_device, p_dtype))
    return query[0], direct[0]
