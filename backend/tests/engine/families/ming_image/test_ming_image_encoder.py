"""Ming-Image caption encoding (``ming_image/encoder.py``): prompt, projector, stream shapes."""

from __future__ import annotations

import pytest
import torch

from app.engine.models.families.ming_image import encoder as enc
from tests.engine.families.ming_image._fixtures import (
    TINY_CONNECTOR,
    TINY_LLM,
    TINY_MLP,
    encoder_parts,
    projector_state,
    tiny_tokenizer,
    write_mlp_dir,
)


def test_build_prompt_is_exact():
    assert enc.NUM_QUERY_TOKENS == 256
    assert enc.SYSTEM_PROMPT == "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
    assert enc.build_prompt("a cat", "<e>") == (
        enc.SYSTEM_PROMPT
        + "<e><role>HUMAN</role>a cat<e><role>ASSISTANT</role><image>"
        + "<imagePatch>" * 256
        + "</image>"
    )


def test_projector_loads_with_zero_missing_and_unexpected_keys(tmp_path):
    state = projector_state()
    projector = enc.MingCaptionProjector.from_pretrained(
        write_mlp_dir(tmp_path / "mlp", state), torch_dtype=torch.float32,
    )
    loaded = projector.state_dict()
    assert set(loaded) == set(state)
    for key, value in state.items():
        assert torch.equal(loaded[key], value), key


def test_projector_refuses_a_missing_key(tmp_path):
    state = projector_state()
    state.pop("proj_out.bias")
    with pytest.raises(RuntimeError, match="proj_out.bias"):
        enc.MingCaptionProjector.from_pretrained(
            write_mlp_dir(tmp_path / "mlp", state), torch_dtype=torch.float32,
        )


def test_streams_have_the_declared_shapes(tmp_path):
    llm, connector, projector = encoder_parts(tmp_path)
    tokenizer = tiny_tokenizer()
    with torch.no_grad():
        query, direct = enc.encode_caption(
            "a red poster", tokenizer=tokenizer, llm=llm, connector=connector, projector=projector,
        )
    prompt = enc.build_prompt("a red poster", tokenizer.eos_token)
    n_text = len(tokenizer(prompt[: prompt.index("<image>")], add_special_tokens=False).input_ids)
    assert query.shape == (256, TINY_MLP["diffusion_c_input_dim"])
    assert direct.shape == (n_text, TINY_MLP["diffusion_inner_dim"])


class _SpyLLM(torch.nn.Module):
    """Returns layer ``i``'s states as the constant ``i`` (and ``3`` as the final state)."""

    def __init__(self):
        super().__init__()
        self.word_embeddings = torch.nn.Embedding(TINY_LLM["vocab_size"], TINY_LLM["hidden_size"])

    def forward(self, inputs_embeds, attention_mask, position_ids, capture_layers=(), image_mask=None):
        b, length, h = inputs_embeds.shape
        captured = {i: torch.full((b, length, h), float(i)) for i in capture_layers}
        return torch.full((b, length, h), 3.0), captured


def test_direct_stream_concatenates_layers_in_config_order(tmp_path):
    _, connector, projector = encoder_parts(tmp_path)
    seen: list[torch.Tensor] = []
    projector.proj_directvlm.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))
    with torch.no_grad():
        enc.encode_caption(
            "a cat", tokenizer=tiny_tokenizer(), llm=_SpyLLM(), connector=connector,
            projector=projector,
        )
    row = seen[0][0, 0]
    h = TINY_LLM["hidden_size"]
    assert row.tolist() == [1.0] * h + [2.0] * h + [3.0] * h


def test_connector_runs_bidirectional(tmp_path):
    _, connector, _ = encoder_parts(tmp_path)
    x = torch.randn(1, 256, TINY_CONNECTOR["hidden_size"])
    y = x.clone()
    y[0, -1] += 3.0
    with torch.no_grad():
        a = enc.run_connector(connector, x)
        b = enc.run_connector(connector, y)
    assert not torch.allclose(a[0, 0], b[0, 0])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("text_encoder_norm", True),
        ("connector_norm", True),
        ("use_identity_mlp", False),
        ("img_gen_scales", [4, 8, 16]),
        ("use_vlm_directvlm_condition", False),
        ("use_learnable_token_condition", False),
    ],
)
def test_unsupported_mlp_config_is_refused_by_key(tmp_path, key, value):
    config = {**TINY_MLP, key: value}
    with pytest.raises(ValueError, match=key):
        enc.MingCaptionProjector.from_pretrained(
            write_mlp_dir(tmp_path / "mlp", projector_state(), config), torch_dtype=torch.float32,
        )
