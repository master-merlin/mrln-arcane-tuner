"""The prefill-only BailingMoeV2 port (``ming_image/vendor/bailing_moe_v2.py``) on tiny weights.

Numerical equality with the pinned reference is ``test_ming_image_reference_parity.py``; this file
holds the port's own contracts: strict loading of only the LLM keys, the captured-layer numbering,
causality, and the grouped top-k router.
"""

from __future__ import annotations

import pytest
import torch

from tests.engine.families.ming_image._fixtures import TINY_LLM, reference_llm, write_mllm_dir


def _port():
    from app.engine.models.families.ming_image.vendor import bailing_moe_v2

    return bailing_moe_v2


def _load(tmp_path):
    ref = reference_llm()
    mllm = write_mllm_dir(tmp_path / "mllm", ref.state_dict())
    return ref, _port().BailingMoeV2Encoder.from_pretrained(mllm, torch_dtype=torch.float32).eval()


def _positions(batch: int, length: int) -> torch.Tensor:
    return torch.arange(length).view(1, 1, -1).expand(3, batch, -1).clone()


def test_llm_loads_with_zero_missing_and_unexpected_keys(tmp_path):
    ref, port = _load(tmp_path)
    expected = {k for k in ref.state_dict() if ".audio_gate." not in k}
    loaded = port.state_dict()
    assert set(loaded) == expected
    for key in expected:
        assert torch.equal(loaded[key], ref.state_dict()[key]), key
    # The decoys (value 7.0) and lm_head never reach the module.
    assert not any(k.startswith(("vision", "linear_proj", "lm_head")) for k in loaded)
    assert not any(torch.all(v == 7.0) for v in loaded.values())


def test_llm_load_refuses_a_missing_llm_key(tmp_path):
    ref = reference_llm()
    state = dict(ref.state_dict())
    state.pop("layers.2.attention.dense.weight")
    mllm = write_mllm_dir(tmp_path / "mllm", state)
    with pytest.raises(RuntimeError, match="layers.2.attention.dense.weight"):
        _port().BailingMoeV2Encoder.from_pretrained(mllm, torch_dtype=torch.float32)


def test_capture_returns_the_requested_layers(tmp_path):
    _, port = _load(tmp_path)
    embeds = torch.randn(2, 7, TINY_LLM["hidden_size"])
    mask = torch.ones(2, 7, dtype=torch.long)
    with torch.no_grad():
        final, captured = port(
            embeds, attention_mask=mask, position_ids=_positions(2, 7), capture_layers=(1, 2, 3),
        )
    assert set(captured) == {1, 2, 3}
    for state in captured.values():
        assert state.shape == (2, 7, TINY_LLM["hidden_size"])
    assert torch.equal(captured[3], final)


def test_llm_is_causal(tmp_path):
    _, port = _load(tmp_path)
    embeds = torch.randn(1, 6, TINY_LLM["hidden_size"])
    changed = embeds.clone()
    changed[0, -1] += 3.0
    mask = torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        _, a = port(embeds, attention_mask=mask, position_ids=_positions(1, 6), capture_layers=(1, 2, 3))
        _, b = port(changed, attention_mask=mask, position_ids=_positions(1, 6), capture_layers=(1, 2, 3))
    for layer in (1, 2, 3):
        assert torch.equal(a[layer][:, :-1], b[layer][:, :-1]), layer
        assert not torch.equal(a[layer][:, -1], b[layer][:, -1]), layer


def test_router_keeps_top_k_of_kept_groups():
    config = _port().BailingMoeV2Config.from_llm_config(TINY_LLM)
    gate = _port().BailingMoeV2Gate(config)
    with torch.no_grad():
        gate.weight.copy_(torch.randn(gate.weight.shape, generator=torch.Generator().manual_seed(1)))
        gate.expert_bias.zero_()
    hidden = torch.randn(5, TINY_LLM["hidden_size"], generator=torch.Generator().manual_seed(2))
    topk_idx, topk_weight = gate(hidden)
    assert topk_idx.shape == (5, 2)
    scores = torch.sigmoid(hidden.float() @ gate.weight.float().T)
    group_size = TINY_LLM["num_experts"] // TINY_LLM["n_group"]
    for row in range(5):
        groups = scores[row].view(TINY_LLM["n_group"], group_size)
        kept = int(groups.topk(2, dim=-1).values.sum(-1).argmax())
        assert {int(i) // group_size for i in topk_idx[row]} == {kept}
        assert len(set(topk_idx[row].tolist())) == 2
        expected = scores[row, topk_idx[row]]
        expected = expected / expected.sum() * TINY_LLM["routed_scaling_factor"]
        torch.testing.assert_close(topk_weight[row], expected)


def test_config_refuses_a_rotary_width_the_fixed_sections_do_not_cover():
    bad = {**TINY_LLM, "partial_rotary_factor": 1.0}
    with pytest.raises(ValueError, match="rotary"):
        _port().BailingMoeV2Config.from_llm_config(bad)
