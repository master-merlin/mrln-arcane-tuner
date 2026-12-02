"""The Ming-Image LLM port and its position ids equal the pinned reference numerically.

The reference is a test-only copy of ``inclusionAI/Ming-Image`` @ ``041945f5``
(``vendor/reference/``; its README lists the only changed lines, all imports). Both sides run the
same seeded tiny weights in float32 on CPU. These tests never skip: a missing reference is a failure.
"""

from __future__ import annotations

import pytest
import torch

from tests.engine.families.ming_image._fixtures import TINY_LLM, reference_llm, write_mllm_dir

ATOL = RTOL = 1e-5
QUERY_GRID = (1, 2, 512)  # the reference's image_grid_thw row for the one 16x16 query scale
N_QUERY = 256


def _port():
    from app.engine.models.families.ming_image.vendor import bailing_moe_v2

    return bailing_moe_v2


def _reference_module():
    from tests.engine.families.ming_image.vendor.reference import modeling_bailing_moe_v2

    return modeling_bailing_moe_v2


def test_reference_copy_imports():
    model = reference_llm()
    assert type(model).__name__ == "BailingMoeV2Model"
    assert model.rotary_emb.rope_type == "video_rope"
    assert len(model.layers) == TINY_LLM["num_hidden_layers"]
    assert type(model.layers[0].mlp).__name__ == "BailingMoeV2MLP"
    moe = model.layers[1].mlp
    assert type(moe).__name__ == "BailingMoeV2SparseMoeBlock"
    assert moe.router_type == "MultiRouter"
    # Distinct text and image gates, so routing through the wrong one shows.
    assert not torch.equal(moe.gate.weight, moe.image_gate.weight)


def _llm_batch(seed: int = 3):
    """Two right-padded rows (valid lengths 9 and 6), seeded embeddings and text ids."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 50, (2, 9), generator=g)
    mask = torch.ones(2, 9, dtype=torch.long)
    mask[1, 6:] = 0
    embeds = torch.randn(2, 9, TINY_LLM["hidden_size"], generator=g)
    image_mask = torch.zeros(2, 9, dtype=torch.bool)
    image_mask[0, 3:7] = True  # some rows route through the image gate
    image_mask[1, 2:4] = True
    return ids, mask, embeds, image_mask


def _load_port(tmp_path, ref):
    mllm = write_mllm_dir(tmp_path / "mllm", ref.state_dict())
    return _port().BailingMoeV2Encoder.from_pretrained(mllm, torch_dtype=torch.float32).eval()


def _reference_states(ref, ids, mask, embeds, image_mask):
    with torch.no_grad():
        out = ref(
            input_ids=ids, attention_mask=mask, inputs_embeds=embeds, image_mask=image_mask,
            output_hidden_states=True, use_cache=False, return_dict=True,
        )
    # The positions the reference itself used (text-only rows: no grid metadata).
    positions, _ = _reference_module().get_t_scale_rope_index(
        ref.config, ids, None, None, mask, scale_factor=2.0,
    )
    return out, positions


def _assert_valid_close(a, b, mask, what):
    valid = mask.bool()
    torch.testing.assert_close(a[valid], b[valid], atol=ATOL, rtol=RTOL, msg=what)


def test_llm_matches_the_pinned_reference(tmp_path):
    ref = reference_llm()
    port = _load_port(tmp_path, ref)
    ids, mask, embeds, image_mask = _llm_batch()
    out, positions = _reference_states(ref, ids, mask, embeds, image_mask)

    with torch.no_grad():
        final, captured = port(
            embeds, attention_mask=mask, position_ids=positions,
            capture_layers=(1, 2, 3), image_mask=image_mask,
        )
    _assert_valid_close(final, out.last_hidden_state, mask, "final state")
    for layer in (1, 2, 3):
        _assert_valid_close(captured[layer], out.hidden_states[layer], mask, f"layer {layer}")


def test_text_gate_for_query_slots_breaks_parity(tmp_path):
    """Routing the image-masked rows through the text gate must not match the reference."""
    ref = reference_llm()
    port = _load_port(tmp_path, ref)
    ids, mask, embeds, image_mask = _llm_batch()
    out, positions = _reference_states(ref, ids, mask, embeds, image_mask)
    with torch.no_grad():
        final, _ = port(
            embeds, attention_mask=mask, position_ids=positions,
            capture_layers=(), image_mask=None,
        )
    valid = mask.bool()
    assert not torch.allclose(final[valid], out.last_hidden_state[valid], atol=ATOL, rtol=RTOL)


def _query_prompt_ids(text_lens: list[int], seed: int = 5):
    """Rows of text ids, then ``<image>``, 256 ``<imagePatch>``, ``</image>``; right-padded."""
    g = torch.Generator().manual_seed(seed)
    tail = (
        [TINY_LLM["image_start_token"]]
        + [TINY_LLM["image_patch_token"]] * N_QUERY
        + [TINY_LLM["image_end_token"]]
    )
    rows = [torch.randint(1, 50, (n,), generator=g).tolist() + tail for n in text_lens]
    width = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return ids, mask


def test_position_ids_match_the_pinned_reference():
    ref = reference_llm()
    ids, mask = _query_prompt_ids([5, 3])
    grid = torch.tensor([QUERY_GRID, QUERY_GRID])
    expected, _ = _reference_module().get_t_scale_rope_index(
        ref.config, ids, grid, None, mask, scale_factor=2.0,
    )
    got = _port().text_position_ids(mask, query_grid=QUERY_GRID)
    assert got.dtype == expected.dtype
    assert torch.equal(got, expected)


def test_position_ids_refuse_a_row_too_short_for_the_query_block():
    mask = torch.ones(1, 10, dtype=torch.long)
    with pytest.raises(ValueError, match="query"):
        _port().text_position_ids(mask, query_grid=QUERY_GRID)
