"""Both Ming-Image caption streams equal the pinned reference condition path numerically.

Product side: ``encoder.encode_caption`` with the LLM port, a stock ``Qwen2Model`` connector and
``MingCaptionProjector``. Reference side: the verbatim ``get_condition_embeds_for_image_gen`` of
``inclusionAI/Ming-Image`` @ ``041945f5`` (``vendor/reference/reference_encode.py``) over the reference
``BailingMoeV2ForCausalLM`` and a ``Qwen2ForCausalLM`` connector. Same seeded tiny weights, float32,
CPU. Never skipped.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.engine.families.ming_image._fixtures import (
    TINY_CONNECTOR,
    TINY_LLM,
    TINY_MLP,
    projector_state,
    reference_connector,
    reference_llm,
    tiny_tokenizer,
    write_mllm_dir,
    write_mlp_dir,
)

ATOL = RTOL = 1e-5
CAPTIONS = ["a cat", "a red poster with the word SALE"]


def _encoder():
    from app.engine.models.families.ming_image import encoder

    return encoder


def _reference_side():
    from diffusers.models.normalization import RMSNorm

    from tests.engine.families.ming_image.vendor.reference.modeling_bailing_moe_v2 import (
        BailingMoeV2ForCausalLM,
    )
    from tests.engine.families.ming_image.vendor.reference.reference_encode import (
        ReferenceConditioner,
    )

    base = reference_llm()
    lm = BailingMoeV2ForCausalLM(base.config).eval()
    lm.model.load_state_dict(base.state_dict())
    state = projector_state()
    llm_h, conn_h = TINY_LLM["hidden_size"], TINY_CONNECTOR["hidden_size"]
    proj_in = nn.Linear(llm_h, conn_h)
    proj_in.load_state_dict({"weight": state["proj_in.weight"], "bias": state["proj_in.bias"]})
    proj_out = nn.Linear(conn_h, TINY_MLP["diffusion_c_input_dim"])
    proj_out.load_state_dict({"weight": state["proj_out.weight"], "bias": state["proj_out.bias"]})
    direct_in = llm_h * len(TINY_MLP["selected_hidden_states_layers"])
    proj_directvlm = nn.Sequential(
        RMSNorm(direct_in, eps=1e-5), nn.Linear(direct_in, TINY_MLP["diffusion_inner_dim"], bias=True),
    )
    proj_directvlm.load_state_dict({
        "0.weight": state["proj_directvlm.0.weight"],
        "1.weight": state["proj_directvlm.1.weight"],
        "1.bias": state["proj_directvlm.1.bias"],
    })
    query = nn.ParameterDict({"16x16": nn.Parameter(state["query_tokens_dict.16x16"].clone())})
    connector = reference_connector()
    conditioner = ReferenceConditioner(
        config=SimpleNamespace(llm_config=base.config), model=lm, connector=connector,
        proj_in=proj_in, proj_out=proj_out, proj_directvlm=proj_directvlm,
        query_tokens_dict=query, metax_config=TINY_MLP,
    ).eval()
    return conditioner, connector


def _product_side(tmp_path, connector_lm):
    from transformers import Qwen2Model

    from app.engine.models.families.ming_image.vendor.bailing_moe_v2 import BailingMoeV2Encoder

    llm = BailingMoeV2Encoder.from_pretrained(
        write_mllm_dir(tmp_path / "mllm", reference_llm().state_dict()), torch_dtype=torch.float32,
    )
    connector = Qwen2Model(connector_lm.config).eval()
    connector.load_state_dict(connector_lm.model.state_dict())
    projector = _encoder().MingCaptionProjector.from_pretrained(
        write_mlp_dir(tmp_path / "mlp", projector_state()), torch_dtype=torch.float32,
    )
    return llm, connector, projector


def _record_embeds(module, sink):
    def hook(_m, args, kwargs):
        sink.append((kwargs.get("inputs_embeds") if "inputs_embeds" in kwargs else args[0]).clone())

    return module.register_forward_pre_hook(hook, with_kwargs=True)


@pytest.mark.parametrize("caption", CAPTIONS)
def test_caption_streams_match_the_pinned_reference(tmp_path, caption):
    enc = _encoder()
    tokenizer = tiny_tokenizer()
    reference, connector_lm = _reference_side()
    llm, connector, projector = _product_side(tmp_path, connector_lm)

    text = enc.build_prompt(caption, tokenizer.eos_token)
    text_only = text[: text.index("<image>")]
    ids = tokenizer(text_only, return_tensors="pt", add_special_tokens=False).input_ids
    ref_embeds: list[torch.Tensor] = []
    port_embeds: list[torch.Tensor] = []
    h1 = _record_embeds(reference.model.model, ref_embeds)
    h2 = _record_embeds(llm, port_embeds)
    try:
        with torch.no_grad():
            ref_query, ref_direct = reference.get_condition_embeds_for_image_gen(
                input_ids=ids, attention_mask=torch.ones_like(ids), image_embeds=None,
                position_ids=None, use_cache=False, image_grid_thw=None, llm_hidden_states=None,
            )
            query, direct = enc.encode_caption(
                caption, tokenizer=tokenizer, llm=llm, connector=connector, projector=projector,
            )
    finally:
        h1.remove()
        h2.remove()

    assert len(ref_embeds) == len(port_embeds) == 1
    assert torch.equal(port_embeds[0], ref_embeds[0])
    assert query.shape == (256, TINY_MLP["diffusion_c_input_dim"])
    assert direct.shape == (ids.shape[1], TINY_MLP["diffusion_inner_dim"])
    torch.testing.assert_close(query, ref_query[0], atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(direct, ref_direct[0], atol=ATOL, rtol=RTOL)
