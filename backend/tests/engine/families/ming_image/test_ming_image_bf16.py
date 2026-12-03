"""Ming-Image runs in bfloat16 end to end: the checkpoint loads in bf16, and every tensor the
family builds itself (attention masks, position tables, CFG zeros, times) must follow the
modules' dtype. Tiny parts on the CPU; the parity tests cover the float32 numbers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from app.engine.models.families.ming_image import encoder as enc
from app.engine.models.families.ming_image.driver import MingConditioning, MingImageDriver
from app.engine.models.families.ming_image.sampler import MingImageSampler
from tests.engine.families.ming_image._fixtures import (
    TINY_CONNECTOR,
    TINY_DIT,
    TINY_MLP,
    encoder_parts,
    ming_definition,
    tiny_dit,
    tiny_tokenizer,
)

BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def cuda_sdpa_dtype_rule(monkeypatch):
    """The CPU kernel accepts a float mask of another dtype than the query; the CUDA kernel
    refuses it ("invalid dtype for bias - should match query's dtype"). Every SDPA call here
    (connector, LLM port, DiT) is held to the CUDA rule."""
    real = torch.nn.functional.scaled_dot_product_attention
    calls: list[torch.dtype] = []

    def strict(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is not None and attn_mask.dtype != torch.bool and attn_mask.dtype != query.dtype:
            raise RuntimeError(
                f"invalid dtype for bias - should match query's dtype ({attn_mask.dtype} vs {query.dtype})",
            )
        calls.append(query.dtype)
        return real(query, key, value, attn_mask, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", strict)
    return calls


@pytest.fixture(scope="module")
def bf16_parts(tmp_path_factory):
    llm, connector, projector = encoder_parts(tmp_path_factory.mktemp("ming-bf16"))
    return llm.to(BF16), connector.to(BF16), projector.to(BF16)


def test_the_connector_runs_in_bf16(bf16_parts, cuda_sdpa_dtype_rule):
    _, connector, _ = bf16_parts
    hidden = torch.randn(1, 256, TINY_CONNECTOR["hidden_size"]).to(BF16)
    with torch.no_grad():
        out = enc.run_connector(connector, hidden)
    assert out.dtype == BF16 and bool(torch.isfinite(out.float()).all())
    assert cuda_sdpa_dtype_rule  # the connector's attention went through the checked kernel


def test_a_caption_encodes_in_bf16(bf16_parts):
    llm, connector, projector = bf16_parts
    with torch.no_grad():
        query, direct = enc.encode_caption(
            "a red poster", tokenizer=tiny_tokenizer(), llm=llm, connector=connector, projector=projector,
        )
    assert query.shape == (256, TINY_MLP["diffusion_c_input_dim"])
    assert direct.shape[1] == TINY_MLP["diffusion_inner_dim"]
    assert query.dtype == direct.dtype == BF16
    assert bool(torch.isfinite(query.float()).all()) and bool(torch.isfinite(direct.float()).all())


def _streams(dtype):
    g = torch.Generator().manual_seed(3)
    return (torch.randn(20, TINY_DIT["cap_feat_dim"], generator=g).to(dtype),
            torch.randn(6, TINY_DIT["dim"], generator=g).to(dtype))


def test_the_dit_forward_runs_in_bf16():
    driver = MingImageDriver(ming_definition(), torch.device("cpu"))
    driver.assign_components({"unet": tiny_dit(dtype=BF16)})
    query, direct = _streams(BF16)
    cond = MingConditioning(query=[query, query], direct=[direct, direct])
    with torch.no_grad():
        out = driver.forward_pass(
            torch.randn(2, 16, 8, 8).to(BF16), torch.tensor([500.0, 100.0]), cond, {},
        )
    assert out.shape == (2, 16, 8, 8) and bool(torch.isfinite(out.float()).all())


@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_the_sampler_denoises_with_a_bf16_dit(guidance):
    """Two steps through the product sampler (CFG on and off): fp32 trajectory, bf16 DiT."""
    dit = tiny_dit(dtype=BF16)
    driver = MingImageDriver(ming_definition(), torch.device("cpu"))
    driver.assign_components({"unet": dit})
    query, direct = _streams(torch.float32)

    def encode_text(captions, dtype, batch=None):
        return MingConditioning(query=[query.to(dtype)], direct=[direct.to(dtype)])

    pipeline = SimpleNamespace(
        definition=ming_definition(), config={"sampling_min_free_vram_fraction": 0},
        device=torch.device("cpu"), model=dit, vae=None, driver=driver, encode_text=encode_text,
        components={"unet": dit}, _get_primary_model=lambda: dit,
    )
    sampler = MingImageSampler(pipeline)
    with torch.no_grad():
        latents = sampler.denoise(torch.randn(1, 16, 8, 8), sampler.encode_prompt("p"), 2, guidance, 0)
    assert latents.dtype == torch.float32 and bool(torch.isfinite(latents).all())
