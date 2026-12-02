"""The Ming-Image driver: DiT time input, stream order, target, LoRA targets and save layout."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from app.engine.core.definitions import ModelDefinition

DEFINITION = (
    Path(__file__).resolve().parents[4]
    / "app" / "engine" / "models" / "families" / "ming_image" / "definitions" / "design_0_2.yaml"
)
# The one tiny DiT fixture (head 16 = sum(axes_dims)).
TINY_DIT = {
    "dim": 32, "n_layers": 2, "n_refiner_layers": 1, "n_heads": 2, "n_kv_heads": 2,
    "cap_feat_dim": 24, "axes_dims": [4, 6, 6], "axes_lens": [64, 32, 32], "in_channels": 16,
    "alignment_padding_mode": "zero_masked", "multi_frame_output": False,
}


def _definition() -> ModelDefinition:
    return ModelDefinition(**yaml.safe_load(DEFINITION.read_text(encoding="utf-8")))


def _driver(model=None):
    from app.engine.models.families.ming_image.driver import MingImageDriver

    drv = MingImageDriver(_definition(), torch.device("cpu"))
    drv.assign_components({
        "unet": model, "vae": None, "tokenizer": object(), "text_encoder": torch.nn.Linear(1, 1),
        "connector": torch.nn.Linear(1, 1), "caption_projector": torch.nn.Linear(1, 1),
    })
    return drv


def _tiny_dit(seed=0):
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer

    torch.manual_seed(seed)
    model = DiffusionTransformer(**TINY_DIT).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


def _conditioning(batch=2, n_query=5, n_direct=(7, 4)):
    from app.engine.models.families.ming_image.driver import MingConditioning

    g = torch.Generator().manual_seed(4)
    return MingConditioning(
        query=[torch.randn(n_query, TINY_DIT["cap_feat_dim"], generator=g) for _ in range(batch)],
        direct=[torch.randn(n, TINY_DIT["dim"], generator=g) for n in n_direct[:batch]],
    )


class _TimeSpy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_t = None

    def forward(self, x, t, cap_feats, cap_feats_2=None, return_dict=True):
        self.seen_t = t.detach().clone()
        return ([xi for xi in x],)


def test_dit_time_input_is_exact():
    spy = _TimeSpy()
    drv = _driver(spy)
    noisy = torch.zeros(2, 16, 4, 4)
    out = drv.forward_pass(noisy, torch.tensor([500.0, 250.0]), _conditioning(), {})
    assert spy.seen_t.tolist() == [0.5, 0.75]
    assert out.shape == (2, 16, 4, 4)


def test_forward_passes_query_first_and_direct_second():
    from app.engine.models.families.ming_image.driver import MingConditioning

    drv = _driver(_tiny_dit())
    noisy = torch.randn(2, 16, 8, 8)
    cond = _conditioning()
    with torch.no_grad():
        out = drv.forward_pass(noisy, torch.tensor([500.0, 100.0]), cond, {})
    assert out.shape == (2, 16, 8, 8)
    swapped = MingConditioning(query=cond.direct, direct=cond.query)
    with torch.no_grad(), pytest.raises(RuntimeError):
        drv.forward_pass(noisy, torch.tensor([500.0, 100.0]), swapped, {})


def test_target_is_latents_minus_noise():
    drv = _driver()
    latents, noise = torch.full((1, 16, 2, 2), 3.0), torch.full((1, 16, 2, 2), 1.0)
    assert torch.equal(drv.compute_target(latents, noise, torch.tensor([10.0])), latents - noise)


def test_driver_reports_three_encoder_parts_and_releases_them():
    drv = _driver()
    assert set(drv.get_text_encoders()) == {"text_encoder", "connector", "caption_projector"}
    drv.release_text_encoders()
    assert drv.get_text_encoders() == {}
    assert drv.tokenizer is None


def test_driver_lora_targets_and_topology_come_from_the_definition():
    drv = _driver(_tiny_dit())
    assert drv.get_lora_targets() == _definition().lora_targetable_modules
    assert drv.get_block_topology() == [
        {"name": "layers", "attr_path": "layers", "count": TINY_DIT["n_layers"], "approx_vram_mb": 340},
    ]


def test_te_cache_tag_names_the_query_count_and_layers():
    assert _driver().te_cache_tag() == "ming-q256-L5-12-20"


def test_saved_lora_uses_the_comfy_key_layout(tmp_path):
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open

    model = _tiny_dit()
    targets = [t for t in _definition().lora_targetable_modules if t.startswith(("layers.0.", "layers.1.", "noise_refiner.0.", "context_refiner.0."))]
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=4, target_modules=targets))
    drv = _driver(peft_model)
    path = tmp_path / "lora.safetensors"
    drv.get_saver().save({"unet": peft_model, "config": {}}, path)
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        metadata = f.metadata()
    assert "diffusion_model.layers.0.attention.to_k.lora_A.weight" in keys
    assert "diffusion_model.context_refiner.0.feed_forward.w2.lora_B.weight" in keys
    assert all(k.startswith("diffusion_model.") for k in keys)
    assert len(keys) == 2 * len(targets)
    assert metadata["modelspec.architecture"] == "ming_image"
