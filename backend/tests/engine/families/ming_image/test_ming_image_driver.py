"""The Ming-Image driver: DiT time input, stream order, target, LoRA targets and save layout."""

from __future__ import annotations

import pytest
import torch

from app.engine.models.families.ming_image.driver import (
    BLOCK_VRAM_MB,
    MingConditioning,
    MingImageDriver,
)
from tests.engine.families.ming_image._fixtures import TINY_DIT, ming_definition, tiny_dit


def _projector(layers=(5, 12, 20)) -> torch.nn.Module:
    """A stand-in caption projector carrying only the layer set the real one reads from mlp/."""
    projector = torch.nn.Linear(1, 1)
    projector.selected_layers = list(layers)
    return projector


def _driver(model=None, projector=None):
    drv = MingImageDriver(ming_definition(), torch.device("cpu"))
    drv.assign_components({
        "unet": model, "vae": None, "tokenizer": object(), "text_encoder": torch.nn.Linear(1, 1),
        "connector": torch.nn.Linear(1, 1), "caption_projector": projector if projector is not None else _projector(),
    })
    return drv


def _conditioning(batch=2, n_query=5, n_direct=(7, 4)):
    g =torch.Generator().manual_seed(4)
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
    drv = _driver(tiny_dit())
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
    drv = _driver(tiny_dit())
    definition = ming_definition()
    assert drv.get_lora_targets() == definition.lora_targetable_modules
    assert drv.get_block_topology() == [
        {"name": "layers", "attr_path": "layers", "count": TINY_DIT["n_layers"],
         "approx_vram_mb": BLOCK_VRAM_MB},
    ]
    assert BLOCK_VRAM_MB == definition.block_topology[0]["approx_vram_mb"]


def test_te_cache_tag_names_the_query_count_and_layers():
    assert _driver().te_cache_tag().startswith("ming-q256-L5-12-20-w")


def test_te_cache_tag_changes_with_the_encoder_weights():
    """Another revision or local checkpoint of any encoder part (same shapes, same layers) must
    not reuse the streams the previous weights cached."""
    keys = ("text_encoder", "connector", "caption_projector")

    def copy_of(drv, changed: str | None = None):
        other = _driver()
        for key in keys:
            getattr(other, key).load_state_dict(getattr(drv, key).state_dict())
        if changed is not None:
            with torch.no_grad():
                getattr(other, changed).weight.add_(0.5)
        return other

    drv = _driver()
    tag = drv.te_cache_tag()
    assert copy_of(drv).te_cache_tag() == tag  # the same weights: the same tag
    for key in keys:
        assert copy_of(drv, changed=key).te_cache_tag() != tag, key


def test_projector_layer_set_must_match_the_definition():
    with pytest.raises(ValueError, match=r"\[5, 12, 20\].*\[1, 2, 3\]"):
        _driver(projector=_projector((1, 2, 3)))


def test_a_vae_with_per_channel_latent_stats_is_refused():
    """The shared encode would normalise per channel; the preview decode is scalar."""
    from diffusers import AutoencoderKLQwenImage

    tiny = {
        "base_dim": 8, "z_dim": 16, "dim_mult": [1, 2], "num_res_blocks": 1, "attn_scales": [],
        "temperal_downsample": [False], "input_channels": 4,
    }
    drv = MingImageDriver(ming_definition(), torch.device("cpu"))
    with_stats = AutoencoderKLQwenImage(**tiny)  # the class's default stats: 16 means and stds
    assert with_stats.config.latents_mean is not None
    with pytest.raises(ValueError, match="latents_mean/latents_std"):
        drv.assign_components({"unet": None, "vae": with_stats})

    drv.assign_components({
        "unet": None, "vae": AutoencoderKLQwenImage(**tiny, latents_mean=None, latents_std=None),
    })


def test_saved_lora_uses_the_comfy_key_layout(tmp_path):
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open

    model = tiny_dit()
    targets = [t for t in ming_definition().lora_targetable_modules if t.startswith(("layers.0.", "layers.1.", "noise_refiner.0.", "context_refiner.0."))]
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
