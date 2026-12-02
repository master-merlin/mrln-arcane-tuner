"""The Ming-Image loader manifest loads all six components from the hub cache, offline.

A tiny fake of the checkpoint (same folder layout, same classes, tiny widths) is written into an
empty hub cache at the pinned revision; the suite runs with ``HF_HUB_OFFLINE=1`` (``conftest.py``),
so a resolve that tried the network would fail here.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
import torch
import yaml

from app.engine.core.definitions import ModelDefinition
from tests.engine.families.ming_image._fixtures import (
    TINY_CONNECTOR,
    projector_state,
    reference_connector,
    reference_llm,
    tiny_tokenizer,
    write_mllm_dir,
    write_mlp_dir,
)

SHA = "0d203f806e99f4979d26ea3d19f60a7bd4f2292b"
DEFINITION = (
    Path(__file__).resolve().parents[4]
    / "app" / "engine" / "models" / "families" / "ming_image" / "definitions" / "design_0_2.yaml"
)
TINY_DIT = {
    "dim": 32, "n_layers": 2, "n_refiner_layers": 1, "n_heads": 2, "n_kv_heads": 2,
    "cap_feat_dim": 24, "axes_dims": [4, 6, 6], "axes_lens": [64, 32, 32], "in_channels": 16,
    "alignment_padding_mode": "zero_masked", "multi_frame_output": False,
}
TINY_VAE = {
    "base_dim": 8, "z_dim": 16, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 1, "attn_scales": [],
    "temperal_downsample": [False, True, True], "dropout": 0.0, "input_channels": 4,
    "latents_mean": None, "latents_std": None,
}


def _write_vae(path: Path):
    from diffusers import AutoencoderKLQwenImage

    torch.manual_seed(0)
    vae = AutoencoderKLQwenImage(**TINY_VAE)
    vae.save_pretrained(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config.update({"scaling_factor": 8.0064, "shift_factor": 0.0})
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _write_fake_checkpoint(snapshot: Path) -> None:
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer

    mllm = write_mllm_dir(snapshot / "mllm", reference_llm().state_dict())
    tiny_tokenizer().save_pretrained(mllm)
    reference_connector().save_pretrained(snapshot / "connector")
    write_mlp_dir(snapshot / "mlp", projector_state())
    _write_vae(snapshot / "vae")
    torch.manual_seed(0)
    DiffusionTransformer(**TINY_DIT).save_pretrained(snapshot / "transformer")
    (snapshot / "scheduler").mkdir()
    (snapshot / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({
            "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000,
            "use_dynamic_shifting": False, "shift": 6.0,
        }),
        encoding="utf-8",
    )


@pytest.fixture
def cached_checkpoint(empty_hub_cache, monkeypatch):
    from app.core.schemas.model_overrides import ModelSourceType
    from app.engine.utils.model_override_manager import ModelOverrideManager

    # The app's offline mode (Server -> Models: offline / skip update): resolve from the cache only.
    monkeypatch.setattr(
        ModelOverrideManager, "resolve_effective_source",
        staticmethod(lambda _id: (ModelSourceType.HF_HUB, None, True)),
    )
    repo = empty_hub_cache / "models--inclusionAI--Ming-Image-0.2-Design"
    snapshot = repo / "snapshots" / SHA
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(SHA, encoding="utf-8")
    _write_fake_checkpoint(snapshot)
    return snapshot


def _definition() -> ModelDefinition:
    return ModelDefinition(**yaml.safe_load(DEFINITION.read_text(encoding="utf-8")))


def _load(definition):
    from app.engine.models.families.ming_image.loader import MingImageLoader

    loader = MingImageLoader(torch.device("cpu"))
    return asyncio.run(loader.load(definition, torch_dtype=torch.float32, initial_device="cpu"))


def test_loader_resolves_every_component_offline(cached_checkpoint):
    from transformers import PreTrainedTokenizerFast, Qwen2Model

    from app.engine.models.families.ming_image.encoder import MingCaptionProjector
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer
    from app.engine.models.families.ming_image.vendor.bailing_moe_v2 import BailingMoeV2Encoder

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    components = _load(_definition())
    assert set(components) == {
        "tokenizer", "text_encoder", "connector", "caption_projector", "vae", "unet",
    }
    assert type(components["tokenizer"]) is PreTrainedTokenizerFast
    assert isinstance(components["text_encoder"], BailingMoeV2Encoder)
    assert type(components["connector"]) is Qwen2Model
    assert isinstance(components["caption_projector"], MingCaptionProjector)
    assert type(components["vae"]).__name__ == "AutoencoderKLQwenImage"
    assert isinstance(components["unet"], DiffusionTransformer)
    # The weights are the fixture's, not a fresh init.
    expected = reference_llm().state_dict()["layers.1.mlp.image_gate.weight"]
    assert torch.equal(components["text_encoder"].state_dict()["layers.1.mlp.image_gate.weight"], expected)


def test_connector_and_vae_load_with_zero_missing_and_unexpected_keys(cached_checkpoint):
    from diffusers import AutoencoderKLQwenImage
    from transformers import Qwen2Model

    connector, info = Qwen2Model.from_pretrained(
        cached_checkpoint / "connector", output_loading_info=True, torch_dtype=torch.float32,
    )
    assert info["missing_keys"] == set() or info["missing_keys"] == []
    assert not info["unexpected_keys"]
    assert connector.config.hidden_size == TINY_CONNECTOR["hidden_size"]
    assert json.loads((cached_checkpoint / "connector" / "config.json").read_text())[
        "architectures"
    ] == ["Qwen2ForCausalLM"]
    expected = reference_connector().model.state_dict()
    for key, value in connector.state_dict().items():
        assert torch.equal(value, expected[key]), key

    vae, info = AutoencoderKLQwenImage.from_pretrained(
        cached_checkpoint / "vae", output_loading_info=True, torch_dtype=torch.float32,
    )
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []
    assert vae.encoder.conv_in.in_channels == 4
    assert vae.decoder.conv_out.out_channels == 4
