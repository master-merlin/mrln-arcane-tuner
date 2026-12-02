"""The ``ming-image-0.2-design`` definition: its declared values and the distillation it offers."""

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
REPO = "huggingface:inclusionAI/Ming-Image-0.2-Design@0d203f806e99f4979d26ea3d19f60a7bd4f2292b"


@pytest.fixture(scope="module")
def definition() -> ModelDefinition:
    return ModelDefinition(**yaml.safe_load(DEFINITION.read_text(encoding="utf-8")))


def test_ming_image_definition_defaults(definition):
    assert definition.id == "ming-image-0.2-design"
    assert definition.family == "ming_image"
    assert definition.components["repo"].path == REPO
    d = definition.defaults
    assert (d["resolution"], d["num_inference_steps"], d["guidance_scale"], d["is_distilled"]) == (
        1024, 12, 1.0, True,
    )
    assert definition.model_size_mb == {"transformer": 11740, "text_encoder": 33473, "vae": 242}
    assert set(definition.detected_precision.values()) == {"torch.bfloat16"}
    arch = definition.architecture_params
    assert arch["vae.input_channels"] == 4
    assert arch["vae.latent_sampling"] == "mode"
    assert arch["vae_scaling_factor"] == 8.0064
    assert arch["scheduler.shift"] == 6.0
    # The checkpoint's static shift, as the reference executes it (test_ming_image_sampler.py).
    assert arch["scheduler.use_dynamic_shifting"] is False
    assert arch["in_channels"] == 16
    assert arch["transformer.alignment_padding_mode"] == "zero_masked"
    assert arch["te.selected_hidden_states_layers"] == [5, 12, 20]
    assert not definition.enrich_pinned_keys
    assert definition.block_topology == [
        {"name": "layers", "attr_path": "layers", "count": 30, "approx_vram_mb": 340},
    ]


def test_every_lora_target_is_a_linear_of_the_config_built_dit(definition):
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer

    targets = definition.lora_targetable_modules
    assert len(targets) == 238
    assert len(set(targets)) == 238
    arch = definition.architecture_params
    with torch.device("meta"):
        dit = DiffusionTransformer(
            in_channels=arch["transformer.in_channels"], dim=arch["transformer.dim"],
            n_layers=arch["transformer.n_layers"], n_refiner_layers=arch["transformer.n_refiner_layers"],
            n_heads=arch["transformer.n_heads"], n_kv_heads=arch["transformer.n_kv_heads"],
            cap_feat_dim=arch["transformer.cap_feat_dim"], axes_dims=arch["transformer.axes_dims"],
            axes_lens=arch["transformer.axes_lens"],
            alignment_padding_mode=arch["transformer.alignment_padding_mode"],
            multi_frame_output=arch["transformer.multi_frame_output"],
        )
    modules = dict(dit.named_modules())
    for target in targets:
        assert isinstance(modules.get(target), torch.nn.Linear), target


def test_ming_image_distillation_offers_none_only(definition):
    assert definition.distillation is not None
    assert definition.distillation.step is True
    assert definition.distillation.guidance is False
    assert definition.distillation.training_adapter is None
    assert definition.distillation.allowed_handlings() == ["none"]
    assert definition.distillation.default_handling == "none"
