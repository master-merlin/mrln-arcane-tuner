"""The transformer inventory states the dtype the job's own loader gives each parameter.

The estimator charges each parameter class at a precision: ``kept`` at float32, everything else at
the dtype the loader asks for. That is a reading of diffusers' ``from_pretrained``
(``_keep_in_fp32_modules``, matched by whole name segments, bare parameters too); these tests load a
tiny declaring transformer through ``GenericComponentLoader._load_component``, the call every job
makes, and compare the loaded dtypes and bytes with the inventory and the weights helper.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest
import torch

from app.engine.core.pipeline.loader_base import ComponentSpec, GenericComponentLoader
from app.engine.utils.vram_estimator import _meta_inventory, _primary_weights_mb

MIB = 1024 * 1024
_FAMILIES = Path(__file__).resolve().parents[1] / "app/engine/models/families"
#: Families whose loaders build the transformer by hand (``.to(dtype)`` + ``load_state_dict``).
_HAND_LOADED = ("hidream_o1", "ideogram4", "microsoft_lens")


def _tiny_wan_config() -> dict:
    return {
        "patch_size": [1, 2, 2],
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "in_channels": 4,
        "out_channels": 4,
        "text_dim": 32,
        "freq_dim": 32,
        "ffn_dim": 64,
        "num_layers": 2,
        "rope_max_seq_len": 32,
    }


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    from diffusers import WanTransformer3DModel

    path = tmp_path_factory.mktemp("tiny_wan")
    torch.manual_seed(0)
    WanTransformer3DModel(**_tiny_wan_config()).save_pretrained(str(path))
    spec = ComponentSpec(key="transformer", hf_class="diffusers.WanTransformer3DModel")
    model = GenericComponentLoader._load_component(WanTransformer3DModel, str(path), torch.bfloat16, spec)
    accepted = set(inspect.signature(WanTransformer3DModel.__init__).parameters)
    config = {k: v for k, v in dict(model.config).items() if k in accepted}
    inventory = _meta_inventory(WanTransformer3DModel, json.dumps(config, sort_keys=True, default=str))
    assert inventory is not None
    return model, inventory


def test_from_pretrained_dtypes_match_the_inventory(loaded):
    model, inventory = loaded
    classes = {name: cls for name, _, cls in inventory.params}
    params = dict(model.named_parameters())
    assert set(classes) == set(params)
    assert any(cls == "kept" for cls in classes.values())
    assert classes["scale_shift_table"] == "kept"
    for name, p in params.items():
        want = torch.float32 if classes[name] == "kept" else torch.bfloat16
        assert p.dtype == want, (name, p.dtype, classes[name])


def test_the_helpers_charge_is_the_loaded_models_bytes(loaded):
    model, inventory = loaded
    total = sum(p.numel() for p in model.parameters())
    loaded_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    assert _primary_weights_mb(total * 2 / MIB, 2, 2, "none", inventory) * MIB == loaded_bytes


def _declaring_families() -> set[str]:
    from tests.test_vram_estimator_primary_kept_modules import _declaring, _definition

    return {_definition(p).family for p in _declaring()}


def test_every_declaring_family_loads_its_transformer_through_from_pretrained():
    declaring = _declaring_families()
    assert declaring
    for family in sorted(declaring):
        source = (_FAMILIES / family / "loader.py").read_text(encoding="utf-8")
        assert "load_state_dict(" not in source, family
        assert not re.search(r"\.to\(dtype", source), family
    hand_loaded = {
        family
        for family in (p.name for p in _FAMILIES.iterdir() if (p / "loader.py").exists())
        if re.search(r"load_state_dict\(|\.to\(dtype", (_FAMILIES / family / "loader.py").read_text(encoding="utf-8"))
    }
    assert hand_loaded == set(_HAND_LOADED)
    assert not hand_loaded & declaring
