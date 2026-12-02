"""The surfaces that ENUMERATE families know ``ming_image``.

Registry block topology (derived from the YAML), the driver's runtime topology, and the VRAM
estimator's fallback table. Each assertion reads the observable output; the mutant for the
registry branch is "the ``ming_image`` branch removed from ``_derive_block_topology``".
"""

from __future__ import annotations

import math

import pytest
import torch

from app.engine.models.registry import _derive_block_topology, registry
from app.engine.utils.vram_estimator import (
    _FAMILY_PARAMS,
    VRAMEstimator,
    _get_primary_params,
    _get_te_params,
    _get_vae_params,
)

DEF_ID = "ming-image-0.2-design"


@pytest.fixture(scope="module", autouse=True)
def _loaded_registry():
    registry.discover_families()
    registry.load_definitions("app/engine/models/definitions")
    return registry


def test_registry_derives_ming_image_block_topology():
    defn = registry.get_definition(DEF_ID)
    assert defn is not None and defn.family == "ming_image"
    groups = {g["name"]: g for g in _derive_block_topology(defn.family, defn.architecture_params)}
    # The 30 main DiT blocks live in the vendored model's ``layers`` ModuleList.
    assert groups == {"layers": {"name": "layers", "attr_path": "layers", "count": 30, "approx_vram_mb": 340}}


def test_derive_block_topology_ming_image_direct():
    assert [g["count"] for g in _derive_block_topology("ming_image", {"transformer.n_layers": 30})] == [30]
    assert _derive_block_topology("ming_image", {}) == []


def test_driver_topology_matches_the_real_model():
    from app.engine.models.families.ming_image.driver import MingImageDriver

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
    driver = MingImageDriver(registry.get_definition(DEF_ID), torch.device("cpu"))
    assert driver.get_block_topology() == []  # no model assigned yet
    driver.assign_components({"unet": model, "vae": object()})
    assert driver.get_block_topology() == [
        {"name": "layers", "attr_path": "layers", "count": 3, "approx_vram_mb": 340},
    ]


def test_vram_estimator_has_a_ming_image_profile():
    entry = _FAMILY_PARAMS["ming_image"]
    assert any("text_encoder" in k for k in entry) and "vae" in entry
    # 6.15 B DiT (11740 MiB bf16), 17.55 B caption encoder (LLM + connector + projector).
    assert 5.5 < _get_primary_params("ming_image", {}) < 6.8
    assert 16.0 < _get_te_params("ming_image") < 19.0
    assert _get_vae_params("ming_image") > 0.0

    d = VRAMEstimator.estimate(registry.get_definition(DEF_ID), {"quantization": "none"}).to_dict()
    # Training holds the DiT; the caption-caching phase holds the 33 GB encoder.
    assert d["model_weights_mb"] == 11740
    assert 30_000 < d["caching_peak_mb"] < 60_000, d["caching_peak_mb"]
    assert math.isfinite(d["peak_mb"]) and d["peak_mb"] >= d["caching_peak_mb"]
