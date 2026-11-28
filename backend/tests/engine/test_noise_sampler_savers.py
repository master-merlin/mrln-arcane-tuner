"""Every saver's LoRA header names the opt-in noise sampler and its objective, and none does when off.

The labels enter through ``CheckpointManager``'s ``metadata``, the one place every family's save
passes; each saver class the registry's definitions name is driven through a real final save of a
tiny LoRA and its header is read back.
"""
from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open

from app.engine.components.checkpoints import CheckpointManager
from app.engine.core import noise_map
from app.engine.core.training_adapter import USER_ADAPTER
from app.engine.models.registry import registry


def _savers() -> dict[str, object]:
    """One saver per class, as each definition's own driver builds it."""
    registry.initialize()
    found: dict[str, object] = {}
    for definition_id in sorted(registry.list_models()):
        definition = registry.get_definition(definition_id)
        saver = noise_map.sampling_shell(definition, {}, 10).driver.get_saver()
        found.setdefault(type(saver).__name__, saver)
    return found


SAVERS = _savers()

# The module path a saver's key conversion accepts; every other saver takes the default.
_MODULE_PATHS = {
    "MossImageSaver": "layers.0.proj.q",
    "MiniMaxH3Saver": "transformer_blocks.0.ff.net.2",
    "MiniMaxH3ImageSaver": "transformer_blocks.0.ff.net.2",
    "Wan21Saver": "blocks.0.attn1.to_q",
    "Wan22Saver": "blocks.0.attn1.to_q",
    "Wan22Ti2v5bSaver": "blocks.0.attn1.to_q",
    "BerniniRSaver": "blocks.0.attn1.to_q",
    "BerniniRDualSaver": "blocks.0.attn1.to_q",
}
_DEFAULT_PATH = "blocks.0.attn.to_q"


def _tiny(path: str) -> torch.nn.Module:
    root = torch.nn.Module()
    node = root
    *parents, leaf = path.split(".")
    for name in parents:
        child = torch.nn.Module()
        node.add_module(name, child)
        node = child
    node.add_module(leaf, torch.nn.Linear(4, 4))
    return root


def _components(saver_name: str) -> dict:
    if saver_name == "HiDreamO1Saver":
        from app.engine.models.families.hidream_o1.lora_wrapper import inject_lora_layers

        model = torch.nn.Module()
        model.language_model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        inject_lora_layers(model, rank=2, alpha=2.0)
        return {"unet": model}
    path = _MODULE_PATHS.get(saver_name, _DEFAULT_PATH)
    leaf = path.rsplit(".", 1)[-1]

    def peft():
        return get_peft_model(_tiny(path), LoraConfig(r=2, lora_alpha=2, target_modules=[leaf]),
                              adapter_name=USER_ADAPTER)

    high = peft()
    return {"unet": high, "unet_high": high, "unet_low": peft()}


def _headers(tmp_path, saver_name: str, config: dict) -> list[dict]:
    manager = CheckpointManager(str(tmp_path), saver_impl=SAVERS[saver_name])
    manager.save_checkpoint(step=1, components=_components(saver_name), config=config, is_final=True)
    files = sorted(tmp_path.glob("*.safetensors"))
    assert files, f"{saver_name} wrote no LoRA file"
    headers = []
    for path in files:
        with safe_open(str(path), framework="pt") as handle:
            headers.append(handle.metadata() or {})
    return headers


_ON = {"lora_name": "x", "noise_sampler": "band_table", "band_table_objective": "fixed_target"}
_OFF = {"lora_name": "x", "noise_sampler": "off", "band_table_objective": "fixed_target"}


def test_the_registry_names_the_savers_this_test_drives():
    assert len(SAVERS) >= 30
    assert "HiDreamO1Saver" in SAVERS and "Wan22Saver" in SAVERS


@pytest.mark.parametrize("saver_name", sorted(SAVERS))
def test_every_saver_class_writes_the_labels_when_on(tmp_path, saver_name):
    for header in _headers(tmp_path, saver_name, _ON):
        assert header.get("ss_noise_sampler") == "band_table"
        assert header.get("ss_noise_sampler_objective") == "fixed_target"


@pytest.mark.parametrize("saver_name", sorted(SAVERS))
def test_no_saver_writes_a_label_when_off(tmp_path, saver_name):
    for header in _headers(tmp_path, saver_name, _OFF):
        assert "ss_noise_sampler" not in header
        assert "ss_noise_sampler_objective" not in header


def test_hidream_o1_keeps_the_labels_through_its_filtered_header(tmp_path):
    (header,) = _headers(tmp_path, "HiDreamO1Saver", {**_ON, "noise_sampler": "two_phase"})
    assert header["ss_noise_sampler"] == "two_phase"
    assert header["ss_noise_sampler_objective"] == "reweighted"


def test_hidream_o1_passes_every_ss_key_the_checkpoint_manager_supplies():
    from app.engine.models.families.hidream_o1.saver import HiDreamO1Saver

    saver = HiDreamO1Saver.__new__(HiDreamO1Saver)
    header = saver._build_header_metadata([], {"step": 7, "ss_session_id": "job", "ss_new_label": "x",
                                               "ss_unset": None, "other": "y"})
    assert (header["ss_step"], header["ss_session_id"], header["ss_new_label"]) == ("7", "job", "x")
    assert "ss_unset" not in header and "other" not in header and "ss_other" not in header
