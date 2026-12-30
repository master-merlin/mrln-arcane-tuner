"""Every saver's LoRA header names the opt-in noise sampler and its objective, and none does when off.

The labels enter through ``CheckpointManager``'s ``metadata``, the one place every family's save
passes; each saver class the registry's definitions name is driven through a real final save of a
tiny LoRA and its header is read back.
"""
from __future__ import annotations

import pytest
from safetensors import safe_open

from app.engine.components.checkpoints import CheckpointManager
from tests.support.savers import components as _components
from tests.support.savers import savers

SAVERS = savers()
HIDREAM_O1 = "app.engine.models.families.hidream_o1.saver.HiDreamO1Saver"
WAN22 = "app.engine.models.families.wan22.saver.Wan22Saver"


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
    assert HIDREAM_O1 in SAVERS and WAN22 in SAVERS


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
    (header,) = _headers(tmp_path, HIDREAM_O1, {**_ON, "noise_sampler": "two_phase"})
    assert header["ss_noise_sampler"] == "two_phase"
    assert header["ss_noise_sampler_objective"] == "reweighted"


def test_hidream_o1_passes_every_ss_key_the_checkpoint_manager_supplies():
    from app.engine.models.families.hidream_o1.saver import HiDreamO1Saver

    saver = HiDreamO1Saver.__new__(HiDreamO1Saver)
    header = saver._build_header_metadata([], {"step": 7, "ss_session_id": "job", "ss_new_label": "x",
                                               "ss_unset": None, "other": "y"})
    assert (header["ss_step"], header["ss_session_id"], header["ss_new_label"]) == ("7", "job", "x")
    assert "ss_unset" not in header and "other" not in header and "ss_other" not in header
