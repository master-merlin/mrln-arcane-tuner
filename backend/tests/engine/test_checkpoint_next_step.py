"""A checkpoint names the loop index its resume trains first.

``next_step`` is written beside ``global_step`` by every save that is given one, and read back
by ``load_checkpoint``. A checkpoint saved without it gets the step a resume from it has always
started at, except a final one: its ``global_step`` is the run's step count, which is the next
index, not one before it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch.nn as nn

from app.engine.components.checkpoints import (
    MANIFEST_NAME,
    CheckpointManager,
    CheckpointUnreadable,
    next_step_of,
)
from tests.support.structlog_capture import capture_structlog


@pytest.mark.parametrize(
    "meta, folder, expected",
    [
        ({"global_step": 30, "next_step": 31}, "checkpoint-000030", 31),
        ({"global_step": 30, "config": {"max_train_steps": 60}}, "checkpoint-000030", 31),
        ({"global_step": 60, "config": {"max_train_steps": 60}}, "final", 60),
        ({"global_step": 60, "config": {"max_train_steps": 60}}, "checkpoint-000060", 60),
        ({"global_step": 0, "config": {}}, "checkpoint-000000", 0),
        ({"global_step": 2, "config": {}}, "checkpoint-000002", 3),
        ({"global_step": 0, "next_step": 1}, "checkpoint-000000", 1),
    ],
)
def test_next_step_of(meta, folder, expected):
    assert next_step_of(meta, folder) == expected


@pytest.mark.parametrize("stored", ["x", -1, True, 1.5])
def test_an_unreadable_next_step_warns_and_uses_the_derived_step(stored):
    meta = {"global_step": 30, "next_step": stored, "config": {"max_train_steps": 60}}

    with capture_structlog() as logs:
        assert next_step_of(meta, "checkpoint-000030") == 31

    warned = [e for e in logs if e["event"] == "checkpoint_next_step_unreadable"]
    assert len(warned) == 1
    assert warned[0]["log_level"] == "warning"


@pytest.mark.parametrize("label", [None, "30", 30.0, True])
def test_a_global_step_that_is_no_step_number_is_unreadable(tmp_path, label):
    manager, folder = _save(tmp_path, 30, next_step=31)
    state_path = Path(folder) / "training_state.json"
    state = _state(folder)
    state["global_step"] = label
    state_path.write_text(json.dumps(state), encoding="utf-8")
    _refresh_manifest(Path(folder), "training_state.json")

    with pytest.raises(CheckpointUnreadable, match=r"checkpoint-000030/training_state.json .*global_step"):
        manager.load_checkpoint(folder, components={"unet": nn.Linear(2, 2)})


def _refresh_manifest(folder: Path, name: str) -> None:
    """The manifest as the save would have written it for the file's new content."""
    manifest_path = folder / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][name] = (folder / name).stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _save(tmp_path: Path, step: int, **kwargs) -> tuple[CheckpointManager, str]:
    manager = CheckpointManager(str(tmp_path / "run"))
    folder = manager.save_checkpoint(
        step=step, components={"unet": nn.Linear(2, 2)}, config={"lora_name": "t"}, **kwargs
    )
    return manager, folder


def _state(folder: str | Path) -> dict:
    return json.loads((Path(folder) / "training_state.json").read_text(encoding="utf-8"))


def test_a_saved_checkpoint_names_its_next_step(tmp_path):
    manager, folder = _save(tmp_path, 30, next_step=31)

    saved = _state(folder)
    assert (saved["global_step"], saved["next_step"]) == (30, 31)
    loaded = manager.load_checkpoint(folder, components={"unet": nn.Linear(2, 2)})
    assert (loaded.global_step, loaded.next_step) == (30, 31)


def test_a_final_save_names_its_next_step_in_both_folders(tmp_path):
    _manager, folder = _save(tmp_path, 8, is_final=True, next_step=8)

    assert Path(folder).name == "final"
    for name in ("final", "checkpoint-000008"):
        saved = _state(tmp_path / "run" / name)
        assert (saved["global_step"], saved["next_step"]) == (8, 8), name


def test_a_save_without_a_next_step_writes_no_key(tmp_path):
    manager, folder = _save(tmp_path, 2)

    assert "next_step" not in _state(folder)
    # The load derives it: a periodic checkpoint of step 2 is resumed at 3.
    assert manager.load_checkpoint(folder, components={"unet": nn.Linear(2, 2)}).next_step == 3
