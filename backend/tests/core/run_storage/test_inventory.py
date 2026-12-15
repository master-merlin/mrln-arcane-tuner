"""The run-folder inventory: job records grouped by folder, and a folder's items."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.core.run_storage.inventory import (
    JobRef,
    group_runs,
    protected_folders,
    read_validation_records,
    scan_run_folder,
)
from tests.support.links import make_link

UNFINISHED = "checkpoint-000300.replaced-0123456789ab"


def _resolve(config: dict) -> str:
    part = config["definition_id"].split("/")[-1]
    return os.path.join(config["output_dir"], f"{config['lora_name']}_{part}")


def _ref(job_id: str, lora: str, root: Path, created: float, **extra) -> JobRef:
    config = {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev", **extra}
    return JobRef(job_id, "completed", config, created, None)


def _state_dir(path: Path, filler: int = 0) -> Path:
    path.mkdir(parents=True)
    (path / "training_state.json").write_text("{}")
    if filler:
        (path / "blob.bin").write_bytes(b"x" * filler)
    return path


def test_jobs_sharing_a_folder_are_one_run(tmp_path):
    refs = [
        _ref("J1", "run1", tmp_path, 1.0),
        _ref("J2", "run1", tmp_path, 3.0),
        _ref("J3", "run2", tmp_path, 2.0),
    ]
    runs = group_runs(refs, _resolve)
    assert len(runs) == 2
    run1 = next(r for r in runs if r.run_name == "run1_dev")
    assert [j.id for j in run1.jobs] == ["J2", "J1"]


def test_scan_lists_only_state_folders_and_this_runs_weights(tmp_path):
    run = tmp_path / "run1_dev"
    (run / "checkpoint-000100").mkdir(parents=True)
    (run / "checkpoint-000100" / "a.bin").write_bytes(b"x" * 700)
    (run / "final").mkdir()
    (run / "final" / "sub").mkdir()
    (run / "final" / "sub" / "b.bin").write_bytes(b"x" * 300)
    (run / "run1_000100.safetensors").write_bytes(b"x" * 40)
    (run / "run1_final.safetensors").write_bytes(b"x" * 50)
    (run / "other_000100.safetensors").write_bytes(b"x" * 60)
    (run / "samples").mkdir()
    (run / "samples" / "s.png").write_bytes(b"x" * 10)
    (run / "job_log.jsonl").write_text("{}\n")
    (run / UNFINISHED).mkdir()
    (run / "checkpoint-000400.staging-0123456789ab").mkdir()
    items = {i.name: i for i in scan_run_folder(run, {"run1"})}
    assert set(items) == {
        "checkpoint-000100", "final", "run1_000100.safetensors", "run1_final.safetensors",
    }
    assert items["checkpoint-000100"].bytes == 700
    assert (items["checkpoint-000100"].kind, items["checkpoint-000100"].step) == ("state", 100)
    assert items["final"].bytes == 300 and items["final"].is_final
    assert items["run1_000100.safetensors"].bytes == 40
    assert items["run1_000100.safetensors"].kind == "weights"
    assert items["run1_final.safetensors"].bytes == 50
    unsized = scan_run_folder(run, {"run1"}, sizes=False)
    assert {i.bytes for i in unsized} == {0}


def test_a_scan_never_restores_or_removes_unfinished_saves(tmp_path):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / UNFINISHED)
    items = scan_run_folder(run, {"run1"})
    protected_folders(run, items, [])
    assert (run / UNFINISHED).is_dir()
    assert not (run / "checkpoint-000300").exists()


@pytest.mark.parametrize("kind", ["symlink_dir", "symlink_file", "junction"])
def test_a_linked_item_is_listed_as_a_link_with_no_bytes(tmp_path, kind):
    run = tmp_path / "run1_dev"
    run.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind != "symlink_file":
        (outside / "big.bin").write_bytes(b"x" * 5000)
        target, name = outside, "checkpoint-000100"
    else:
        target, name = outside / "big.bin", "run1_000100.safetensors"
        target.write_bytes(b"x" * 5000)
    make_link(kind, run / name, target)
    items = scan_run_folder(run, {"run1"})
    assert len(items) == 1
    assert items[0].name == name and items[0].link and items[0].bytes == 0


def test_validation_records_skip_markers_nulls_and_broken_lines(tmp_path):
    lines = [
        json.dumps({"step": 200, "mean": 0.5}),
        json.dumps({"event": "resume", "step": 400}),
        json.dumps({"step": 900, "mean": None}),
        json.dumps({"step": True, "mean": 0.1}),
        '{"step": 1000, "me',
    ]
    (tmp_path / "validation_metrics.jsonl").write_text("\n".join(lines))
    assert read_validation_records(tmp_path) == [(200, 0.5)]
    assert read_validation_records(tmp_path / "missing") is None


def test_the_resume_target_is_the_newest_resumable_folder(tmp_path):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    (run / "checkpoint-000300").mkdir()
    items = scan_run_folder(run, {"run1"})
    assert protected_folders(run, items, []) == {"checkpoint-000200": "resume"}
    _state_dir(run / "final")
    items = scan_run_folder(run, {"run1"})
    assert protected_folders(run, items, []) == {"final": "resume"}


def test_a_folder_a_job_resumes_from_is_protected(tmp_path):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    items = scan_run_folder(run, {"run1"})
    ref = _ref("J1", "run1", tmp_path, 1.0,
               resume_from_checkpoint=str((run / "checkpoint-000100").resolve()))
    assert protected_folders(run, items, [ref]) == {
        "checkpoint-000100": "resume",
        "checkpoint-000200": "resume",
    }
    other = _ref("J2", "run1", tmp_path, 1.0,
                 resume_from_checkpoint=str(tmp_path / "run2_dev" / "checkpoint-000100"))
    assert protected_folders(run, items, [other]) == {"checkpoint-000200": "resume"}
