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
    run_key,
    scan_run_folder,
)
from tests.support.links import make_link

UNFINISHED = "checkpoint-000300.replaced-0123456789ab"


def _config_dir(config: dict) -> str:
    part = config["definition_id"].split("/")[-1]
    return os.path.join(config["output_dir"], f"{config['lora_name']}_{part}")


def _resolve(ref: JobRef) -> list[str]:
    dirs = [_config_dir(ref.config)]
    if ref.stored_output_dir:
        dirs.append(ref.stored_output_dir)
    return dirs


def _ref(job_id: str, lora: str, root: Path, created: float, stored=None, **extra) -> JobRef:
    config = {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev", **extra}
    return JobRef(job_id, "completed", config, created, stored_output_dir=stored)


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


def _metrics(folder: Path, *records) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = "\n".join(r if isinstance(r, str) else json.dumps(r) for r in records)
    (folder / "validation_metrics.jsonl").write_text(text)


def test_validation_history_reader(tmp_path):
    _metrics(
        tmp_path / "ok",
        {"step": 200, "mean": 0.5},
        {"event": "resume", "step": 400, "mean": 0.1},
        {"step": 900, "mean": None},
        {"step": True, "mean": 0.1},
        '{"step": 1000, "me',
    )
    history = read_validation_records(tmp_path / "ok")
    assert (history.records, history.problem) == ([(200, 0.5)], None)
    _metrics(tmp_path / "repeat", {"step": 200, "mean": 0.5}, {"step": 200, "mean": 0.4})
    assert read_validation_records(tmp_path / "repeat").problem
    _metrics(tmp_path / "back", {"step": 500, "mean": 0.5}, {"step": 300, "mean": 0.4})
    assert read_validation_records(tmp_path / "back").problem
    assert read_validation_records(tmp_path / "missing") is None


def test_a_linked_metrics_file_is_no_history(tmp_path):
    _metrics(tmp_path / "outside", {"step": 200, "mean": 0.5})
    run = tmp_path / "run1_dev"
    run.mkdir()
    make_link("symlink_file", run / "validation_metrics.jsonl", tmp_path / "outside" / "validation_metrics.jsonl")
    assert read_validation_records(run) is None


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


def test_a_resume_path_of_a_job_on_another_run_protects_the_folder(tmp_path):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    items = scan_run_folder(run, {"run1"})
    elsewhere = _ref("J9", "run2", tmp_path, 1.0,
                     resume_from_checkpoint=str(run / "checkpoint-000100"))
    assert [r.run_name for r in group_runs([elsewhere], _resolve)] == ["run2_dev"]
    assert protected_folders(run, items, [elsewhere])["checkpoint-000100"] == "resume"


@pytest.mark.parametrize("case", ["root_link", "run_link"])
def test_two_paths_to_one_folder_are_one_run(tmp_path, case):
    real = tmp_path / "outputs"
    (real / "run1_dev").mkdir(parents=True)
    if case == "root_link":
        link = tmp_path / "outputs_link"
        make_link("junction" if os.name == "nt" else "symlink_dir", link, real)
        refs = [_ref("J1", "run1", real, 1.0), _ref("J2", "run1", link, 2.0)]
        same = (real / "run1_dev", link / "run1_dev")
    else:
        make_link("junction" if os.name == "nt" else "symlink_dir", real / "run2_dev", real / "run1_dev")
        refs = [_ref("J1", "run1", real, 1.0), _ref("J2", "run2", real, 2.0)]
        same = (real / "run1_dev", real / "run2_dev")
    assert run_key(str(same[0])) == run_key(str(same[1]))
    runs = group_runs(refs, _resolve)
    assert len(runs) == 1
    assert {j.id for j in runs[0].jobs} == {"J1", "J2"}


def test_a_job_whose_config_moved_stays_on_its_persisted_folder(tmp_path):
    moved = _ref("J1", "run2", tmp_path, 1.0, stored=str(tmp_path / "run1_dev"))
    runs = {r.run_name: r for r in group_runs([moved], _resolve)}
    assert set(runs) == {"run1_dev", "run2_dev"}
    assert [j.id for j in runs["run1_dev"].jobs] == ["J1"]


def test_a_state_folder_holding_a_link_is_marked_and_never_validated(tmp_path, monkeypatch):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    # The newest folder would be the resume target if it were validated.
    _state_dir(run / "checkpoint-000200")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 5000)
    kind = "junction" if os.name == "nt" else "symlink_dir"
    make_link(kind, run / "checkpoint-000200" / "extra", outside)
    import app.engine.components.checkpoints as ckpt

    seen = []
    real = ckpt.checkpoint_resumable
    monkeypatch.setattr(ckpt, "checkpoint_resumable", lambda f: (seen.append(Path(f).name), real(f))[1])
    items = {i.name: i for i in scan_run_folder(run, {"run1"})}
    assert items["checkpoint-000200"].link and items["checkpoint-000200"].bytes == 0
    assert protected_folders(run, list(items.values()), []) == {"checkpoint-000100": "resume"}
    assert "checkpoint-000200" not in seen


def test_a_manifest_naming_a_path_outside_marks_the_folder(tmp_path):
    run = tmp_path / "run1_dev"
    folder = _state_dir(run / "checkpoint-000100")
    manifest = {"format": 2, "files": {"training_state.json": 2, "../../outside.bin": 5000}}
    (folder / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    items = scan_run_folder(run, {"run1"})
    assert items[0].link is True and items[0].bytes == 0
