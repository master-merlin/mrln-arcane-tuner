"""One run-folder resolver, containment by resolved path, deletes verified on disk."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.core.job_manager import JobManager
from app.core.run_storage.cleanup import remove_file_verified, remove_tree_verified
from tests.support.links import make_link


def _config(root, lora: str = "run1") -> dict:
    return {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev"}


def test_the_job_resolver_delegates_to_the_config_resolver(tmp_path):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    expected = os.path.join(str(tmp_path), "run1_dev")
    assert JobManager.run_dir_of_config(_config(tmp_path)) == expected
    assert mgr._get_job_output_dir(job) == expected


def test_a_contained_run_dir_is_the_resolved_child(tmp_path):
    path, error = JobManager.contained_run_dir(_config(tmp_path))
    assert error is None
    assert path == tmp_path.resolve() / "run1_dev"


def test_a_relative_output_root_is_the_trainers_not_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    backend_root = Path(__file__).resolve().parents[3]
    path, error = JobManager.contained_run_dir({"lora_name": "run1", "definition_id": "flux/dev"})
    assert error is None
    assert path == backend_root / "outputs" / "run1_dev"


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_a_run_folder_that_is_a_link_is_refused(tmp_path, kind):
    root = tmp_path / "outputs"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    make_link(kind, root / "run1_dev", outside)
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(root))
    removed, error = mgr._delete_job_output_dir(job)
    assert removed is False
    assert "refused" in (error or "")
    assert (outside / "keep.txt").exists()
    path, refusal = JobManager.contained_run_dir(_config(root))
    assert path is None and "refused" in (refusal or "")


@pytest.mark.parametrize("lora", ["a/b", "..\\x", "../x"])
def test_a_run_name_with_a_separator_or_dots_is_refused(tmp_path, lora):
    root = tmp_path / "outputs"
    root.mkdir()
    (tmp_path / "x_dev").mkdir()
    (root / "a" / "b_dev").mkdir(parents=True)
    path, error = JobManager.contained_run_dir(_config(root, lora))
    assert path is None
    assert (error or "").startswith("refused")
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(root, lora))
    removed, _ = mgr._delete_job_output_dir(job)
    assert removed is False
    assert (tmp_path / "x_dev").is_dir() and (root / "a" / "b_dev").is_dir()


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_a_root_reached_through_a_link_deletes_only_its_own_child(tmp_path, kind):
    real = tmp_path / "real_outputs"
    (real / "run1_dev").mkdir(parents=True)
    (real / "run1_dev" / "x.bin").write_bytes(b"x")
    (real / "sibling_dev").mkdir()
    link = tmp_path / "outputs_link"
    make_link(kind, link, real)
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(link))
    removed, error = mgr._delete_job_output_dir(job)
    assert (removed, error) == (True, None)
    assert not (real / "run1_dev").exists()
    assert (real / "sibling_dev").is_dir()
    assert link.exists()


def test_a_locked_file_is_reported_not_claimed(tmp_path, monkeypatch):
    target = tmp_path / "run1_000100.safetensors"
    target.write_bytes(b"x" * 10)
    calls = []

    def locked(path, *args, **kwargs):
        calls.append(path)
        raise PermissionError(13, "locked by another process")

    monkeypatch.setattr(os, "unlink", locked)
    removed, reason = remove_file_verified(target)
    monkeypatch.undo()
    assert removed is False
    assert "locked" in (reason or "")
    assert len(calls) == 2
    assert target.exists()


def test_a_tree_and_a_file_are_removed_and_verified(tmp_path):
    tree = tmp_path / "checkpoint-000100"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "a.bin").write_bytes(b"x")
    assert remove_tree_verified(tree) == (True, None)
    assert not tree.exists()
    f = tmp_path / "w.safetensors"
    f.write_bytes(b"x")
    assert remove_file_verified(f) == (True, None)
    assert not f.exists()
