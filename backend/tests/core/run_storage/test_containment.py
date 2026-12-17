"""One anchored run-folder resolver, containment by resolved path, deletes verified on disk."""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from app.core.job_manager import JobManager
from app.core.run_storage import cleanup
from app.core.run_storage.cleanup import remove_file_verified, remove_tree_verified
from app.core.run_storage.inventory import real_child
from tests.support.failing_resolve import resolve_failing_at
from tests.support.links import make_link

BACKEND_ROOT = Path(__file__).resolve().parents[3]


def _config(root, lora: str = "run1") -> dict:
    return {"output_dir": str(root), "lora_name": lora, "definition_id": "flux/dev"}


def test_the_job_resolver_delegates_to_the_config_resolver(tmp_path):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    expected = os.path.join(str(tmp_path), "run1_dev")
    assert JobManager.run_dir_of_config(_config(tmp_path)) == expected
    assert mgr._get_job_output_dir(job) == expected


def test_a_relative_output_dir_is_anchored_on_the_backend_root_not_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plain = {"lora_name": "run1", "definition_id": "flux/dev"}
    assert JobManager.output_root_of_config(plain) == str(BACKEND_ROOT / "outputs")
    assert JobManager.run_dir_of_config(plain) == str(BACKEND_ROOT / "outputs" / "run1_dev")
    sub = {**plain, "output_dir": "outputs/sub"}
    assert JobManager.run_dir_of_config(sub) == str(BACKEND_ROOT / "outputs" / "sub" / "run1_dev")
    absolute = _config(tmp_path / "abs")
    assert JobManager.run_dir_of_config(absolute) == str(tmp_path / "abs" / "run1_dev")


def _launch_definition(monkeypatch, config: dict) -> str:
    """The definition id the plugin passes the trainer for ``config``."""
    from unittest.mock import MagicMock

    from app.engine.models import training_plugin as tp

    argv: list[str] = []

    def popen(cmd, **kwargs):  # noqa: ANN001
        argv.extend(cmd)
        if hasattr(kwargs.get("stdout"), "close"):
            kwargs["stdout"].close()
        return MagicMock()

    monkeypatch.setattr(tp.subprocess, "Popen", popen)
    tp.StandardPlugin().start_training(dict(config))
    return argv[argv.index("--definition_id") + 1]


@pytest.mark.parametrize("named", [{}, {"lora_name": "x"}, {"definition_id": "org/m:v"}])
def test_the_run_folders_of_a_config_hold_every_writers_folder(tmp_path, monkeypatch, named):
    from app.api.training.job_routes import _resolve_sample_dir
    from app.core.naming import model_part_from_definition_id
    from app.engine.components.checkpoints import resolve_lora_name
    from tests.support.trainer_module import load_run_trainer

    run_trainer = load_run_trainer()

    config = {"output_dir": str(tmp_path), **named}
    definition = _launch_definition(monkeypatch, config)
    part = model_part_from_definition_id(definition)
    writers = {
        f"{resolve_lora_name(config)}_{part}",  # checkpoints and samples (the trainer's default name)
        os.path.basename(run_trainer._resolve_output_dir(config, definition)),  # the trainer's log
        os.path.basename(JobManager.run_dir_of_config(config)),  # logs read, reattach, restart
        _resolve_sample_dir(type("J", (), {"config": config})()).parent.name,  # the samples route
    }
    folders = JobManager.run_dirs_of_config(config)
    assert folders[0] == JobManager.run_dir_of_config(config)
    assert {os.path.dirname(f) for f in folders} == {str(tmp_path)}
    assert writers <= {os.path.basename(f) for f in folders}
    # One field named: one folder per default of the other; none: all four.
    assert len(folders) == (2 if named else 4)
    named_both = {"output_dir": str(tmp_path), "lora_name": "x", "definition_id": "org/m:v"}
    assert JobManager.run_dirs_of_config(named_both) == [JobManager.run_dir_of_config(named_both)]


def test_a_contained_run_dir_is_the_resolved_child(tmp_path):
    path, error = JobManager.contained_run_dir(str(tmp_path / "run1_dev"), str(tmp_path))
    assert error is None
    assert path == tmp_path.resolve() / "run1_dev"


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
    path, refusal = JobManager.contained_run_dir(str(root / "run1_dev"), str(root))
    assert path is None and "refused" in (refusal or "")


def test_a_run_path_that_is_not_a_plain_child_is_refused(tmp_path):
    root = tmp_path / "outputs"
    (root / "a" / "b_dev").mkdir(parents=True)
    (tmp_path / "x_dev").mkdir()
    for target in (
        os.path.join(str(root), "a", "b_dev"),
        os.path.join(str(root), "..", "x_dev"),
        str(root),
        os.path.join(str(root), "."),
    ):
        path, error = JobManager.contained_run_dir(target, str(root))
        assert path is None, target
        assert (error or "").startswith("refused"), target
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(root, "../x"))
    assert mgr._delete_job_output_dir(job)[0] is False
    assert (tmp_path / "x_dev").is_dir()
    dots = JobManager.run_dir_of_config(_config(root, ".."))
    path, error = JobManager.contained_run_dir(dots, str(root))
    assert error is None and path == root.resolve() / ".._dev"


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


@pytest.mark.parametrize("helper", ["tree", "file"])
def test_an_unverifiable_target_is_not_reported_removed(tmp_path, monkeypatch, helper):
    if helper == "tree":
        target = tmp_path / "checkpoint-000100"
        target.mkdir()
        (target / "a.bin").write_bytes(b"x")
    else:
        target = tmp_path / "run1_000100.safetensors"
        target.write_bytes(b"x")

    def unreadable(path, *args, **kwargs):
        raise PermissionError(13, "access denied")

    remove = remove_tree_verified if helper == "tree" else remove_file_verified
    # The removal itself works; only the look afterwards (an lstat) fails.
    monkeypatch.setattr(cleanup, "_lstat", unreadable)
    removed, reason = remove(target)
    assert removed is False
    assert (reason or "").startswith("not verified")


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


def test_an_unreadable_job_folder_is_not_reported_absent(tmp_path, monkeypatch):
    mgr = JobManager()
    job = mgr.create_job("flux/dev", _config(tmp_path))
    (tmp_path / "run1_dev").mkdir()

    def unreadable(path):
        raise PermissionError(13, "Access is denied", str(path))

    monkeypatch.setattr(cleanup, "_lstat", unreadable)
    removed, error = mgr._delete_job_output_dir(job)
    assert removed is False
    assert (error or "").startswith("not verified: ")
    assert (tmp_path / "run1_dev").is_dir()


def _real(path: str, parent: str):
    """The path ``real_child`` returns; its refusal must then name a reason."""
    real, refusal = real_child(path, parent)
    assert (real is None) is (refusal is not None), (real, refusal)
    return real


def _run_and_sibling(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoint-000100").mkdir(parents=True)
    (tmp_path / "run2" / "checkpoint-000100").mkdir(parents=True)
    return run


def test_real_child_returns_the_real_path_of_a_direct_child_folder(tmp_path):
    run = _run_and_sibling(tmp_path)
    expected = (tmp_path / "run" / "checkpoint-000100").resolve()
    assert _real(str(run / "checkpoint-000100"), str(run)) == expected


def test_real_child_refuses_a_literal_dotdot_into_a_sibling(tmp_path):
    run = _run_and_sibling(tmp_path)
    escaping = str(run) + os.sep + os.path.join("..", "run2", "checkpoint-000100")
    assert _real(escaping, str(run)) is None


def test_real_child_refuses_a_grandchild_the_parent_itself_and_missing_paths(tmp_path):
    run = _run_and_sibling(tmp_path)
    (run / "a" / "b").mkdir(parents=True)
    assert _real(str(run / "a" / "b"), str(run)) is None
    assert _real(str(run), str(run)) is None
    assert _real(str(run / "missing"), str(run)) is None
    assert _real(str(run / "checkpoint-000100"), str(tmp_path / "gone")) is None


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_real_child_refuses_a_child_linked_into_a_sibling(tmp_path, kind):
    run = _run_and_sibling(tmp_path)
    make_link(kind, run / "checkpoint-000200", tmp_path / "run2" / "checkpoint-000100")
    assert _real(str(run / "checkpoint-000200"), str(run)) is None


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_real_child_refuses_a_child_linked_inside_its_own_parent(tmp_path, kind):
    run = _run_and_sibling(tmp_path)
    make_link(kind, run / "checkpoint-000200", run / "checkpoint-000100")
    assert _real(str(run / "checkpoint-000200"), str(run)) is None


@pytest.mark.parametrize("kind", ["symlink_dir", "junction"])
def test_real_child_returns_the_target_side_path_under_a_linked_parent(tmp_path, kind):
    (tmp_path / "real" / "run" / "checkpoint-000100").mkdir(parents=True)
    make_link(kind, tmp_path / "out", tmp_path / "real")
    run = tmp_path / "out" / "run"
    expected = (tmp_path / "real" / "run" / "checkpoint-000100").resolve()
    assert _real(str(run / "checkpoint-000100"), str(run)) == expected


def _lexical_child(segments: list[str]) -> bool:
    """A pure walk from the run folder: ``.`` stays, ``..`` steps up. Leaving the
    run folder is final (its name is never drawn, so no walk comes back). The
    guard takes only a plain last name: a path ending in ``..`` is refused."""
    named = [s for s in segments if s != "."]
    if named and named[-1] == "..":
        return False
    depth = 0
    for segment in segments:
        if segment == ".":
            continue
        depth += -1 if segment == ".." else 1
        if depth < 0:
            return False
    return depth == 1


def test_real_child_agrees_with_a_lexical_model_on_generated_paths(tmp_path):
    """Seeded paths of ``..``, ``.`` and names under a run folder four levels
    inside ``tmp_path``, so four ``..`` stay inside it. Every named step is made
    first and nothing is a link, so the OS's reading of ``..`` is the lexical
    one; the expected value uses no path resolver at all."""
    import random

    run = tmp_path / "d1" / "d2" / "d3" / "d4" / "run"
    run.mkdir(parents=True)
    rng = random.Random(263)
    names = ("checkpoint-000100", "..", ".", "run2", "a")
    seen: set[bool] = set()
    made: list[Path] = []
    for _ in range(200):
        segments = [rng.choice(names) for _ in range(rng.randint(1, 4))]
        path = str(run)
        for segment in segments:
            path = path + os.sep + segment
            if segment not in ("..", "."):
                made.append(Path(os.path.normpath(path)))
                os.makedirs(path, exist_ok=True)
        expected = _lexical_child(segments)
        assert (_real(path, str(run)) is not None) is expected, segments
        seen.add(expected)
    assert made and all(p.is_relative_to(tmp_path / "d1") for p in made)
    assert seen == {True, False}


@pytest.mark.parametrize("exc", [
    OSError(13, "denied"), RuntimeError("link loop"), ValueError("embedded null"),
])
@pytest.mark.parametrize("failing", ["path", "parent"])
def test_real_child_names_the_resolution_error_of_either_side(tmp_path, monkeypatch, exc, failing):
    run = _run_and_sibling(tmp_path)
    child = run / "checkpoint-000100"
    broken = child if failing == "path" else run
    monkeypatch.setattr(Path, "resolve", resolve_failing_at(broken, exc))
    real, refusal = real_child(str(child), str(run))
    assert real is None
    assert type(exc).__name__ in refusal and str(exc) in refusal
    assert ("its folder" in refusal) is (failing == "parent")


def _resolve_child_to(monkeypatch, child: Path, answer: Callable[[Path], Path]) -> None:
    """``Path.resolve`` of ``child`` gives ``answer(its real path)``; every other path resolves."""
    resolve = Path.resolve

    def patched(self: Path, strict: bool = False) -> Path:
        real = resolve(self, strict=strict)
        return answer(real) if self == child else real

    monkeypatch.setattr(Path, "resolve", patched)


def _long(path: Path) -> Path:
    return Path("\\\\?\\" + str(path))


@pytest.mark.skipif(os.name != "nt", reason="the extended-length prefix is Windows'")
def test_real_child_accepts_a_child_resolved_with_the_long_path_prefix(tmp_path, monkeypatch):
    run = _run_and_sibling(tmp_path)
    child = run / "checkpoint-000100"
    expected = _long(child.resolve())
    _resolve_child_to(monkeypatch, child, _long)
    assert _real(str(child), str(run)) == expected


@pytest.mark.skipif(os.name != "nt", reason="the extended-length prefix is Windows'")
def test_real_child_refuses_a_long_prefixed_path_outside_its_folder(tmp_path, monkeypatch):
    run = _run_and_sibling(tmp_path)
    child = run / "checkpoint-000100"
    outside = _long((tmp_path / "run2" / "checkpoint-000100").resolve())
    _resolve_child_to(monkeypatch, child, lambda _real_path: outside)
    assert _real(str(child), str(run)) is None


def test_real_child_refuses_a_child_that_resolves_to_another_name(tmp_path, monkeypatch):
    """Swapped for a link after the link check: its real path names another folder."""
    run = _run_and_sibling(tmp_path)
    (run / "checkpoint-000200").mkdir()
    child = run / "checkpoint-000100"
    _resolve_child_to(monkeypatch, child, lambda real: real.with_name("checkpoint-000200"))
    assert _real(str(child), str(run)) is None


def test_real_child_refuses_a_child_that_became_a_link_after_the_check(tmp_path, monkeypatch):
    run = _run_and_sibling(tmp_path)
    calls: list[Path] = []

    def link_on_the_second_look(path: Path) -> bool:
        calls.append(path)
        return len(calls) > 1

    monkeypatch.setattr("app.core.run_storage.inventory.is_link", link_on_the_second_look)
    assert _real(str(run / "checkpoint-000100"), str(run)) is None
    assert len(calls) == 2
