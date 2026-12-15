"""The run-folder inventory: job records grouped by folder, and a folder's items."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.core.run_storage.inventory import (
    InventoryError,
    JobRef,
    anchored,
    group_runs,
    manifest_check,
    protected_folders,
    read_validation_records,
    run_datasets,
    run_key,
    read_recorded,
    run_prefixes,
    scan_run_folder,
)
from tests.support.links import make_link

UNFINISHED = "checkpoint-000300.replaced-0123456789ab"


def manifest_leaves(folder: Path) -> bool:
    """True when the folder's manifest names a file that may lie outside it."""
    return manifest_check(folder)[0]


def _config_dir(config: dict) -> str:
    part = config["definition_id"].split("/")[-1]
    return os.path.join(config["output_dir"], f"{config['lora_name']}_{part}")


def _resolve(ref: JobRef) -> list[tuple[str, str, bool]]:
    dirs = [(_config_dir(ref.config), ref.config["output_dir"], True)]
    if ref.stored_output_dir:
        dirs.append((ref.stored_output_dir, os.path.dirname(ref.stored_output_dir), False))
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
    real = ckpt._checkpoint_content_intact
    monkeypatch.setattr(ckpt, "_checkpoint_content_intact", lambda f: (seen.append(Path(f).name), real(f))[1])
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


W_WEIGHTS = {
    "run1_000100_high_noise.safetensors": 100, "run1_000100_low_noise.safetensors": 100,
    "run1_000200_high_noise.safetensors": 200, "run1_final_high_noise.safetensors": None,
    "run1_final_low_noise.safetensors": None,
}


def test_dual_expert_weights_are_items_of_their_step(tmp_path):
    run = tmp_path / "run1_dev"
    run.mkdir()
    for name in [*W_WEIGHTS, "run1_000100_mid_noise.safetensors", "run1_000100_high_noise.safetensors.tmp"]:
        (run / name).write_bytes(b"x" * 100)
    items = {i.name: i for i in scan_run_folder(run, {"run1"})}
    assert {n: i.step for n, i in items.items()} == W_WEIGHTS
    assert {i.kind for i in items.values()} == {"weights"}
    assert {i.bytes for i in items.values()} == {100}
    assert [n for n, i in items.items() if i.is_final] == [n for n, s in W_WEIGHTS.items() if s is None]


def test_every_savers_files_are_items(tmp_path):
    from tests.support.savers import components, savers

    for saver_name, saver in sorted(savers().items()):
        run = tmp_path / saver_name
        run.mkdir()
        for stem in ("x_000100", "x_final"):
            parts = {**components(saver_name), "config": {"lora_name": "x"}}
            saver.save(parts, run / f"{stem}.safetensors", metadata={})
        written = {p.name for p in run.glob("*.safetensors")}
        items = {i.name: i for i in scan_run_folder(run, {"x"})}
        assert written and set(items) == written, saver_name
        for name, item in items.items():
            expected = (None, True) if "_final" in name else (100, False)
            assert (item.step, item.is_final) == expected, (saver_name, name)


def test_a_moved_job_keeps_its_old_prefix_and_datasets(tmp_path):
    old = tmp_path / "run1_dev"
    old.mkdir()
    for name in ("run1_000100.safetensors", "run2_000100.safetensors"):
        (old / name).write_bytes(b"x" * 100)
    moved = JobRef(
        "J1", "completed",
        {"output_dir": str(tmp_path), "lora_name": "run2", "definition_id": "flux/dev",
         "datasets": [{"dataset_name": "new"}]},
        1.0, stored_output_dir=str(old),
        lora_files=(str(old / "run1_000100.safetensors"),), dataset_names=("old",),
    )
    runs = {r.run_name: r for r in group_runs([moved], _resolve)}
    run = runs["run1_dev"]
    assert run.config_jobs == frozenset() and runs["run2_dev"].config_jobs == {"J1"}
    assert run.root == str(tmp_path) and len(run.run_id) == 16
    assert run.run_id != runs["run2_dev"].run_id
    assert run_prefixes(run) == {"run1"}
    assert [i.name for i in scan_run_folder(old, run_prefixes(run))] == ["run1_000100.safetensors"]
    assert run_datasets(run) == ["old"]
    # The job's own record wins over its current config on every folder.
    assert run_datasets(runs["run2_dev"]) == ["old"]


def test_an_unreadable_folder_or_entry_is_never_read_as_empty(tmp_path, monkeypatch):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100", 500)
    _state_dir(run / "checkpoint-000200", 500)
    real = os.scandir
    locked: set[str] = set()

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) in locked:
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    locked.add(os.path.normcase(str(run)))
    with pytest.raises(InventoryError, match="Access is denied"):
        scan_run_folder(run, {"run1"})
    locked.clear()
    locked.add(os.path.normcase(str(run / "checkpoint-000200")))
    items = {i.name: i for i in scan_run_folder(run, {"run1"})}
    assert items["checkpoint-000200"].bytes == 0
    assert items["checkpoint-000200"].problem.startswith("unreadable: ")
    assert items["checkpoint-000100"].problem is None and items["checkpoint-000100"].bytes > 500
    locked.clear()
    assert scan_run_folder(tmp_path / "gone", {"run1"}) == []


def test_a_link_target_is_never_stat_ed(tmp_path, monkeypatch):
    run = tmp_path / "run1_dev"
    run.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 5000)
    make_link("junction" if os.name == "nt" else "symlink_dir", run / "checkpoint-000100", outside)
    followed: list[str] = []
    real_stat, real_path_stat, real_size, real_real = os.stat, Path.stat, os.path.getsize, os.path.realpath

    def note(path, follow) -> None:
        if follow:
            followed.append(os.fspath(path))

    def stat(path, *args, follow_symlinks=True, **kwargs):
        note(path, follow_symlinks)
        return real_stat(path, *args, follow_symlinks=follow_symlinks, **kwargs)

    def path_stat(self, *, follow_symlinks=True):
        note(self, follow_symlinks)
        return real_path_stat(self, follow_symlinks=follow_symlinks)

    def getsize(path):
        note(path, True)
        return real_size(path)

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(Path, "stat", path_stat)
    monkeypatch.setattr(os.path, "getsize", getsize)
    monkeypatch.setattr(os.path, "realpath", lambda path, **kw: (note(path, True), real_real(path, **kw))[1])
    items = scan_run_folder(run, {"run1"})
    resumer = _ref("J2", "run2", tmp_path, 1.0, resume_from_checkpoint=str(tmp_path / "run2_dev" / "checkpoint-000100"))
    protected = protected_folders(run, items, [resumer])
    read_recorded(run, items)
    monkeypatch.undo()
    assert protected == {}
    assert [(i.name, i.kind, i.link, i.bytes) for i in items] == [("checkpoint-000100", "state", True, 0)]
    link = os.path.normcase(str(run / "checkpoint-000100"))
    assert not [p for p in followed if str(outside) in p or os.path.normcase(p) == link]


@pytest.mark.parametrize(
    "name", ["C:x.bin", "\\\\srv\\share\\x", "/abs", "a/../../x", "..\\x", "", "adapter/D:/x.bin",
             "adapter/\\outside.pt"]
)
def test_manifest_names_that_leave_the_folder(tmp_path, name):
    folder = _state_dir(tmp_path / "checkpoint-000100")
    manifest = {"format": 2, "files": {"training_state.json": 2, "adapter/model.bin": 10, name: 1}}
    (folder / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    assert manifest_leaves(folder) is True
    del manifest["files"][name]
    (folder / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    assert manifest_leaves(folder) is False


@pytest.mark.parametrize("case", ["link", "case"])
def test_resume_protection_matches_the_real_path(tmp_path, case):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    if case == "link":
        target = tmp_path / "elsewhere"
        make_link("junction" if os.name == "nt" else "symlink_dir", target, run / "checkpoint-000100")
    else:
        if os.name != "nt":
            pytest.skip("a path differing only in case is another folder here")
        target = run / "CHECKPOINT-000100"
    items = scan_run_folder(run, {"run1"})
    ref = _ref("J1", "run2", tmp_path, 1.0, resume_from_checkpoint=str(target))
    assert protected_folders(run, items, [ref]).get("checkpoint-000100") == "resume"


def _tagged(step: int, segment: str, lineage=None) -> dict:
    record = {"step": step, "mean": 0.5, "segment": segment}
    if lineage is not None:
        record["lineage"] = lineage
    return record


def test_a_history_off_the_last_lineage_is_mixed(tmp_path):
    off = [_tagged(s, "s1") for s in (0, 3, 6)] + [_tagged(7, "s2"), _tagged(18, "s3", [["s1", 0], ["s3", 16]])]
    _metrics(tmp_path / "off", *off)
    assert read_validation_records(tmp_path / "off").problem
    _metrics(tmp_path / "untagged", _tagged(0, "s1"), {"step": 3, "mean": 0.4})
    assert read_validation_records(tmp_path / "untagged").problem
    lineage = [["s1", 0], ["s2", 8]]
    one = [_tagged(s, "s1") for s in (0, 3, 6)] + [_tagged(s, "s2", lineage) for s in (9, 12)]
    _metrics(tmp_path / "one", *one)
    history = read_validation_records(tmp_path / "one")
    assert history.problem is None and [s for s, _ in history.records] == [0, 3, 6, 9, 12]


def test_an_unreadable_manifest_or_locked_payload_is_kept(tmp_path, monkeypatch):
    run = tmp_path / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    manifest = _state_dir(run / "checkpoint-000300") / "checkpoint_manifest.json"
    manifest.write_text("{}")
    real_read = Path.read_text

    def read_text(self, *args, **kwargs):
        if self == manifest:
            raise PermissionError(13, "locked", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    items = {i.name: i for i in scan_run_folder(run, {"run1"})}
    assert items["checkpoint-000300"].problem.startswith("unreadable: ")
    assert items["checkpoint-000300"].bytes == 0
    import app.engine.components.checkpoints as ckpt

    real_check = ckpt._checkpoint_content_intact

    def check(folder):
        if Path(folder).name == "checkpoint-000200":
            raise PermissionError(13, "locked", folder)
        return real_check(folder)

    monkeypatch.setattr(ckpt, "_checkpoint_content_intact", check)
    protected = protected_folders(run, [items["checkpoint-000100"], items["checkpoint-000200"]], [])
    assert protected["checkpoint-000100"] == "resume"
    assert protected["checkpoint-000200"].startswith("unreadable: ")


def _trained_on(folder: Path, *names: str) -> None:
    config = {"datasets": [{"dataset_name": n} for n in names]}
    (folder / "training_state.json").write_text(json.dumps({"global_step": 1, "config": config}))


def test_a_run_is_listed_under_the_datasets_it_was_trained_on(tmp_path):
    run = tmp_path / "run1_dev"
    _trained_on(_state_dir(run / "checkpoint-000100"), "first")
    _trained_on(_state_dir(run / "checkpoint-000200"), "first", "second")
    edited = _ref("J1", "run1", tmp_path, 1.0, datasets=[{"dataset_name": "edited"}])
    runs = group_runs([edited], _resolve)
    items = scan_run_folder(run, {"run1"})
    recorded = read_recorded(run, items)
    assert recorded.datasets == {"first", "second"}
    assert run_datasets(runs[0], recorded.datasets) == ["first", "second"]
    assert run_datasets(runs[0], read_recorded(tmp_path / "none", []).datasets) == ["edited"]


def test_the_fallback_prefers_the_jobs_record(tmp_path):
    def ref(job_id, rows, stored=None):
        return JobRef(job_id, "completed", {"output_dir": str(tmp_path), "lora_name": "run1",
                                            "definition_id": "flux/dev", "datasets": [{"dataset_name": "B"}]},
                      1.0, stored_output_dir=stored, dataset_names=rows)

    assert run_datasets(group_runs([ref("J1", ("A",))], _resolve)[0]) == ["A"]
    assert run_datasets(group_runs([ref("J2", ())], _resolve)[0]) == ["B"]
    moved = {r.run_name: r for r in group_runs([ref("J3", ("A",), str(tmp_path / "old_dev"))], _resolve)}
    assert run_datasets(moved["old_dev"]) == ["A"]


def _record(folder: Path, lora: str, *datasets: str) -> None:
    config = {"lora_name": lora, "datasets": [{"dataset_name": d} for d in datasets]}
    (folder / "training_state.json").write_text(json.dumps({"global_step": 100, "config": config}))


def test_a_moved_dual_expert_job_keeps_its_prefix_from_the_record(tmp_path):
    run = tmp_path / "run1_dev"
    _record(_state_dir(run / "checkpoint-000100"), "run1", "A")
    for name in ("run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"):
        (run / name).write_bytes(b"x" * 100)
    moved = _ref("J1", "run2", tmp_path, 1.0, stored=str(run))
    folder = {r.run_name: r for r in group_runs([moved], _resolve)}["run1_dev"]
    assert run_prefixes(folder) == set()
    recorded = read_recorded(run, scan_run_folder(run, set()))
    assert recorded.prefixes == {"run1"}
    names = {i.name for i in scan_run_folder(run, run_prefixes(folder, recorded.prefixes))}
    assert names == {"checkpoint-000100", "run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"}


def test_a_linked_training_state_is_never_read(tmp_path, monkeypatch):
    run = tmp_path / "run1_dev"
    folder = _state_dir(run / "checkpoint-000100")
    (folder / "training_state.json").unlink()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"config": {"lora_name": "evil", "datasets": [{"dataset_name": "X"}]}}))
    make_link("symlink_file", folder / "training_state.json", outside)
    read = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (read.append(str(self)), real(self, *a, **k))[1])
    recorded = read_recorded(run, scan_run_folder(run, {"run1"}))
    assert recorded.datasets is None and recorded.prefixes == set()
    assert not [p for p in read if p.endswith("training_state.json")]


def test_an_unscored_pass_still_counts_for_the_order(tmp_path):
    _metrics(tmp_path / "r", {"step": 100, "mean": 0.5}, {"step": 300, "mean": None}, {"step": 200, "mean": 0.4})
    assert read_validation_records(tmp_path / "r").problem


@pytest.mark.parametrize("relative", [False, True])
def test_a_recorded_path_keeps_its_parent_steps_for_the_filesystem(tmp_path, monkeypatch, relative):
    """``..`` after a link is resolved by the filesystem, from the link's
    target (POSIX): never collapsed against the spelling before it. Windows
    collapses it itself before following a link, so there the path is."""
    from app.core.run_storage import inventory

    monkeypatch.setattr(inventory, "BACKEND_ROOT", tmp_path)
    spelled = os.path.join("out", "alias", "..", "checkpoint-000100")
    full = str(tmp_path / spelled)
    path = anchored(spelled if relative else full)
    assert path == (os.path.normpath(full) if os.name == "nt" else full)


@pytest.mark.skipif(os.name == "nt", reason="Windows collapses '..' before following a link, like this code")
def test_a_resume_target_through_a_link_and_a_parent_step_protects_the_real_folder(tmp_path):
    run = tmp_path / "disk" / "A"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    (run / "child").mkdir()
    (tmp_path / "out").mkdir()
    make_link("symlink_dir", tmp_path / "out" / "alias", run / "child")
    target = str(tmp_path / "out" / "alias" / ".." / "checkpoint-000100")
    ref = JobRef("J1", "pending", {"resume_from_checkpoint": target}, 1.0)
    assert protected_folders(run, scan_run_folder(run, set()), [ref]).get("checkpoint-000100") == "resume"
    from app.core.job_manager import JobManager

    assert run_key(str(run)) in JobManager._folder_keys({"output_dir": str(tmp_path), "resume_from_checkpoint": target})


def test_relative_paths_in_records_are_the_backend_roots(tmp_path, monkeypatch):
    from app.core.run_storage import inventory

    monkeypatch.setattr(inventory, "BACKEND_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path / "..")
    run = tmp_path / "outputs" / "run1_dev"
    _state_dir(run / "checkpoint-000100")
    _state_dir(run / "checkpoint-000200")
    ref = JobRef("J1", "completed", {"resume_from_checkpoint": os.path.join("outputs", "run1_dev", "checkpoint-000100")},
                 1.0, stored_output_dir=str(run), lora_files=(os.path.join("outputs", "run1_dev", "old_000100.safetensors"),))
    folder = group_runs([ref], lambda r: [(r.stored_output_dir, str(tmp_path / "outputs"), False)])[0]
    assert run_prefixes(folder) == {"old"}
    assert protected_folders(run, scan_run_folder(run, set()), [ref]).get("checkpoint-000100") == "resume"
