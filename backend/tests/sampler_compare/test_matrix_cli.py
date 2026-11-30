"""`backend/scripts/compare_sampler_families.py`: the matrix's dry run, its exit codes, its example."""
import json
import subprocess
import sys

import pytest

from app.core.sampler_compare import matrix, matrix_report, plan
from app.core.sampler_compare.telemetry import Card
from app.engine.models.registry import ModelRegistry, registry

from .conftest import DEFINITION, DEFINITION_2, FAMILY, FAMILY_2, end, hold_lock, no_children, tree

SCRIPT = plan.BACKEND / "scripts" / "compare_sampler_families.py"
EXAMPLE = plan.BACKEND / "scripts" / "compare_sampler_families.example.json"
sys.path.insert(0, str(SCRIPT.parent))
import compare_sampler_families as cli  # noqa: E402

MOSS = {"family": FAMILY, "reference_job": "job-1", "dataset": "Cars"}
FLUX = {"family": FAMILY_2, "reference_job": "job-2", "dataset": "Cars"}


def _lines(capsys):
    return capsys.readouterr().out.splitlines()


# ── The dry run ─────────────────────────────────────────────────────────────


def test_a_matrix_dry_run_starts_no_process_and_writes_nothing(two, capsys):
    path = two.matrix()
    assert cli.main([str(path), "--dry-run"], seams=no_children(two)) == 0
    lines = _lines(capsys)
    queues = [line for line in lines if line.startswith("queue (6 runs): ")]
    assert len(queues) == 2
    assert queues[0].endswith("family_s42, seeded_s42, ctrl_s42, family_s43, seeded_s43, ctrl_s43")
    assert lines[-1] == "matrix dry run: OK"
    assert not matrix.load_matrix(path).work_dir.exists()
    assert two.backend_starts == 0 and two.trainer_starts == 0


def test_the_dry_run_names_every_family_problem_and_exits_one(two, capsys):
    path = two.matrix(families=[MOSS, {**FLUX, "reference_job": "job-1"}])
    assert cli.main([str(path), "--dry-run"], seams=no_children(two)) == 1
    lines = _lines(capsys)
    problems = [line for line in lines if line.startswith("PROBLEM:")]
    assert problems == [f"PROBLEM: family {FAMILY_2}: the reference job job-1 trains the family '{FAMILY}', "
                        f"not '{FAMILY_2}'"]
    assert f"comparison cmp-{FAMILY}: work folder {matrix.load_matrix(path).families[0].comparison.work_dir}" in lines
    assert sum(line.startswith("queue (6 runs): ") for line in lines) == 2
    assert lines[-1] == "matrix dry run: PROBLEMS above"


def test_the_dry_run_names_the_runs_and_the_minutes_the_limits_allow(two, capsys):
    path = two.matrix(families=[MOSS, FLUX, {"family": "sdxl", "reference_job": None}])
    assert cli.main([str(path), "--dry-run"], seams=no_children(two)) == 0
    lines = _lines(capsys)
    assert "family sdxl: unsupported (no reference job)" in lines
    assert "matrix: 12 runs, up to 1440 minutes by limits.run_minutes" in lines


def test_a_dry_run_with_every_family_unsupported_is_ok(two, capsys):
    path = two.matrix(families=[{"family": "sdxl", "reference_job": None}])
    assert cli.main([str(path), "--dry-run"], seams=no_children(two)) == 0
    lines = _lines(capsys)
    assert "matrix: 0 runs, up to 0 minutes by limits.run_minutes" in lines
    assert lines[-1] == "matrix dry run: OK"


# ── A run ───────────────────────────────────────────────────────────────────


def test_the_exit_codes(two, capsys):
    families = [MOSS, FLUX, {"family": "sdxl", "reference_job": None}]
    path = two.matrix(families=families)
    two.place_matrix(path)
    assert cli.main([str(path)], seams=no_children(two)) == 0
    assert two.trainer_starts == 0
    two.card = Card(1000, 40.0, 100.0, 450.0)
    stopped = two.matrix(families=families, work_dir=str(two.root / "fresh"))  # nothing finished there
    assert cli.main([str(stopped)], seams=two.seams()) == 1
    assert two.trainer_starts == 0
    out = json.loads((matrix.load_matrix(stopped).work_dir / "family_matrix.json").read_text(encoding="utf-8"))
    assert [row["verdict"] for row in out["families"]] == ["no verdict", "no verdict", "unsupported"]
    assert "the power limit reads 450 W" in out["families"][0]["reason"]
    capsys.readouterr()
    bad = two.root / "bad.json"
    bad.write_text(json.dumps({"version": 1}), encoding="utf-8")
    assert cli.main([str(bad)], seams=no_children(two)) == 2
    assert capsys.readouterr().err.startswith("compare_sampler_families: ")


def test_report_only_trains_nothing_and_writes_the_matrix(two, capsys):
    path = two.matrix()
    m = two.place_matrix(path)
    assert cli.main([str(path), "--report-only"], seams=no_children(two)) == 0
    out = json.loads((m.work_dir / "family_matrix.json").read_text(encoding="utf-8"))
    assert [row["verdict"] for row in out["families"]] == ["default kept", "default kept"]
    assert (m.work_dir / "family_matrix.txt").exists()
    assert f"report: {m.work_dir / 'family_matrix.txt'}" in _lines(capsys)


def test_a_matrix_writes_only_under_its_work_folder(world):
    path = world.matrix(families=[MOSS])
    m = matrix.load_matrix(path)

    def outside():
        return tree(world.root, keep=lambda p: not p.resolve().is_relative_to(m.work_dir))

    before = outside()
    assert cli.main([str(path)], seams=world.seams()) == 0
    assert world.trainer_starts == 6
    assert outside() == before


def test_the_script_runs_from_any_working_directory(tmp_path):
    # Every mode loads the config first (``load_matrix``): one start covers them all.
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    done = subprocess.run([sys.executable, str(SCRIPT), str(bad), "--dry-run"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert done.stderr.startswith("compare_sampler_families: ")


@pytest.mark.parametrize("flags", [[], ["--report-only"]])
def test_a_matrix_start_beside_a_running_one_exits_one_and_writes_nothing(two, capsys, flags):
    path = two.matrix()
    m = two.place_matrix(path)
    child = hold_lock(m.work_dir, two.root)
    try:
        before = tree(m.work_dir)
        assert cli.main([str(path), *flags], seams=no_children(two)) == 1
        assert tree(m.work_dir) == before
    finally:
        end(child)
    assert any(line.startswith("stopped: another family matrix is running in") for line in _lines(capsys))


def test_a_failure_writing_the_matrix_exits_one_with_the_reason(two, capsys, monkeypatch):
    def locked(m, rows):
        raise PermissionError(13, "family_matrix.json is locked")

    monkeypatch.setattr(matrix_report, "write_matrix", locked)
    path = two.matrix()
    two.place_matrix(path)
    assert cli.main([str(path)], seams=no_children(two)) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines()[-1] == "stopped: PermissionError: [Errno 13] family_matrix.json is locked"
    assert "Traceback" not in captured.out + captured.err


# ── The example ─────────────────────────────────────────────────────────────


def test_the_matrix_example_config_loads(world):
    m = matrix.load_matrix(EXAMPLE)
    assert m.settings["arms"] == {
        "family_default": {},
        "band_table": {"noise_sampler": "band_table", "band_table_seed": "family"},
        "controller": {"noise_sampler": "band_table", "band_table_seed": "family", "radc_controller_enabled": True},
    }
    assert m.settings["baseline"] == "family_default"
    assert len([f for f in m.families if f.reference_job is None]) == 1
    assert all(f.comparison.family == f.name for f in m.families if f.comparison is not None)


def test_the_example_names_only_families_the_registry_has():
    registry.load_definitions(ModelRegistry._central_definitions_dir())
    known = {d.family for d in ModelRegistry._definitions.values()}
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert {entry["family"] for entry in example["families"]} <= known
    assert ModelRegistry.get_definition(DEFINITION).family == FAMILY
    assert ModelRegistry.get_definition(DEFINITION_2).family == FAMILY_2
