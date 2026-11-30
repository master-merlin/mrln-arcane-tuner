"""``family_matrix.json`` and ``family_matrix.txt``: one row per family, negative results listed."""
import json
import os
import subprocess
import sys

import pytest

from app.core.sampler_compare import isolation, matrix, matrix_report, plan, report, runner

from .conftest import DEFINITION, DEFINITION_2, FAMILY, FAMILY_2, tree

SCRIPT = plan.BACKEND / "scripts" / "compare_sampler_families.py"


@pytest.fixture
def placed(two):
    """A matrix of two families whose runs are all on disk, finished."""
    return two, two.place_matrix(two.matrix())


def _seams_for(world):
    return lambda c: world.seams()


def _read(m):
    return (json.loads((m.work_dir / "family_matrix.json").read_text(encoding="utf-8")),
            (m.work_dir / "family_matrix.txt").read_text(encoding="utf-8"))


def _lock_is_free(folder):
    """No process holds ``folder``'s lock, this one included (its hold is released, not kept)."""
    assert os.path.realpath(folder) not in runner._HELD
    assert runner.folder_lock_problem(folder, "busy") is None


# ── One owner of the matrix files ───────────────────────────────────────────


def test_a_second_matrix_started_while_the_report_is_written_is_refused(placed, monkeypatch):
    world, m = placed
    write_json = isolation.write_json
    tried = []

    def wrapped(path, content):
        if path.name == "family_matrix.json":
            before = tree(m.work_dir)
            done = subprocess.run([sys.executable, str(SCRIPT), str(world.root / "matrix.json"), "--report-only"],
                                  cwd=world.root, capture_output=True, text=True, timeout=120)
            tried.append((done.returncode, "another family matrix is running in" in done.stdout,
                          tree(m.work_dir) == before))
        write_json(path, content)

    monkeypatch.setattr(isolation, "write_json", wrapped)
    assert matrix_report.run_and_write(m, _seams_for(world), report_only=True)[0] == 0
    assert tried == [(1, True, True)]
    out, text = _read(m)
    assert [row["family"] for row in out["families"]] == [FAMILY, FAMILY_2]
    assert text.startswith("Family matrix cmp: 0 candidate, 2 default kept, 0 no verdict, 0 unsupported")


def test_the_lock_is_free_once_both_files_are_written(placed, monkeypatch):
    world, m = placed
    matrix_report.run_and_write(m, _seams_for(world), report_only=True)
    _lock_is_free(m.work_dir)

    def fail(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(isolation, "write_bytes", fail)
    with pytest.raises(OSError, match="disk full"):
        matrix_report.run_and_write(m, _seams_for(world), report_only=True)
    monkeypatch.undo()
    _lock_is_free(m.work_dir)


# ── The text ────────────────────────────────────────────────────────────────


def _row(family, verdict, reason, arms=None, candidates=(), job="job-1"):
    return {"family": family, "reference_job": job, "model": None if job is None else DEFINITION, "verdict": verdict,
            "reason": reason, "candidates": list(candidates), "arms": arms or {}, "floor": 0.0005, "samplers": {},
            "queue_stop": None, "report": None}


_WITHIN = "within the noise floor"


def _matrix(tmp_path):
    return matrix.Matrix("cmp", (), {}, tmp_path / "matrix")


def test_the_matrix_report_lists_candidates_negative_results_and_unsupported(tmp_path):
    rows = [
        _row("flux3", "candidate", "seeded beat the family default by more than the noise floor",
             {"seeded": {"verdict": "candidate", "reason": "beats", "gap": -0.02}}, candidates=["seeded"]),
        _row("moss_image", "default kept", "no arm beats the family default by more than the noise floor",
             {"seeded": {"verdict": "not a candidate", "reason": _WITHIN, "gap": 0.0001},
              "ctrl": {"verdict": "not a candidate", "reason": _WITHIN, "gap": 0.0001}}),
        _row("wan", "no verdict", "ctrl_s42: the trainer exited with 1"),
        _row("sdxl", "unsupported", "no reference job", job=None),
    ]
    m = _matrix(tmp_path)
    code, headline = matrix_report.write_matrix(m, rows)
    assert code == 1
    out, text = _read(m)
    assert headline == text.splitlines()[0]
    assert out["counts"] == {"candidate": 1, "default kept": 1, "no verdict": 1, "unsupported": 1}
    lines = text.splitlines()
    assert lines[0] == "Family matrix cmp: 1 candidate, 1 default kept, 1 no verdict, 1 unsupported"
    negative = lines.index("Negative results:")
    undecided = lines.index("No verdict:")
    unsupported = lines.index("Unsupported:")
    assert lines.index("Candidates:") < negative < undecided < unsupported
    section = lines[negative + 1:undecided]
    assert any(line.startswith("  moss_image") and "default kept" in line for line in section)
    assert f"    seeded: not a candidate ({_WITHIN}, gap +0.00010)" in section
    assert f"    ctrl: not a candidate ({_WITHIN}, gap +0.00010)" in section
    assert lines[undecided + 1:unsupported] == [f"  wan ({DEFINITION}): no verdict: ctrl_s42: the trainer exited with 1", ""]
    assert lines[unsupported + 1] == "  sdxl: no reference job"


def test_a_family_whose_queue_stopped_after_a_candidate_arm_shows_under_no_verdict_with_its_arms(tmp_path):
    arms = {"seeded": {"verdict": "candidate", "reason": "beats", "gap": -0.02},
            "ctrl": {"verdict": "no verdict", "reason": "ctrl_s43 did not finish", "gap": None}}
    rows = [_row("flux3", "no verdict", "ctrl_s43: the trainer exited with 1", arms)]
    m = _matrix(tmp_path)
    matrix_report.write_matrix(m, rows)
    out, text = _read(m)
    lines = text.splitlines()
    undecided = lines.index("No verdict:")
    section = lines[undecided + 1:lines.index("Unsupported:")]
    assert section[0] == f"  flux3 ({DEFINITION}): no verdict: ctrl_s43: the trainer exited with 1"
    assert section[1:-1] == report.arm_lines(arms, "    ") and len(section) == 4
    assert lines[lines.index("Negative results:") + 1] == "  none"
    assert out["families"] == rows


def test_an_empty_section_says_none(tmp_path):
    rows = [_row("moss_image", "default kept", "no arm beats the family default",
                 {"seeded": {"verdict": "not a candidate", "reason": _WITHIN, "gap": 0.0001}})]
    m = _matrix(tmp_path)
    assert matrix_report.write_matrix(m, rows)[0] == 0
    lines = _read(m)[1].splitlines()
    assert lines[lines.index("Candidates:") + 1] == "  none"
    assert lines[lines.index("Unsupported:") + 1] == "  none"


def test_the_matrix_json_keeps_config_order_and_the_reports_verdicts(placed):
    world, m = placed
    assert matrix_report.run_and_write(m, _seams_for(world), report_only=True)[0] == 0
    out, _ = _read(m)
    assert out["version"] == 1 and out["name"] == "cmp" and out["settings"] == m.settings
    rows = out["families"]
    assert [row["family"] for row in rows] == [FAMILY, FAMILY_2]
    assert [row["model"] for row in rows] == [DEFINITION, DEFINITION_2] and DEFINITION != DEFINITION_2
    for row, family in zip(rows, m.families, strict=True):
        report = json.loads((family.comparison.work_dir / "report.json").read_text(encoding="utf-8"))
        assert row["arms"] == report["promotion"]["arms"]
        assert row["report"] == str(family.comparison.work_dir / "report.json")
        assert row["verdict"] == "default kept"
        assert "from the family's band shares" in row["samplers"]["seeded"]


def test_the_matrix_files_are_written_through_a_fresh_file(tmp_path, monkeypatch):
    m = _matrix(tmp_path)
    rows = [_row("sdxl", "unsupported", "no reference job", job=None)]
    matrix_report.write_matrix(m, rows)
    earlier = (m.work_dir / "family_matrix.json").read_bytes()

    def failing_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        matrix_report.write_matrix(m, [_row("wan", "no verdict", "x")])
    monkeypatch.undo()
    assert (m.work_dir / "family_matrix.json").read_bytes() == earlier
    assert not [p.name for p in m.work_dir.iterdir() if p.name.endswith(".tmp")]
    assert runner.LOCK_FILE not in [p.name for p in m.work_dir.iterdir()]
