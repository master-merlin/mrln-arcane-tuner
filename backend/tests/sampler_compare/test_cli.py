"""`backend/scripts/compare_samplers.py`: the dry run, the report-only mode, the exit codes."""
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.sampler_compare import isolation, plan, report, runner
from app.core.sampler_compare.telemetry import Card

from .conftest import SEEDED, fake_facts, write_config

SCRIPT = plan.BACKEND / "scripts" / "compare_samplers.py"
EXAMPLE = plan.BACKEND / "scripts" / "compare_samplers.example.json"
sys.path.insert(0, str(SCRIPT.parent))
import compare_samplers as cli  # noqa: E402


def _config(world, **changes):
    changes.setdefault("port", world.port)
    return str(write_config(world.root, **changes))


def _no_children(world):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run started a child")

    return world.seams(backend_argv=refuse, trainer_argv=refuse)


def test_the_example_config_loads(world, capsys):
    c = plan.load_comparison(EXAMPLE)
    assert c.arms == {
        "uniform": {"timestep_sampling": "uniform"},
        "logit_normal": {"timestep_sampling": "logit_normal", "logit_normal_mu": 0.0, "logit_normal_sigma": 1.0},
        "radc": {"timestep_sampling": "radc", "radc_start": 0.9, "radc_end": 0.3, "radc_width": 0.5,
                 "radc_res_influence": 0.15, "radc_uniform_prob": 0.0},
        "two_phase": {"noise_sampler": "two_phase"},
        "family_default": {},
    }
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    copy = world.root / "example.json"
    copy.write_text(json.dumps({**example, "work_dir": str(world.root / "work"), "port": world.port}),
                    encoding="utf-8")
    assert cli.main([str(copy), "--dry-run"], seams=_no_children(world)) == 1
    out = capsys.readouterr().out
    assert "no job" in out and example["reference_job"] in out


def test_a_dry_run_starts_no_process(world, capsys):
    assert cli.main([_config(world), "--dry-run"], seams=_no_children(world)) == 0
    out = capsys.readouterr().out
    assert "uniform_s42, radc_s42, uniform_s43, radc_s43" in out
    assert "radc: timestep_sampling radc from the arm" in out
    assert f"port {world.port}: free" in out
    assert "copy plan:" in out and str(world.dataset) in out
    assert out.rstrip().endswith("dry run: OK")
    assert world.backend_starts == 0 and world.trainer_starts == 0


def test_a_dry_run_names_every_problem_and_exits_one(world, capsys):
    world.card = Card(1000, 40.0, 100.0, 450.0)
    owner = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    owner.bind(("127.0.0.1", world.port))
    owner.listen()
    try:
        assert cli.main([_config(world), "--dry-run"], seams=_no_children(world)) == 1
    finally:
        owner.close()
    out = capsys.readouterr().out
    assert f"port {world.port} is already taken" in out
    assert "the power limit reads 450 W, not 500 W" in out
    assert out.rstrip().endswith("dry run: PROBLEMS above")


def test_a_dry_run_names_a_missing_reference_job(world, capsys):
    assert cli.main([_config(world, reference_job="no-such-job"), "--dry-run"], seams=_no_children(world)) == 1
    out = capsys.readouterr().out
    assert "no job" in out and "no-such-job" in out


def test_a_dry_run_refuses_a_reference_job_of_two_datasets(world, capsys):
    two = {**world.base, "datasets": [{"dataset_name": "Cars"}, {"dataset_name": "Other"}]}
    world.write_db(extra_jobs={"job-2": two})
    assert cli.main([_config(world, reference_job="job-2"), "--dry-run"], seams=_no_children(world)) == 1
    assert "2 dataset entries, not one" in capsys.readouterr().out


def test_a_reference_job_of_two_datasets_is_refused_before_the_facts_even_with_a_dataset_given(world, capsys):
    two = {**world.base, "datasets": [{"dataset_name": "Cars"}, {"dataset_name": "Other"}]}
    world.write_db(extra_jobs={"job-2": two})
    seams = _no_children(world)
    asked = []
    seams.facts = lambda *args: asked.append(args)
    assert cli.main([_config(world, reference_job="job-2", dataset="Cars"), "--dry-run"], seams=seams) == 1
    assert "2 dataset entries, not one" in capsys.readouterr().out
    assert asked == []


def test_a_dry_run_says_whether_downloads_are_allowed(world, capsys):
    cli.main([_config(world), "--dry-run"], seams=_no_children(world))
    assert "downloads off" in capsys.readouterr().out
    cli.main([_config(world, allow_downloads=True), "--dry-run"], seams=_no_children(world))
    out = capsys.readouterr().out
    assert "downloads on" in out and "the shared weight cache" in out and "is written to" in out


def test_a_dry_run_names_finished_runs_it_would_refuse(world, capsys):
    path = _config(world)
    c = plan.load_comparison(path)
    world.place_all(c)
    world.set_base(learning_rate=0.0002)
    assert cli.main([path, "--dry-run"], seams=_no_children(world)) == 1
    out = capsys.readouterr().out
    assert "uniform_s42" in out and "config.learning_rate" in out


def test_the_dry_run_shows_the_seeded_table_and_the_baseline(world, capsys):
    world.seed_table = [0.1] * 4 + [0.15] * 4
    path = _config(world, arms={"family": {}, "seeded": SEEDED}, baseline="family")
    assert cli.main([path, "--dry-run"], seams=_no_children(world)) == 0
    out = capsys.readouterr().out
    arm = next(line for line in out.splitlines() if line.startswith("arm seeded:"))
    assert f"band_table {[0.1] * 4 + [0.15] * 4} from the family's band shares" in arm
    assert "baseline: family" in out.splitlines()


def test_the_dry_run_refuses_a_controller_arm_that_misses_a_setting(world, capsys):
    from app.core.sampler_compare import facts as facts_module

    def product_facts(definition_id, arms, env, context):  # the product's own checks, as its child runs them
        try:
            return facts_module.facts_here(definition_id, arms, context)
        except facts_module.Refused as exc:
            raise RuntimeError(str(exc)) from None

    ctrl = {"noise_sampler": "band_table", "band_table": [0.125] * 8, "radc_controller_enabled": True}
    path = _config(world, arms={"family": {}, "ctrl": ctrl}, baseline="family",
                   validation={"every": 500, "noise_draws": 1, "holdout_fraction": 0.3, "split_seed": 0})
    seams = _no_children(world)
    seams.facts = product_facts
    assert cli.main([path, "--dry-run"], seams=seams) == 1
    problems = [line for line in capsys.readouterr().out.splitlines() if line.startswith("PROBLEM:")]
    assert len(problems) == 1
    assert "radc_controller_enabled needs validation_noise_draws of 2 or more" in problems[0]
    assert problems[0].startswith("PROBLEM: the comparison can't train ")
    assert world.backend_starts == 0 and world.trainer_starts == 0


def _tree(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in sorted(folder.rglob("*"))}


def test_a_dry_run_over_finished_runs_writes_nothing_into_the_work_folder(world, capsys):
    path = _config(world)
    c = plan.load_comparison(path)
    world.place_all(c)
    assert not (c.work_dir / "comparison.json").exists()
    envs = []

    def facts(definition_id, arms, env, context):
        envs.append(env)
        return fake_facts(definition_id, arms, env, context)

    seams = _no_children(world)
    seams.facts = facts
    before = _tree(c.work_dir)
    assert cli.main([path, "--dry-run"], seams=seams) == 0
    assert "uniform_s42: finished earlier; reused" in capsys.readouterr().out
    assert _tree(c.work_dir) == before
    assert envs and all(not Path(envs[0][name]).is_relative_to(c.work_dir) for name in isolation.ISOLATED_PATHS)


def _raises(error):
    def fail(*args, **kwargs):
        raise error

    return fail


@pytest.mark.parametrize(
    ("target", "error"),
    [("run_one", RuntimeError("process 7 survived a kill for 30 s")),
     ("write_report", PermissionError(13, "report.json is locked"))],
    ids=["a-run", "the-report"],
)
def test_a_failure_past_the_checks_exits_one_with_the_reason(world, capsys, monkeypatch, target, error):
    monkeypatch.setattr(runner if target == "run_one" else report, target, _raises(error))
    path = _config(world)
    assert cli.main([path], seams=world.seams()) == 1
    out = capsys.readouterr().out
    assert str(error) in out
    c = plan.load_comparison(path)
    if target == "run_one":
        assert str(error) in json.loads((c.work_dir / "report.json").read_text(encoding="utf-8"))["queue_stop"]


def test_a_bad_config_exits_two_with_the_reason(world, capsys):
    bad = world.root / "bad.json"
    bad.write_text(json.dumps({"version": 1}), encoding="utf-8")
    assert cli.main([str(bad)], seams=_no_children(world)) == 2
    assert "lacks the key 'name'" in capsys.readouterr().err


def test_report_only_trains_nothing(world):
    path = _config(world)
    c = plan.load_comparison(path)
    world.place_all(c)
    assert cli.main([path, "--report-only"], seams=_no_children(world)) == 0
    out = json.loads((c.work_dir / "report.json").read_text(encoding="utf-8"))
    assert len(out["pairs"]) == 1 and out["queue_stop"] is None


def test_the_exit_code_is_one_when_the_queue_stopped(world):
    world.card = Card(1000, 40.0, 100.0, 450.0)
    path = _config(world)
    assert cli.main([path], seams=world.seams()) == 1
    c = plan.load_comparison(path)
    out = json.loads((c.work_dir / "report.json").read_text(encoding="utf-8"))
    assert "the power limit reads 450 W" in out["queue_stop"]
    assert world.trainer_starts == 0


def _tree(folder):
    """Path -> (bytes, mtime), None for a folder; the held lock file (unreadable on Windows) by its size."""
    def content(p):
        if p.name == runner.LOCK_FILE:
            return p.stat().st_size, p.stat().st_mtime_ns
        return (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None

    return {p.relative_to(folder).as_posix(): content(p) for p in sorted(folder.rglob("*"))} if folder.exists() else {}


@pytest.mark.parametrize("flags", [[], ["--report-only"], ["--dry-run"]])
def test_a_launch_beside_a_running_comparison_exits_one_and_moves_nothing(world, capsys, flags):
    path = _config(world)
    c = plan.load_comparison(path)
    world.place_all(c, skip={"uniform_s42"})
    code = ("import sys, time; sys.path.insert(0, sys.argv[1])\n"
            "from app.core.sampler_compare import plan, runner\n"
            "with runner.work_lock(plan.load_comparison(sys.argv[2])):\n"
            "    print('locked', flush=True); time.sleep(120)\n")
    child = subprocess.Popen([sys.executable, "-c", code, str(plan.BACKEND), path], stdout=subprocess.PIPE,
                             text=True, cwd=world.root)
    try:
        assert child.stdout.readline().strip() == "locked"
        before = _tree(c.work_dir)
        assert cli.main([path, *flags], seams=_no_children(world)) == 1
        assert _tree(c.work_dir) == before
    finally:
        child.kill()
        child.wait(timeout=30)
    assert "another comparison is running in" in capsys.readouterr().out


def test_a_dry_run_takes_no_lock_and_writes_nothing(world):
    path = _config(world)
    c = plan.load_comparison(path)
    assert cli.main([path, "--dry-run"], seams=_no_children(world)) == 0
    assert not c.work_dir.exists()


@pytest.mark.parametrize("flags", [["--dry-run"], ["--dry-run", "--report-only"]])
def test_the_script_runs_from_any_working_directory(tmp_path, flags):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    done = subprocess.run([sys.executable, str(SCRIPT), str(bad), *flags], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
