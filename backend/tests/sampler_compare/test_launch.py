"""The launch and the dry run in the package: what the script and a family matrix share."""
import json

from app.core.sampler_compare import launch, report

from .conftest import end, hold_lock, no_children, tree


def test_run_returns_the_report_it_wrote(world):
    c = world.comparison()
    world.place_all(c)
    outcome = launch.run(c, world.seams(), report_only=False)
    assert outcome.code == 0 and outcome.stop is None
    assert outcome.report == json.loads((c.work_dir / "report.json").read_text(encoding="utf-8"))
    assert outcome.line.endswith(f"report: {c.work_dir / 'report.txt'}")
    assert world.trainer_starts == 0


def test_run_gives_no_report_when_the_report_write_fails(world, monkeypatch):
    c = world.comparison()
    world.place_all(c)
    c.work_dir.mkdir(parents=True, exist_ok=True)
    (c.work_dir / "report.json").write_text(json.dumps({"older": True}), encoding="utf-8")

    def fail(*args, **kwargs):
        raise PermissionError(13, "report.json is locked")

    monkeypatch.setattr(report, "write_report", fail)
    outcome = launch.run(c, world.seams(), report_only=True)
    assert outcome.report is None and outcome.code == 1
    assert "report.json is locked" in outcome.stop


def test_run_on_a_busy_work_folder_touches_nothing(world):
    c = world.comparison()
    world.place_all(c, skip={"uniform_s42"})
    child = hold_lock(c.work_dir, world.root)
    try:
        before = tree(c.work_dir)
        outcome = launch.run(c, no_children(world), report_only=False)
        assert tree(c.work_dir) == before
    finally:
        end(child)
    assert outcome.code == 1 and outcome.report is None
    assert outcome.stop.startswith("another comparison is running in")
