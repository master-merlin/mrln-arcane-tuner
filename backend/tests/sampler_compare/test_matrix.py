"""The family matrix: its config, each family's comparison, the walk over the families and the row
each family's report folds into."""
import json
import subprocess
import sys

import psutil
import pytest

from app.core.sampler_compare import facts as facts_module
from app.core.sampler_compare import launch, matrix, plan, promotion, runner

from .conftest import (DEFINITION, DEFINITION_2, FAMILY, FAMILY_2, MATRIX, SEEDED_ARMS, end, hold_lock,
                       no_children, started_pids)


def _families(**second):
    return [{"family": FAMILY, "reference_job": "job-1", "dataset": "Cars"},
            {"family": FAMILY_2, "reference_job": "job-2", "dataset": "Cars", **second}]


# ── The config ──────────────────────────────────────────────────────────────


def test_place_finished_places_a_run_of_the_reference_jobs_own_model(two):
    c = two.comparison(reference_job="job-2", family=FAMILY_2, arms=SEEDED_ARMS, baseline="family")
    folder = two.place_finished(c, "family", 42)
    assert folder == runner.run_dir(c, "family_s42", DEFINITION_2)
    assert folder != runner.run_dir(c, "family_s42", DEFINITION)
    prepared = runner.prepare(c, two.seams(), copy=False)
    assert runner.existing_run(c, "family_s42", folder, prepared.requested["family_s42"], prepared.manifest,
                               record=False) == ("reuse", None)


def _refused(world, text, **changes):
    with pytest.raises(plan.ConfigError) as refused:
        matrix.load_matrix(world.matrix(**changes))
    assert text in str(refused.value)


def test_a_matrix_needs_a_baseline(two):
    _refused(two, "baseline", baseline=None)
    path = two.matrix()
    given = json.loads(path.read_text(encoding="utf-8"))
    del given["baseline"]
    path.write_text(json.dumps(given), encoding="utf-8")
    with pytest.raises(plan.ConfigError, match="baseline"):
        matrix.load_matrix(path)


def test_a_family_listed_twice_is_refused(two):
    _refused(two, f"family '{FAMILY_2}' repeats", families=_families() + [{"family": FAMILY_2, "reference_job": None}])


@pytest.mark.parametrize("name", ["../x", "a b", "Flux3", "a" * 33])
def test_a_family_name_that_is_no_plain_name_is_refused(two, name):
    _refused(two, repr(name), families=[{"family": name, "reference_job": "job-1"}])


def test_an_unknown_family_key_is_refused(two):
    _refused(two, "port", families=_families(port=9000))


def test_a_matrix_with_no_family_is_refused(two):
    _refused(two, "families", families=[])


def test_a_matrix_name_too_long_for_its_longest_family_is_refused_naming_the_limit(two):
    name = "m" * 59
    with pytest.raises(plan.ConfigError) as refused:
        matrix.load_matrix(two.matrix(name=name, families=[{"family": "minimax_h3_image", "reference_job": None}]))
    assert str(refused.value) == (f"the matrix name {name!r} is 59 characters; each family's comparison is named "
                                  "<name>-<family>, and with the family 'minimax_h3_image' that passes 64: "
                                  "give a matrix name of 47 characters or fewer")
    assert matrix.load_matrix(two.matrix(name="m" * 47, families=[{"family": "minimax_h3_image",
                                                                    "reference_job": None}])).name == "m" * 47


def test_a_refusal_of_a_familys_comparison_names_the_family(two):
    path = two.matrix(families=_families(steps=0))
    with pytest.raises(plan.ConfigError) as refused:
        matrix.load_matrix(path)
    assert str(refused.value) == f"{path} family {FAMILY_2}: steps must be a positive integer, not 0"


def test_a_shared_key_is_checked_even_when_no_family_has_a_reference_job(two):
    _refused(two, "two or more seeds", seeds=[42], families=[{"family": FAMILY, "reference_job": None}])


# ── Each family's comparison ────────────────────────────────────────────────


def test_each_family_gets_its_own_comparison(two):
    m = matrix.load_matrix(two.matrix(families=_families(steps=300)))
    assert [f.name for f in m.families] == [FAMILY, FAMILY_2]
    first, second = (f.comparison for f in m.families)
    assert (first.name, second.name) == (f"cmp-{FAMILY}", f"cmp-{FAMILY_2}")
    assert first.work_dir == m.work_dir / "families" / FAMILY
    assert second.work_dir == m.work_dir / "families" / FAMILY_2
    assert (first.family, second.family) == (FAMILY, FAMILY_2)
    assert (first.reference_job, second.reference_job) == ("job-1", "job-2")
    assert (first.steps, second.steps) == (2000, 300)
    assert first.port == second.port == two.port
    assert first.baseline == second.baseline == "family"
    assert first.arms == second.arms == SEEDED_ARMS


def test_a_family_without_a_reference_job_has_no_comparison(two):
    m = matrix.load_matrix(two.matrix(families=[*_families(), {"family": "sdxl", "reference_job": None}]))
    assert m.families[2] == matrix.Family("sdxl", None, None)


def test_the_default_work_folder(two):
    path = two.matrix()
    given = json.loads(path.read_text(encoding="utf-8"))
    del given["work_dir"]
    path.write_text(json.dumps(given), encoding="utf-8")
    m = matrix.load_matrix(path)
    assert m.work_dir == plan.BACKEND / "outputs" / "sampler_compare_matrix" / "cmp"
    assert m.families[0].comparison.work_dir == m.work_dir / "families" / FAMILY


def test_a_family_of_the_matrix_asks_for_the_identities_its_own_comparison_file_asks_for(two):
    m = matrix.load_matrix(two.matrix())
    from_matrix = m.families[1].comparison
    shared = {key: MATRIX[key] for key in ("arms", "baseline", "seeds", "steps", "validation", "limits")}
    alone = two.comparison(**shared, name=f"cmp-{FAMILY_2}", reference_job="job-2", family=FAMILY_2,
                           dataset="Cars", work_dir=str(from_matrix.work_dir))
    assert alone == from_matrix
    seams = two.seams()
    assert (runner.prepare(from_matrix, seams, copy=False).requested
            == runner.prepare(alone, seams, copy=False).requested)


# ── One row per family ──────────────────────────────────────────────────────


def _arm(verdict, reason="r", gap=None):
    return {"verdict": verdict, "reason": reason, "gap": gap}


def _outcome(arms=None, queue_stop=None, report=True, stop=None):
    written = None
    if report:
        written = {"settings": {"model": DEFINITION}, "queue_stop": queue_stop, "runs": [],
                   "promotion": {"baseline": "family", "floor": 0.0005, "arms": arms or {}}}
    return launch.Outcome("line", stop if stop is not None else queue_stop, written, 0)


_C = promotion.CANDIDATE
_N = promotion.NOT_CANDIDATE
_V = promotion.NO_VERDICT


@pytest.mark.parametrize(
    ("job", "outcome", "expected"),
    [
        (None, None, ("unsupported", "no reference job", [])),
        ("job-1", _outcome(report=False, stop="x"), ("no verdict", "x", [])),
        ("job-1", _outcome({"seeded": _arm(_C, gap=-0.02), "ctrl": _arm(_V)}, queue_stop="ctrl_s42: exit 1"),
         ("no verdict", "ctrl_s42: exit 1", [])),
        ("job-1", _outcome({"seeded": _arm(_C, gap=-0.02), "ctrl": _arm(_V)}), ("candidate", None, ["seeded"])),
        ("job-1", _outcome({"seeded": _arm(_N), "ctrl": _arm(_V, "r")}), ("no verdict", "ctrl: r", [])),
        ("job-1", _outcome({"seeded": _arm(_N), "ctrl": _arm(_N)}), ("default kept", None, [])),
        ("job-1", _outcome({}), ("no verdict", "the report holds no arm's promotion verdict", [])),
    ],
    ids=["no-job", "no-report", "queue-stop", "candidate", "arm-no-verdict", "default-kept", "no-arms"],
)
def test_every_path_to_a_family_verdict(world, job, outcome, expected):
    c = None if job is None else world.comparison(arms=SEEDED_ARMS, baseline="family", family=FAMILY)
    row = matrix.family_row(matrix.Family(FAMILY, job, c), outcome)
    verdict, reason, candidates = expected
    assert row["verdict"] == verdict and row["candidates"] == candidates
    if reason is not None:
        assert row["reason"] == reason
    assert list(row) == ["family", "reference_job", "model", "verdict", "reason", "candidates", "arms", "floor",
                         "samplers", "queue_stop", "report"]


# ── The walk ────────────────────────────────────────────────────────────────


def _processes(logged):
    """The processes still running that wrote these logs: a pid counts only while the process
    holding it was created before its log's last write (Windows hands an ended process's pid to
    a new one at once)."""
    out = []
    for pid, written in logged:
        try:
            p = psutil.Process(pid)
            if p.create_time() <= written and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p)
        except psutil.Error:
            pass  # ended
    return out


def _alive(logged):
    return [p.pid for p in _processes(logged)]


def _recorded(m):
    """(pid, its log's last write) of every backend and trainer the matrix's runs have logged so far."""
    backends, trainers = [], []
    for log in sorted(m.work_dir.glob(f"{matrix.FAMILIES_FOLDER}/*/logs/*.log")):
        written = log.stat().st_mtime
        if log.name.endswith(".backend.log"):
            backends += [(pid, written) for pid in started_pids(log, "fake_backend_started")]
        else:
            trainers += [(pid, written) for pid in started_pids(log, "fake_trainer_started")]
    return backends, trainers


def _seams_for(world, modes=None, **seams):
    """Each family's seams; ``modes``: family -> {label: trainer mode}."""
    def seams_for(c):
        world.modes = dict((modes or {}).get(c.family, {}))
        return world.seams(**seams)

    return seams_for


def _verdicts(rows):
    return [row["verdict"] for row in rows]


def test_families_run_in_turn_never_two_at_once(two):
    m = matrix.load_matrix(two.matrix())
    seen = {"snapshot": None, "families": []}

    def backend_argv(c):
        backends, trainers = _recorded(m)
        # The run before was killed and waited for; a process under a killed venv launcher ends
        # through the launcher's job object a moment later, so it is waited for here, briefly.
        psutil.wait_procs(_processes(backends + trainers), timeout=10)
        assert _alive(backends + trainers) == []
        seen["snapshot"] = (backends, trainers)
        seen["families"].append(c.family)
        return two.backend_argv(c)

    def trainer_argv(c, definition_id, config):
        before_backends, before_trainers = seen["snapshot"]
        assert _alive(before_backends + before_trainers) == []
        backends, _ = _recorded(m)
        new = [entry for entry in backends if entry not in before_backends]
        assert len(new) == 1 and _alive(new) == [new[0][0]]
        return two.trainer_argv(c, definition_id, config)

    rows = matrix.run_matrix(m, _seams_for(two, backend_argv=backend_argv, trainer_argv=trainer_argv),
                             report_only=False)
    assert _verdicts(rows) == ["default kept", "default kept"], [row["reason"] for row in rows]
    assert two.backend_starts == 12 and two.trainer_starts == 12
    assert seen["families"] == [FAMILY] * 6 + [FAMILY_2] * 6
    assert [row["family"] for row in rows] == [FAMILY, FAMILY_2]


def test_a_family_without_a_reference_job_starts_nothing_and_the_rest_runs(two):
    families = [{"family": "sdxl", "reference_job": None}, {"family": FAMILY, "reference_job": "job-1",
                                                             "dataset": "Cars"}]
    m = two.place_matrix(two.matrix(families=families))
    rows = matrix.run_matrix(m, lambda c: no_children(two), report_only=False)
    assert _verdicts(rows) == ["unsupported", "default kept"]
    assert two.trainer_starts == 0 and two.backend_starts == 0
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / "sdxl").exists()


def test_a_child_that_outlives_its_kill_ends_the_walk(two, monkeypatch):
    real_stop, real_wait = runner._Children.stop, subprocess.Popen.wait
    stops = []

    def time_out(self, timeout=None):
        raise subprocess.TimeoutExpired(self.args, timeout)

    def stop(self):
        real_stop(self)  # the fake children end; the first stop then sees one outlive its kill
        stops.append(self)
        if len(stops) == 1:
            with monkeypatch.context() as patched:
                patched.setattr(subprocess.Popen, "wait", time_out)
                real_stop(self)
        assert subprocess.Popen.wait is real_wait

    monkeypatch.setattr(runner._Children, "stop", stop)
    m = matrix.load_matrix(two.matrix())
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.backend_starts == 1 and two.trainer_starts == 1
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "survived a kill" in rows[0]["reason"]
    # The backend and the trainer both outlive their waits here: both are named.
    assert rows[1]["reason"].startswith("not started: processes ") and "survived a kill" in rows[1]["reason"]
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / FAMILY_2).exists()


class _SurvivingDescendant:
    """A process under a backend or trainer, still running after its kill; its parent ended."""

    pid = 4343

    def __init__(self, inspectable=True):
        self.inspectable = inspectable

    def is_running(self):
        return True

    def status(self):
        if not self.inspectable:
            raise psutil.AccessDenied(self.pid)
        return "running"


@pytest.mark.parametrize("inspectable", [True, False], ids=["running", "access-denied"])
def test_a_descendant_that_outlives_its_kill_ends_the_walk_though_its_parent_ended(two, monkeypatch, inspectable):
    real_kill_all = facts_module.kill_all
    kills = []

    def kill_all(processes, wait_s):
        alive = real_kill_all(processes, wait_s)  # the backend and trainer really end
        kills.append(processes)
        return alive + [_SurvivingDescendant(inspectable)] if len(kills) == 1 else alive

    monkeypatch.setattr(facts_module, "kill_all", kill_all)
    m = matrix.load_matrix(two.matrix())
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.backend_starts == 1 and two.trainer_starts == 1  # no later arm, no later family
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "process 4343 survived a kill" in rows[0]["reason"]
    assert rows[1]["reason"].startswith("not started: process 4343 survived a kill")
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / FAMILY_2).exists()


def _children_denied(self, recursive=False):
    raise psutil.AccessDenied(self.pid)


def test_a_run_whose_childrens_children_cant_be_listed_ends_the_walk(two, monkeypatch):
    monkeypatch.setattr(psutil.Process, "children", _children_denied)
    m = matrix.load_matrix(two.matrix())
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.backend_starts == 1 and two.trainer_starts == 1  # no later arm, no later family
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "could not be listed" in rows[0]["reason"]
    # Neither the backend's nor the trainer's processes could be listed: both are named.
    assert rows[1]["reason"].startswith("not started: the processes under processes ")
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / FAMILY_2).exists()


@pytest.mark.parametrize("which", ["facts", "prefetch"])
def test_a_preparation_child_whose_children_cant_be_listed_ends_the_walk(two, monkeypatch, which):
    _preparation_child_times_out(monkeypatch, survives=False)  # killed, and its pipes closed
    monkeypatch.setattr(psutil.Process, "children", _children_denied)
    m = matrix.load_matrix(two.matrix(allow_downloads=True))
    rows = matrix.run_matrix(m, _first_family_prepares_in_a_child(two, which), report_only=False)
    assert two.backend_starts == 0 and two.trainer_starts == 0
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "could not be listed" in rows[0]["reason"] and "could not be listed" in rows[1]["reason"]


def _dry_run_facts(world, survives):
    """The first family's facts child passes its time and (with ``survives``) outlives its kill;
    -> the families whose facts were asked."""
    asked = []

    def seams_for(c):
        def facts(definition_id, arms, env, context):
            asked.append(c.family)
            if c.family != FAMILY:
                return world.world_facts(definition_id, arms, env, context)
            if survives:
                raise facts_module.ChildrenSurvived("the product facts child passed its 600 s and process 7 "
                                                    "survived a kill for 30 s")
            raise RuntimeError("the product facts child did not answer within 600 s")

        seams = no_children(world)
        seams.facts = facts
        return seams

    return seams_for, asked


def test_a_dry_run_whose_facts_child_survives_checks_no_later_family(two):
    seams_for, asked = _dry_run_facts(two, survives=True)
    said = []
    assert matrix.dry_run(matrix.load_matrix(two.matrix()), seams_for, said.append) == 1
    assert asked == [FAMILY]
    assert f"PROBLEM: family {FAMILY}: the product facts child passed its 600 s and process 7 survived a kill " \
           "for 30 s" in said
    assert (f"PROBLEM: family {FAMILY_2}: not checked: the product facts child passed its 600 s and process 7 "
            "survived a kill for 30 s in an earlier family") in said
    assert said[-1] == "matrix dry run: PROBLEMS above"


def test_a_dry_run_whose_facts_child_is_killed_still_checks_the_next_family(two):
    seams_for, asked = _dry_run_facts(two, survives=False)
    said = []
    assert matrix.dry_run(matrix.load_matrix(two.matrix()), seams_for, said.append) == 1
    assert asked == [FAMILY, FAMILY_2]
    assert not any("not checked" in line for line in said)


def _locked_status_write(real):
    def write(self, **fields):
        if "queue_stop" in fields:  # the queue's last write, after its runs
            raise PermissionError(13, "status.json is locked")
        real(self, **fields)

    return write


@pytest.mark.parametrize(
    ("target", "broken", "error"),
    [("_append", lambda real: _raises(PermissionError(13, "runs.jsonl is locked")), "runs.jsonl is locked"),
     ("write", _locked_status_write, "status.json is locked")],
    ids=["runs-record", "status"],
)
def test_a_survivor_whose_record_cant_be_written_still_ends_the_walk(two, monkeypatch, target, broken, error):
    real_stop = runner._Children.stop

    def stop_then_survive(self):
        real_stop(self)
        raise runner.ChildrenSurvived("process 7 survived a kill for 30 s")

    monkeypatch.setattr(runner._Children, "stop", stop_then_survive)
    owner = runner if target == "_append" else runner._Status
    monkeypatch.setattr(owner, target, broken(getattr(owner, target)))
    m = matrix.load_matrix(two.matrix())
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.backend_starts == 1 and two.trainer_starts == 1
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "survived a kill" in rows[0]["reason"] and error in rows[0]["reason"]
    assert rows[1]["reason"].startswith("not started: process 7 survived a kill")
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / FAMILY_2).exists()


def _raises(error):
    def fail(*args, **kwargs):
        raise error

    return fail


_PREPARATION_CHILD = "app.core.sampler_compare.facts"


def _preparation_child_times_out(monkeypatch, survives):
    """Every preparation child (the facts, download and mask children) passes its time; with
    ``survives`` its pipes stay held past its kill, as a process that outlived the kill holds them."""
    real = subprocess.Popen.communicate
    calls = []

    def communicate(self, input=None, timeout=None):
        if _PREPARATION_CHILD not in self.args:
            return real(self, input, timeout)
        calls.append(self.args)
        if not getattr(self, "_timed_out", False):
            self._timed_out = True
            raise subprocess.TimeoutExpired(self.args, timeout)
        out = real(self, input, timeout)  # the killed child ends; a survivor is only pretended
        if survives:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return out

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    return calls


def _first_family_prepares_in_a_child(world, which):
    """The first family's facts (or its weight download) asked of the product's own child."""
    def seams_for(c):
        world.modes = {}
        if c.family != FAMILY:
            return world.seams()
        if which == "facts":
            return world.seams(facts=lambda definition_id, arms, env, context: facts_module.facts_in_child(
                definition_id, arms, env, sys.executable, context))
        return world.seams(prefetch=lambda definition_id, env: facts_module.prefetch_in_child(
            definition_id, env, sys.executable))

    return seams_for


@pytest.mark.parametrize("which", ["facts", "prefetch"])
def test_a_preparation_child_that_survives_its_kill_ends_the_walk(two, monkeypatch, which):
    calls = _preparation_child_times_out(monkeypatch, survives=True)
    m = matrix.load_matrix(two.matrix(allow_downloads=True))
    rows = matrix.run_matrix(m, _first_family_prepares_in_a_child(two, which), report_only=False)
    assert len(calls) == 2  # one child, asked twice: past its time, then after its kill
    assert two.backend_starts == 0 and two.trainer_starts == 0
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert "survived a kill" in rows[0]["reason"]
    assert rows[1]["reason"].startswith("not started: ") and "survived a kill" in rows[1]["reason"]
    assert not (m.work_dir / matrix.FAMILIES_FOLDER / FAMILY_2).exists()


@pytest.mark.parametrize("which", ["facts", "prefetch"])
def test_a_preparation_child_that_times_out_and_is_killed_stops_only_its_family(two, monkeypatch, which):
    _preparation_child_times_out(monkeypatch, survives=False)
    m = matrix.load_matrix(two.matrix(allow_downloads=True))
    rows = matrix.run_matrix(m, _first_family_prepares_in_a_child(two, which), report_only=False)
    assert _verdicts(rows) == ["no verdict", "default kept"], [row["reason"] for row in rows]
    assert "did not" in rows[0]["reason"] and "survived" not in rows[0]["reason"]
    assert two.backend_starts == 6 and two.trainer_starts == 6


def _records(c):
    path = c.work_dir / "runs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_matrix_stopped_midway_resumes_and_trains_only_what_is_left(two):
    m = matrix.load_matrix(two.matrix())
    rows = matrix.run_matrix(m, _seams_for(two, {FAMILY_2: {"family_s42": "exit1"}}), report_only=False)
    assert two.trainer_starts == 7
    assert _verdicts(rows) == ["default kept", "no verdict"]
    assert "family_s42" in rows[1]["reason"]
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.trainer_starts == 13
    assert all(record.get("reused") for record in _records(m.families[0].comparison)[6:])
    assert len(_records(m.families[0].comparison)) == 12
    assert _verdicts(rows) == ["default kept", "default kept"]


def test_a_changed_shared_setting_refuses_the_finished_runs_by_the_comparisons_rule(two):
    two.place_matrix(two.matrix())
    m = matrix.load_matrix(two.matrix(steps=1000))
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert two.trainer_starts == 0 and two.backend_starts == 0
    assert _verdicts(rows) == ["no verdict", "no verdict"]
    assert all("(run earlier)" in row["reason"] for row in rows)


def test_dropping_or_reordering_a_family_leaves_the_others_runs_reused(two):
    two.place_matrix(two.matrix())
    second, first = _families()[1], _families()[0]
    for families in ([second], [second, first]):
        m = matrix.load_matrix(two.matrix(families=families))
        rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
        assert all(row["verdict"] == "default kept" for row in rows)
    assert two.trainer_starts == 0 and two.backend_starts == 0


def test_the_matrix_is_built_from_this_passes_reports_never_an_older_file(two):
    m = two.place_matrix(two.matrix())
    assert _verdicts(matrix.run_matrix(m, _seams_for(two), report_only=False)) == ["default kept", "default kept"]
    two.remove_job("job-2")
    rows = matrix.run_matrix(m, _seams_for(two), report_only=False)
    assert (m.families[1].comparison.work_dir / "report.json").exists()
    assert rows[1]["verdict"] == "no verdict" and "no job 'job-2'" in rows[1]["reason"]
    assert rows[1]["arms"] == {} and rows[1]["model"] is None


def test_a_second_matrix_on_the_same_work_folder_trains_nothing(two):
    m = matrix.load_matrix(two.matrix())
    child = hold_lock(m.work_dir, two.root)
    try:
        with pytest.raises(runner.WorkFolderBusy, match="another family matrix is running in"):
            matrix.run_matrix(m, _seams_for(two), report_only=False)
    finally:
        end(child)
    assert two.trainer_starts == 0 and two.backend_starts == 0
    assert not (m.work_dir / matrix.FAMILIES_FOLDER).exists()
