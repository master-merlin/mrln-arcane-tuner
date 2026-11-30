"""The family matrix: its config, each family's comparison, the walk over the families and the row
each family's report folds into."""
import json

import pytest

from app.core.sampler_compare import matrix, plan, runner

from .conftest import DEFINITION, DEFINITION_2, FAMILY, FAMILY_2, MATRIX, SEEDED_ARMS


@pytest.fixture
def two(world):
    """A world with a second family's finished job, job-2."""
    world.add_job("job-2", DEFINITION_2, FAMILY_2)
    return world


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
