"""The comparison's config, its queue, each run's config and the identity a finished run records."""
import dataclasses
import json

import psutil
import pytest

from app.core.sampler_compare import plan
from app.engine.core.pipeline.validation_pass import is_due
from app.engine.models.base import BaseTrainingConfig
from app.engine.strategies.timestep_keys import NOISE_SAMPLER_KEYS, TIMESTEP_KEYS

from .conftest import SEEDED, SEEDED_ARMS, seed_recipe

CONFIG = {
    "version": 1,
    "name": "radc-moss",
    "reference_job": "job-1",
    "dataset": "Porsche 911 Targa",
    "arms": {
        "uniform": {"timestep_sampling": "uniform"},
        "logit_normal": {"timestep_sampling": "logit_normal", "logit_normal_mu": 0.0, "logit_normal_sigma": 1.0},
        "radc": {"timestep_sampling": "radc", "radc_start": 0.9, "radc_end": 0.3, "radc_width": 0.5,
                 "radc_res_influence": 0.15, "radc_uniform_prob": 0.0},
    },
    "seeds": [42, 43],
    "steps": 2000,
    "validation": {"every": 500, "noise_draws": 4, "holdout_fraction": 0.3, "split_seed": 0},
    "port": 8001,
    "limits": {"temperature_c": 94, "vram_mib": 88000, "free_ram_gib": 10, "stall_minutes": 15,
               "run_minutes": 120, "idle_vram_mib": 20000, "idle_wait_minutes": 30, "power_limit_w": 500},
}
REQUIRED = ["version", "name", "reference_job", "arms", "seeds", "steps", "validation", "port", "limits"]

BASE = {
    "learning_rate": 0.0001,
    "datasets": [{"dataset_name": "Original", "repeats": 2}],
    "timestep_sampling": "radc",
    "radc_start": 0.8,
    "logit_normal_mean": 0.5,
    "validation_enabled": False,
    "seed": 1,
}


def _write(tmp_path, config):
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _comparison(tmp_path, **changes):
    config = json.loads(json.dumps(CONFIG))
    config.update(changes)
    return plan.load_comparison(_write(tmp_path, config))


def test_a_config_loads_with_every_field(tmp_path):
    c = _comparison(tmp_path)
    assert c.name == "radc-moss"
    assert c.reference_job == "job-1"
    assert c.dataset == "Porsche 911 Targa"
    assert list(c.arms) == ["uniform", "logit_normal", "radc"]
    assert c.seeds == (42, 43)
    assert c.steps == 2000
    assert (c.validation.every, c.validation.noise_draws, c.validation.holdout_fraction,
            c.validation.split_seed) == (500, 4, 0.3, 0)
    assert c.port == 8001
    assert c.limits.power_limit_w == 500
    assert c.allow_downloads is False
    assert c.cpu_affinity is None
    assert c.work_dir == plan.BACKEND / "outputs" / "sampler_compare" / "radc-moss"


@pytest.mark.parametrize("key", [*REQUIRED, "unknown_key"])
def test_a_missing_or_unknown_key_is_refused_by_name(tmp_path, key):
    config = json.loads(json.dumps(CONFIG))
    if key == "unknown_key":
        config[key] = 1
    else:
        del config[key]
    with pytest.raises(plan.ConfigError, match=key):
        plan.load_comparison(_write(tmp_path, config))


def test_a_version_other_than_one_is_refused(tmp_path):
    with pytest.raises(plan.ConfigError, match="version"):
        _comparison(tmp_path, version=2)


def test_one_seed_is_refused(tmp_path):
    with pytest.raises(plan.ConfigError, match="needs two or more seeds"):
        _comparison(tmp_path, seeds=[42])


def test_a_repeated_seed_is_refused(tmp_path):
    with pytest.raises(plan.ConfigError, match="seed 42 repeats"):
        _comparison(tmp_path, seeds=[42, 42, 43])


def test_a_cpu_the_host_lacks_is_refused(tmp_path):
    missing = psutil.cpu_count()
    with pytest.raises(plan.ConfigError, match=f"CPU {missing}"):
        _comparison(tmp_path, cpu_affinity=[0, missing])
    assert _comparison(tmp_path, cpu_affinity=[0]).cpu_affinity == (0,)


def test_an_arm_key_that_is_no_timestep_key_is_refused(tmp_path):
    with pytest.raises(plan.ConfigError, match="learning_rate"):
        _comparison(tmp_path, arms={"a": {"learning_rate": 1}, "b": {}})


LAB_ARM = {"noise_sampler": "band_table", "band_table": [0.02] * 7 + [0.86], "band_table_floor": 0.01,
           "band_table_objective": "fixed_target"}


def test_an_arm_may_carry_noise_sampler_keys(tmp_path):
    two_phase = {"noise_sampler": "two_phase", "two_phase_warm_fraction": 0.2, "two_phase_transition_fraction": 0.4,
                 "two_phase_middle_width": 1.5, "two_phase_end_uniform": 0.5}
    c = _comparison(tmp_path, arms={"table": LAB_ARM, "two_phase": two_phase, "own": {}})
    assert c.arms == {"table": LAB_ARM, "two_phase": two_phase, "own": {}}
    assert set(LAB_ARM) | set(two_phase) == set(NOISE_SAMPLER_KEYS)
    assert plan.run_config(BASE, c, "table", 42)["band_table"] == [0.02] * 7 + [0.86]


def test_the_reference_jobs_noise_sampler_never_leaks_into_an_arm(tmp_path):
    base = {**BASE, "noise_sampler": "two_phase", "two_phase_warm_fraction": 0.5, "band_table": [0.125] * 8,
            "band_table_objective": "fixed_target"}
    c = _comparison(tmp_path, arms={"uniform": {"timestep_sampling": "uniform"}, "two_phase": {"noise_sampler": "two_phase"}})
    uniform = plan.run_config(base, c, "uniform", 42)
    assert not set(uniform) & set(NOISE_SAMPLER_KEYS)
    two_phase = plan.run_config(base, c, "two_phase", 42)
    assert {k: two_phase[k] for k in set(two_phase) & set(NOISE_SAMPLER_KEYS)} == {"noise_sampler": "two_phase"}
    assert "timestep_sampling" not in two_phase


def test_the_queue_runs_every_arm_per_seed_in_config_order(tmp_path):
    c = _comparison(tmp_path)
    assert [plan.label(a, s) for a, s in plan.queue(c)] == [
        "uniform_s42", "logit_normal_s42", "radc_s42", "uniform_s43", "logit_normal_s43", "radc_s43",
    ]


def test_the_passes_are_every_interval_and_the_last_step():
    assert plan.passes(2000, 500) == [0, 500, 1000, 1500, 1999]
    assert plan.passes(2000, 500) == [s for s in range(2000) if is_due(s, 500, 2000)]


def test_the_default_band_count_is_the_schemas():
    assert plan.DEFAULT_BANDS == BaseTrainingConfig.model_fields["validation_timestep_bands"].default


def test_an_arm_never_inherits_the_reference_jobs_sampler(tmp_path):
    c = _comparison(tmp_path)
    config = plan.run_config(BASE, c, "uniform", 42)
    assert config["timestep_sampling"] == "uniform"
    assert "radc_start" not in config
    assert "logit_normal_mean" not in config


def _differing(a, b):
    """Every key outside the sampler, the seed and the names in which two run configs differ."""
    keys = (set(a) | set(b)) - TIMESTEP_KEYS - plan.NAME_AND_PATH_KEYS - {"seed"}
    return sorted(k for k in keys if (k in a) != (k in b) or a.get(k) != b.get(k))


def test_arms_differ_only_in_timestep_keys_seed_and_names(tmp_path):
    c = _comparison(tmp_path)
    configs = [plan.run_config(BASE, c, arm, seed) for arm, seed in plan.queue(c)]
    for a in configs:
        for b in configs:
            assert _differing(a, b) == []
    changed = plan.run_config({**BASE, "learning_rate": 0.0002}, c, "radc", 42)
    assert _differing(configs[0], changed) == ["learning_rate"]


def test_a_separate_validation_dataset_of_the_reference_job_is_dropped(tmp_path):
    c = _comparison(tmp_path)
    config = plan.run_config({**BASE, "validation_dataset": "Other"}, c, "uniform", 42)
    assert "validation_dataset" not in config
    assert len(config["datasets"]) == 1
    assert config["datasets"][0] == {"dataset_name": "Porsche 911 Targa", "repeats": 2}


def test_the_reference_jobs_own_job_id_is_dropped(tmp_path):
    config = plan.run_config({**BASE, "job_id": "job-1"}, _comparison(tmp_path), "uniform", 42)
    assert "job_id" not in config


@pytest.mark.parametrize("base", [{**BASE, "validation_enabled": False},
                                  {k: v for k, v in BASE.items() if k != "validation_enabled"}])
def test_validation_is_switched_on_whatever_the_reference_job_says(tmp_path, base):
    config = plan.run_config(base, _comparison(tmp_path), "uniform", 42)
    assert config["validation_enabled"] is True


def test_the_band_count_is_set_explicitly(tmp_path):
    c = _comparison(tmp_path)
    assert plan.run_config(BASE, c, "uniform", 42)["validation_timestep_bands"] == 8
    with_four = {**BASE, "validation_timestep_bands": 4}
    assert plan.run_config(with_four, c, "uniform", 42)["validation_timestep_bands"] == 4


@pytest.mark.parametrize("base", [{**BASE, "store_quantized_version": True}, BASE])
def test_a_run_never_stores_a_quantized_copy(tmp_path, base):
    config = plan.run_config(base, _comparison(tmp_path), "uniform", 42)
    assert config["store_quantized_version"] is False


_HUB = {"source_type": "hf_hub", "local_path": None, "local_files_only": False, "weights": None}


def _identity(c, base=BASE, arm="radc", seed=42, definition="moss-image-base", digest="a", effective=None,
              model_source=None, metadata="m"):
    config = plan.run_config(base, c, arm, seed)
    if effective is None:
        effective = {k: v for k, v in config.items() if k in TIMESTEP_KEYS}
    return plan.identity(c, definition, digest, config, effective, model_source or _HUB, metadata)


def _with_validation(c, **changes):
    return dataclasses.replace(c, validation=dataclasses.replace(c.validation, **changes))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("learning_rate", ["config.learning_rate"]),
        ("seed", ["config.seed"]),
        ("steps", ["config.max_train_steps", "passes"]),
        ("every", ["config.validation_every_n_steps", "passes"]),
        ("draws", ["config.validation_noise_draws"]),
        ("holdout", ["config.validation_holdout_fraction"]),
        ("radc_end", ["config.radc_end", "effective_sampler.radc_end"]),
        ("definition", ["definition_id"]),
        ("digest", ["dataset_digest"]),
        ("metadata", ["dataset_metadata_digest"]),
        ("model_source", ["model_source.local_path", "model_source.source_type", "model_source.weights"]),
        ("version", ["version"]),
    ],
)
def test_an_identity_names_everything_that_sets_the_result(tmp_path, monkeypatch, change, expected):
    c = _comparison(tmp_path)
    recorded = json.loads(json.dumps(_identity(c)))
    if change == "learning_rate":
        requested = _identity(c, base={**BASE, "learning_rate": 0.0002})
    elif change == "seed":
        requested = _identity(c, seed=44)
    elif change == "steps":
        requested = _identity(dataclasses.replace(c, steps=1000))
    elif change == "every":
        requested = _identity(_with_validation(c, every=250))
    elif change == "draws":
        requested = _identity(_with_validation(c, noise_draws=1))
    elif change == "holdout":
        requested = _identity(_with_validation(c, holdout_fraction=0.2))
    elif change == "radc_end":
        arms = {**c.arms, "radc": {**c.arms["radc"], "radc_end": 0.2}}
        requested = _identity(dataclasses.replace(c, arms=arms))
    elif change == "definition":
        requested = _identity(c, definition="moss-image-sft")
    elif change == "digest":
        requested = _identity(c, digest="b")
    elif change == "metadata":
        requested = _identity(c, metadata="n")
    elif change == "model_source":
        requested = _identity(c, model_source={**_HUB, "source_type": "local_diffusers", "local_path": "D:/b",
                                               "weights": "f" * 64})
    else:
        monkeypatch.setattr(plan, "IDENTITY_VERSION", 2)
        requested = _identity(c)
    assert plan.identity_difference(recorded, requested) == expected


def test_names_and_paths_are_no_part_of_an_identity(tmp_path):
    c = _comparison(tmp_path)
    elsewhere = dataclasses.replace(c, work_dir=tmp_path / "elsewhere")
    assert plan.identity_difference(_identity(c), _identity(elsewhere)) == []


def test_a_run_without_an_identity_differs(tmp_path):
    assert plan.identity_difference(None, _identity(_comparison(tmp_path))) == ["no recorded identity"]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"arms": {"own": {}, "ctrl": {"radc_controller_enabled": "yes"}}},
         "arm ctrl: radc_controller_enabled must be true or false, not 'yes'"),
        ({"arms": {"own": {}, "seeded": {**SEEDED, "band_table_seed": "uniform"}}},
         "arm seeded: band_table_seed must be 'family', not 'uniform'"),
        ({"arms": {"own": {}, "seeded": {"band_table_seed": "family"}}},
         "arm seeded: band_table_seed needs noise_sampler band_table in the arm"),
        ({"arms": {"own": {}, "seeded": {**SEEDED, "band_table": [0.125] * 8}}},
         "arm seeded: band_table_seed and band_table are both set; give one"),
        ({"baseline": "nope"}, "baseline 'nope' names no arm"),
        ({"arms": {"family": {"logit_normal_mu": 0.5}, "seeded": SEEDED}, "baseline": "family"},
         "the baseline arm 'family' sets logit_normal_mu: it must set no key, since it is the family default"),
        ({"arms": {"own": {}, "odd": {"learning_rate": 0.1}}},
         "arm odd: 'learning_rate' is no timestep, noise sampler or controller key (radc_controller_enabled), "
         "nor band_table_seed"),
        ({"arms": {"own": {}, "odd": [1]}},
         "arm odd must be an object of timestep, noise sampler or controller keys (radc_controller_enabled) "
         "and band_table_seed"),
    ],
)
def test_each_new_arm_key_mistake_is_refused_by_name(tmp_path, changes, expected):
    with pytest.raises(plan.ConfigError) as caught:
        _comparison(tmp_path, **changes)
    assert str(caught.value) == expected


def test_a_baseline_and_the_new_arm_keys_load(tmp_path):
    c = _comparison(tmp_path, arms=SEEDED_ARMS, baseline="family")
    assert c.baseline == "family"
    assert plan.seeded_arms(c) == ("seeded", "ctrl")
    assert _comparison(tmp_path).baseline is None


def test_the_reference_jobs_controller_never_leaks_into_an_arm(tmp_path):
    c = _comparison(tmp_path, arms={"own": {}, "ctrl": {"noise_sampler": "band_table", "radc_controller_enabled": True}})
    assert plan.run_config({**BASE, "radc_controller_enabled": True}, c, "own", 42)["radc_controller_enabled"] is False
    assert "radc_controller_enabled" not in plan.run_config(BASE, c, "own", 42)
    assert plan.run_config(BASE, c, "ctrl", 42)["radc_controller_enabled"] is True


def test_a_seeded_arm_trains_the_resolved_table_and_no_directive(tmp_path):
    c = _comparison(tmp_path, arms={"own": {}, "seeded": SEEDED})
    config = plan.run_config(BASE, c, "seeded", 42, tables={"seeded": [0.125] * 8})
    assert config["band_table"] == [0.125] * 8
    assert "band_table_seed" not in config
    assert config["noise_sampler"] == "band_table"


def test_the_seed_context_is_the_reference_jobs(tmp_path):
    c = _comparison(tmp_path)
    assert plan.seed_context({**BASE, "resolutions": [512, 1024], "validation_timestep_bands": 16,
                              "num_frames": 49}, c) == {
        "resolutions": [512, 1024], "bands": 16, "steps": 2000, "noise_draws": 4, "num_frames": 49}
    assert plan.seed_context(BASE, c) == {"resolutions": None, "bands": 8, "steps": 2000, "noise_draws": 4,
                                          "num_frames": None}


@pytest.mark.parametrize(("override", "expected"), [(121, 121), (0, 49), (None, 49)])
def test_the_seed_contexts_frames_are_the_datasets_override_else_the_jobs(tmp_path, override, expected):
    c = _comparison(tmp_path)
    entry = {"dataset_name": "Original", "num_frames": override}
    assert plan.seed_context({**BASE, "num_frames": 49, "datasets": [entry]}, c)["num_frames"] == expected


def _seeded_identity(c, table=None, controller=True, resolutions=(1024,)):
    table = table or [0.125] * 8
    arms = {**c.arms, "ctrl": {**SEEDED, "radc_controller_enabled": controller}}
    c = dataclasses.replace(c, arms=arms)
    config = plan.run_config(BASE, c, "ctrl", 42, tables={"ctrl": table})
    effective = {"noise_sampler": "band_table", "band_table": table, "radc_controller_enabled": controller}
    return plan.identity(c, "moss-image-base", "a", config, effective, _HUB, "m",
                         band_seed=seed_recipe(None, list(resolutions)))


def test_measurement_identity_the_seed_recipe_and_controller_flag_are_in_the_identity(tmp_path):
    c = _comparison(tmp_path)
    recorded = _seeded_identity(c)
    other_table = [0.125] * 6 + [0.1, 0.15]
    assert plan.identity_difference(recorded, _seeded_identity(c, table=other_table)) == [
        "config.band_table", "effective_sampler.band_table"]
    assert "config.radc_controller_enabled" in plan.identity_difference(recorded, _seeded_identity(c, controller=False))
    assert plan.identity_difference(recorded, _seeded_identity(c, resolutions=(512, 1024))) == [
        "band_table_seed.resolutions"]


def test_an_arm_without_the_new_keys_keeps_its_earlier_identity(tmp_path):
    c = _comparison(tmp_path)
    found = _identity(c, arm="uniform")
    assert "band_table_seed" not in found
    assert found["config"] == {
        "learning_rate": 0.0001,
        "datasets": [{"dataset_name": "Porsche 911 Targa", "repeats": 2}],
        "validation_enabled": True,
        "seed": 42,
        "timestep_sampling": "uniform",
        "max_train_steps": 2000,
        "validation_every_n_steps": 500,
        "validation_noise_draws": 4,
        "validation_holdout_fraction": 0.3,
        "validation_split_seed": 0,
        "validation_timestep_bands": 8,
        "store_quantized_version": False,
        "sample_every_n_steps": 0,
        "sample_before_training": False,
        "sample_prompts": [],
        "save_every_n_steps": 0,
        "resume_from_checkpoint": "",
    }


def test_comparison_from_gives_what_the_file_gives(tmp_path):
    given = {**json.loads(json.dumps(CONFIG)), "work_dir": "work"}
    assert plan.comparison_from(given, "x", tmp_path) == plan.load_comparison(_write(tmp_path, given))
    assert plan.comparison_from(given, "x", tmp_path).work_dir == tmp_path / "work"


def test_a_family_key_must_be_text(tmp_path):
    with pytest.raises(plan.ConfigError, match="family must be text"):
        _comparison(tmp_path, family=3)
    assert _comparison(tmp_path, family="moss_image").family == "moss_image"
    assert _comparison(tmp_path).family is None
