"""Each arm's effective sampler and the trainer's loopback port, resolved the product's own way."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import torch

from app.core.sampler_compare import facts
from app.engine.models.registry import registry
from app.engine.strategies import timestep_keys
from app.engine.strategies.timestep_sampling import (
    _PARAMETER_ALIASES,
    TIMESTEP_PARAMETERS,
    TIMESTEP_SCHEMA_DEFAULTS,
    TimestepSampler,
    apply_family_timestep_defaults,
    timestep_setting,
    validate_fixed_sigmas,
)

from .conftest import SEEDED


@pytest.fixture(scope="module", autouse=True)
def _registry():
    registry.initialize()


# Samples with flow-matching timesteps, but its trainer declares no validation timestep domain.
NO_VALIDATION = "hidream_o1_image"


def _arm(definition_id, arm):
    return facts.facts_here(definition_id, {"a": arm})["arms"]["a"]


@pytest.mark.parametrize("definition_id", ["sdxl_base_1.0", "moss-image-base"])
def test_the_hub_paths_are_every_component_the_loader_fetches(definition_id):
    definition = registry.get_definition(definition_id)
    wanted = sorted({c.path for c in definition.components.values()
                     if isinstance(getattr(c, "path", None), str) and c.path.startswith("huggingface:")})
    assert wanted  # both definitions load from the hub
    assert facts.hub_paths(definition) == wanted


def test_the_facts_carry_both_hub_path_lists():
    definition = registry.get_definition("moss-image-base")
    got = facts.facts_here("moss-image-base", {"a": {}})
    assert got["hub_paths"] == facts.hub_paths(definition)
    assert got["local_hub_paths"] == facts.loader_hub_paths(definition)


def test_every_family_has_the_one_loader_the_prefetch_builds():
    from app.engine.core.pipeline.loader_base import GenericComponentLoader

    families = {}
    for definition in registry._definitions.values():
        families.setdefault(definition.family, definition)
    for family, definition in sorted(families.items()):
        assert isinstance(facts._family_loader(definition), GenericComponentLoader), family


def test_a_local_diffusers_root_still_loads_its_explicit_components_from_the_hub():
    definition = registry.get_definition("sdxl_base_1.0")
    wanted = sorted({definition.components["unet"].path, definition.components["vae"].path})
    assert facts.loader_hub_paths(definition) == wanted


def test_the_prefetch_follows_the_loader_under_a_local_diffusers_root(monkeypatch):
    from app.core.schemas.model_overrides import ModelSourceType
    from app.engine.utils.model_override_manager import ModelOverrideManager
    from app.engine.utils.model_utils import ModelPathResolver

    resolved, cached = [], []
    monkeypatch.setattr(ModelOverrideManager, "resolve_effective_source", staticmethod(
        lambda definition_id: (ModelSourceType.LOCAL_DIFFUSERS, "D:/local/sdxl", False)))
    monkeypatch.setattr(ModelPathResolver, "ensure_definition_cached", staticmethod(cached.append))
    monkeypatch.setattr(ModelPathResolver, "resolve", staticmethod(
        lambda path, base_dir=None, *, local_files_only=False: resolved.append((path, local_files_only))))
    facts.prefetch_here("sdxl_base_1.0")
    definition = registry.get_definition("sdxl_base_1.0")
    assert len(cached) == 1  # the product's own prefetch still runs (it skips a local root)
    assert sorted(resolved) == sorted({(definition.components["unet"].path, False),
                                       (definition.components["vae"].path, False)})


def test_the_download_child_names_a_definition_it_cannot_fetch(tmp_path):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MRLN_SETTINGS_PATH": str(tmp_path / "settings.json"),
           "MRLN_DB_PATH": str(tmp_path / "db" / "x.db"), "MRLN_SERVER_LOG_PATH": str(tmp_path / "server.log"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    with pytest.raises(RuntimeError, match="(?s)the weight download exited with .*no-such-model"):
        facts.prefetch_in_child("no-such-model", env, sys.executable)


def test_the_timestep_keys_are_the_products_own():
    assert timestep_keys.TIMESTEP_KEYS == {"timestep_sampling", *TIMESTEP_PARAMETERS, "logit_normal_mean",
                                           "logit_normal_std"}
    assert timestep_keys.PARAMETER_ALIASES is _PARAMETER_ALIASES
    assert timestep_keys.TIMESTEP_SCHEMA_DEFAULTS is TIMESTEP_SCHEMA_DEFAULTS


@pytest.mark.parametrize("key", sorted(TIMESTEP_SCHEMA_DEFAULTS))
def test_the_canonical_reading_of_each_key_is_the_samplers(key):
    value = "uniform" if key == "timestep_sampling" else "0.25"
    read = timestep_setting({key: value}, key)
    assert facts.canonical_sampler({key: value}) == {key: read if key == "timestep_sampling" else float(read)}


def test_the_canonical_reading_of_fixed_sigmas_is_the_samplers():
    given = [0.5, "0.25"]
    assert facts.canonical_sampler({"fixed_sigmas": given}) == {"fixed_sigmas": validate_fixed_sigmas(given)}


@pytest.mark.parametrize(("key", "alias"), [(k, a) for k, names in _PARAMETER_ALIASES.items() for a in names])
def test_an_older_name_counts_as_set_the_way_the_sampler_counts_it(key, alias):
    config = {"timestep_sampling": "logit_normal", alias: 0.25}
    assert facts.canonical_sampler(config)[key] == 0.25
    assert key not in apply_family_timestep_defaults(registry.get_definition("moss-image-base"), dict(config))


def test_the_family_default_arm_is_the_definitions_own_draw():
    arm = _arm("moss-image-base", {})
    effective, source = arm["effective"], arm["source"]
    assert effective["timestep_sampling"] == "logit_normal"
    assert effective["logit_normal_mu"] == 1.09
    assert effective["logit_normal_sigma"] == 0.95
    family = apply_family_timestep_defaults(registry.get_definition("moss-image-base"), {})
    assert {k: effective[k] for k in family} == family
    assert all(source[k] == "family" for k in family)


def test_a_definition_that_declares_nothing_gets_the_schema_defaults():
    assert apply_family_timestep_defaults(registry.get_definition("flux1-dev"), {}) == {}
    arm = _arm("flux1-dev", {})
    assert arm["effective"] == TIMESTEP_SCHEMA_DEFAULTS
    assert arm["effective"]["logit_normal_mu"] == 0.0 and arm["effective"]["logit_normal_sigma"] == 1.0
    assert set(arm["source"].values()) == {"schema"}


def test_an_arm_overrides_only_the_keys_it_sets():
    arm = _arm("moss-image-base", {"timestep_sampling": "logit_normal"})
    assert arm["effective"]["logit_normal_mu"] == 1.09
    assert arm["source"]["logit_normal_mu"] == "family"
    assert arm["source"]["timestep_sampling"] == "arm"
    arm = _arm("moss-image-base", {"timestep_sampling": "logit_normal", "logit_normal_mu": 0.0})
    assert arm["effective"]["logit_normal_mu"] == 0.0
    assert arm["source"]["logit_normal_mu"] == "arm"


def test_fixed_sigmas_are_filled_only_in_their_own_mode():
    definition = registry.get_definition("minimax-h3-image-t2i")
    own = apply_family_timestep_defaults(definition, {})["fixed_sigmas"]
    assert _arm("minimax-h3-image-t2i", {})["effective"]["fixed_sigmas"] == own
    assert "fixed_sigmas" not in _arm("minimax-h3-image-t2i", {"timestep_sampling": "uniform"})["effective"]


def test_a_logged_key_that_differs_is_named():
    effective = {**TIMESTEP_SCHEMA_DEFAULTS, "timestep_sampling": "logit_normal"}
    logged = {"timestep_sampling": "logit_normal", "logit_normal_mu": 1.09}
    assert facts.sampler_mismatch(logged, effective) == "the run's logit_normal_mu is 1.09, not 0.0"
    assert facts.sampler_mismatch({"timestep_sampling": "logit_normal"}, effective) is None


def test_a_logged_mode_that_differs_is_named():
    effective = {**TIMESTEP_SCHEMA_DEFAULTS, "timestep_sampling": "uniform"}
    assert facts.sampler_mismatch({"timestep_sampling": "radc"}, effective) == "the run's sampler is 'radc', not 'uniform'"


def test_an_older_mean_name_sets_the_effective_mu():
    arm = _arm("moss-image-base", {"timestep_sampling": "logit_normal", "logit_normal_mean": 2})
    assert arm["effective"]["logit_normal_mu"] == 2.0
    assert arm["source"]["logit_normal_mu"] == "arm"


def test_an_older_std_name_sets_the_effective_sigma():
    arm = _arm("moss-image-base", {"timestep_sampling": "logit_normal", "logit_normal_std": 0.7})
    assert arm["effective"]["logit_normal_sigma"] == 0.7
    assert arm["source"]["logit_normal_sigma"] == "arm"


def _sampler_reads(config):
    """(mu, sigma) as TimestepSampler draws them: the same draw from a known normal."""
    drawn = TimestepSampler.sample("logit_normal", 64, torch.device("cpu"), config,
                                   generator=torch.Generator().manual_seed(3))
    normal = torch.randn((64,), generator=torch.Generator().manual_seed(3))
    logits = torch.logit(drawn.double())
    sigma = float(((logits - logits.mean()).std() / normal.double().std()))
    mu = float(logits.mean() - sigma * normal.double().mean())
    return round(mu, 3), round(sigma, 3)


def test_the_canonical_name_wins_over_the_older_one():
    mu_config = {"timestep_sampling": "logit_normal", "logit_normal_mu": 0.5, "logit_normal_mean": 2}
    sigma_config = {"timestep_sampling": "logit_normal", "logit_normal_sigma": 0.9, "logit_normal_std": 0.7}
    mu = _arm("moss-image-base", mu_config)["effective"]["logit_normal_mu"]
    sigma = _arm("moss-image-base", sigma_config)["effective"]["logit_normal_sigma"]
    assert (mu, sigma) == (0.5, 0.9)
    assert _sampler_reads(mu_config)[0] == mu
    assert _sampler_reads(sigma_config)[1] == sigma


def test_a_log_that_carries_only_the_older_names_matches():
    logged = {"timestep_sampling": "logit_normal", "logit_normal_mean": 2, "logit_normal_std": 0.7}
    effective = {**TIMESTEP_SCHEMA_DEFAULTS, "logit_normal_mu": 2.0, "logit_normal_sigma": 0.7}
    assert facts.sampler_mismatch(logged, effective) is None
    assert facts.sampler_mismatch(logged, {**effective, "logit_normal_mu": 0.0}) == \
        "the run's logit_normal_mu is 2.0, not 0.0"


def test_the_api_port_follows_the_port_variable(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"application": {"backend_port": 8000}}), encoding="utf-8")
    env = {**os.environ, "PORT": "8001", "MRLN_SETTINGS_PATH": str(settings),
           "MRLN_SERVER_LOG_PATH": str(tmp_path / "server.log"), "PYTHONDONTWRITEBYTECODE": "1"}
    got = facts.facts_in_child("moss-image-base", {"a": {}}, env, sys.executable)
    assert got["api_port"] == 8001
    assert got["arms"]["a"]["effective"]["logit_normal_mu"] == 1.09


def _gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_a_child_past_its_time_is_ended_with_everything_it_started(tmp_path):
    pids = tmp_path / "pids.txt"
    code = ("import os, pathlib, subprocess, sys, time\n"
            "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"pathlib.Path({str(pids)!r}).write_text(f'{{os.getpid()}} {{g.pid}}')\n"
            "time.sleep(120)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        facts.run_child([sys.executable, "-c", code], dict(os.environ), timeout_s=8)
    started = [int(pid) for pid in pids.read_text().split()]
    deadline = time.monotonic() + 10
    while not all(_gone(pid) for pid in started):
        assert time.monotonic() < deadline, f"still alive: {started}"
        time.sleep(0.1)


_SPAWNS_A_DETACHED_PROCESS = (
    "import os, pathlib, subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], stdin=subprocess.DEVNULL,\n"
    "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {g.pid}')\n"
    "time.sleep(120)\n")


def _denied(self, recursive=False):
    raise psutil.AccessDenied(self.pid)


def _end(pids_file):
    """Every process the test child wrote down, ended."""
    if pids_file.exists():
        processes = []
        for pid in pids_file.read_text().split():
            try:
                processes.append(psutil.Process(int(pid)))
            except psutil.Error:
                pass
        facts.kill_all(processes, 10)


def test_a_tree_that_cant_be_listed_says_so_and_a_gone_one_does_not(monkeypatch):
    me, unlisted = os.getpid(), set()
    assert [p.pid for p in facts.tree(me, unlisted)][:1] == [me] and unlisted == set()
    monkeypatch.setattr(psutil.Process, "children", _denied)
    assert [p.pid for p in facts.tree(me, unlisted)] == [me] and unlisted == {me}
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=30)
    unlisted.clear()
    assert facts.tree(gone.pid, unlisted) == [] and unlisted == set()
    monkeypatch.setattr(psutil, "Process", lambda pid: _denied(type("P", (), {"pid": pid})()))
    assert facts.tree(me, unlisted) == [] and unlisted == {me}


@pytest.mark.parametrize("listed", [False, True], ids=["children-unlisted", "children-listed"])
def test_a_child_past_its_time_whose_children_cant_be_listed_is_a_survivor(tmp_path, monkeypatch, listed):
    """A process under the child that holds none of its pipes: when the child's children can't be
    listed, its end can't be shown, and the child is a survivor; when they can, all are killed."""
    pids = tmp_path / "pids.txt"
    if not listed:
        monkeypatch.setattr(psutil.Process, "children", _denied)
    run = lambda: facts.run_child([sys.executable, "-c", _SPAWNS_A_DETACHED_PROCESS, str(pids)],  # noqa: E731
                                  dict(os.environ), timeout_s=8, what="the test child")
    try:
        if listed:
            with pytest.raises(subprocess.TimeoutExpired):
                run()
        else:
            with pytest.raises(facts.ChildrenSurvived,
                               match=r"^the test child passed its 8 s and the processes under process \d+ could "
                                     r"not be listed: their end after the kill is unverified$"):
                run()
    finally:
        monkeypatch.undo()
        if not listed:
            _end(pids)
    if listed:
        started = [int(pid) for pid in pids.read_text().split()]
        deadline = time.monotonic() + 10
        while not all(_gone(pid) for pid in started):
            assert time.monotonic() < deadline, f"still alive: {started}"
            time.sleep(0.1)


def test_a_child_past_its_time_that_survives_its_kill_raises_children_survived(tmp_path, monkeypatch):
    real_kill_all = facts.kill_all
    seen = []

    def survives(processes, wait_s):  # nothing is killed: every process is still running after it
        seen.extend(processes)
        return list(processes)

    monkeypatch.setattr(facts, "kill_all", survives)
    monkeypatch.setattr(facts, "KILL_WAIT_S", 1)
    try:
        with pytest.raises(facts.ChildrenSurvived) as survived:
            facts.run_child([sys.executable, "-c", "import time; time.sleep(120)"], dict(os.environ), timeout_s=3,
                            what="the test child")
    finally:
        real_kill_all(seen, 10)
    named = ("process " if len(seen) == 1 else "processes ") + ", ".join(str(p.pid) for p in seen)
    assert str(survived.value) == f"the test child passed its 3 s and {named} survived a kill for 1 s"


class _Probe:
    """A process after its kill whose inspection answers ``status`` (a value, or an error raised)."""

    def __init__(self, pid, status, running=True):
        self.pid, self._status, self._running = pid, status, running

    def is_running(self):
        return self._running

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status

    def kill(self):
        pass

    def wait(self, timeout=None):
        if isinstance(self._status, Exception):
            raise self._status
        raise psutil.TimeoutExpired(timeout, self.pid)


def _probes():
    return {"denied": _Probe(1, psutil.AccessDenied(1)), "running": _Probe(2, psutil.STATUS_RUNNING),
            "gone": _Probe(3, psutil.NoSuchProcess(3)), "zombie": _Probe(4, psutil.STATUS_ZOMBIE),
            "dead": _Probe(5, psutil.STATUS_DEAD), "reused": _Probe(6, psutil.STATUS_RUNNING, running=False),
            "zombie-raised": _Probe(7, psutil.ZombieProcess(7))}


def test_only_a_process_shown_ended_is_dropped_as_ended():
    probes = _probes()
    assert [p.pid for p in facts.still_running(list(probes.values()))] == [1, 2]


def test_a_kill_whose_wait_cant_be_made_counts_what_cant_be_shown_ended_as_alive():
    probes = _probes()
    assert sorted(p.pid for p in facts.kill_all([probes["denied"], probes["gone"]], 0.2)) == [1]


@pytest.mark.parametrize(("probe", "survives"), [("denied", True), ("gone", False), ("zombie", False)])
def test_a_child_past_its_time_whose_descendant_cant_be_inspected_is_a_survivor(monkeypatch, probe, survives):
    real_kill_all = facts.kill_all
    descendant = _probes()[probe]

    def kill_all(processes, wait_s):  # the child really ends and closes its pipes; one process under it
        return real_kill_all(processes, wait_s) + [descendant]

    monkeypatch.setattr(facts, "kill_all", kill_all)
    run = lambda: facts.run_child([sys.executable, "-c", "import time; time.sleep(120)"],  # noqa: E731
                                  dict(os.environ), timeout_s=3, what="the test child")
    if survives:
        with pytest.raises(facts.ChildrenSurvived, match="^the test child passed its 3 s and process 1 survived"):
            run()
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            run()


@pytest.mark.parametrize(
    "call",
    [lambda: facts.facts_in_child("moss-image-base", {"a": {}}, {}, sys.executable),
     lambda: facts.prefetch_in_child("moss-image-base", {}, sys.executable),
     lambda: facts.rebuild_masks_in_child(Path("x"), 1.0, {}, sys.executable)],
    ids=["facts", "prefetch", "masks"],
)
def test_a_preparation_child_that_survives_its_kill_is_children_survived(monkeypatch, call):
    def survive(argv, env, timeout_s, what="a child"):
        raise facts.ChildrenSurvived(f"{what} passed its {timeout_s:g} s and process 7 survived a kill for 30 s")

    monkeypatch.setattr(facts, "run_child", survive)
    with pytest.raises(facts.ChildrenSurvived, match="process 7 survived a kill"):
        call()


def test_an_unknown_definition_is_an_error_naming_it():
    with pytest.raises(ValueError, match="no-such-model"):
        facts.facts_here("no-such-model", {"a": {}})


def test_a_definition_that_draws_its_own_timesteps_is_refused_naming_why():
    from app.engine.core.archetypes import resolve_capabilities

    assert not resolve_capabilities(registry.get_definition("sdxl_base_1.0"))["capabilities"][
        "supports_flow_timestep_sampling"]
    with pytest.raises(ValueError, match="sdxl_base_1.0 declares no flow-matching timestep sampling"):
        facts.facts_here("sdxl_base_1.0", {"a": {"timestep_sampling": "radc"}})


TABLE = [0.02] * 7 + [0.86]
LAB = {"noise_sampler": "band_table", "band_table": TABLE, "band_table_objective": "fixed_target"}


def test_measurement_identity_the_effective_sampler_records_the_noise_sampler_and_its_settings():
    arm = _arm("moss-image-base", {**LAB, "band_table": [str(v) for v in TABLE]})
    effective, source = arm["effective"], arm["source"]
    for key in timestep_keys.NOISE_SAMPLER_KEYS:
        assert key in effective, key
    assert effective["band_table"] == TABLE
    assert effective["band_table_objective"] == "fixed_target"
    assert effective["band_table_floor"] == 0.01
    assert effective["two_phase_warm_fraction"] == 0.3
    assert {k: source[k] for k in LAB} == {k: "arm" for k in LAB}
    assert source["band_table_floor"] == "schema"
    # An arm without a noise sampler records none: its identity is the one it had before.
    off = _arm("moss-image-base", {"timestep_sampling": "uniform"})["effective"]
    assert not set(off) & set(timestep_keys.NOISE_SAMPLER_KEYS)


def test_measurement_identity_a_logged_run_with_another_band_table_is_refused():
    effective = _arm("moss-image-base", LAB)["effective"]
    logged = {**LAB, "band_table": [0.02] * 7 + [0.85]}
    assert facts.sampler_mismatch(logged, effective) == \
        f"the run's band_table is {[0.02] * 7 + [0.85]!r}, not {TABLE!r}"
    assert facts.sampler_mismatch(LAB, effective) is None
    assert facts.sampler_mismatch({**LAB, "band_table_objective": "reweighted"}, effective) == \
        "the run's band_table_objective is 'reweighted', not 'fixed_target'"
    # A run that drew with a noise sampler is not the run of an arm without one.
    off = _arm("moss-image-base", {"timestep_sampling": "uniform"})["effective"]
    assert facts.sampler_mismatch({**off, "noise_sampler": "two_phase"}, off) == \
        "the run's noise_sampler is 'two_phase', not 'off'"
    assert facts.sampler_mismatch({**off, "noise_sampler": "off"}, off) is None
    assert facts.sampler_mismatch(off, off) is None


def test_sdxl_is_accepted_with_lab_arms_and_its_own_draw():
    got = facts.facts_here("sdxl_base_1.0", {"own": {}, "lab": LAB, "two_phase": {"noise_sampler": "two_phase"}})
    assert got["arms"]["own"]["effective"] == {}
    lab = got["arms"]["lab"]["effective"]
    assert lab["noise_sampler"] == "band_table" and lab["band_table"] == TABLE
    assert not set(lab) & timestep_keys.TIMESTEP_KEYS  # its own draw takes no timestep key
    assert got["arms"]["two_phase"]["effective"]["noise_sampler"] == "two_phase"


def test_sdxl_with_a_timestep_mode_arm_is_refused_naming_why():
    with pytest.raises(ValueError, match="sdxl_base_1.0 declares no flow-matching timestep sampling"):
        facts.facts_here("sdxl_base_1.0", {"lab": LAB, "radc": {"timestep_sampling": "radc"}})
    with pytest.raises(ValueError, match="declares no flow-matching timestep sampling"):
        facts.facts_here("sdxl_base_1.0", {"lab": {**LAB, "logit_normal_mu": 0.5}, "own": {}})


@pytest.mark.parametrize("key", ["timestep_sampling", "logit_normal_mu", "logit_normal_mean"])
def test_an_arm_with_a_noise_sampler_and_a_timestep_key_is_refused(key):
    with pytest.raises(ValueError, match=rf"arm lab sets noise_sampler band_table together with {key}"):
        facts.facts_here("moss-image-base", {"lab": {**LAB, key: "uniform" if key == "timestep_sampling" else 0.5},
                                             "own": {}})
    # Off with timestep keys is an ordinary arm.
    facts.facts_here("moss-image-base", {"a": {"noise_sampler": "off", "timestep_sampling": "uniform"}, "b": {}})


@pytest.mark.parametrize("definition_id", ["hidream_o1_image", "wan2.2-t2v-a14b", "wan2.2-i2v-a14b", "bernini-r-14b"])
def test_dual_expert_and_pixel_space_definitions_stay_refused_with_the_products_reason(definition_id):
    with pytest.raises(ValueError, match="Validation is unavailable for the .+ family in this version"):
        facts.facts_here(definition_id, {"lab": LAB, "own": {}})


def test_a_definition_without_validation_is_refused_with_the_products_reason(monkeypatch):
    from app.engine.core.pipeline import validation_split

    calls = []
    real = validation_split.refusal_reason

    def noting(*args):
        calls.append(args[1])
        return real(*args)

    monkeypatch.setattr(validation_split, "refusal_reason", noting)
    with pytest.raises(ValueError, match="Validation is unavailable for the .* family in this version"):
        facts.facts_here(NO_VALIDATION, {"a": {}})
    assert calls == [None]


def test_the_dry_runs_facts_child_refuses_a_definition_it_cannot_compare(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    env = {**os.environ, "MRLN_SETTINGS_PATH": str(settings), "MRLN_SERVER_LOG_PATH": str(tmp_path / "server.log"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    arms = {"a": {"timestep_sampling": "radc"}}
    with pytest.raises(ValueError) as here:
        facts.facts_here("sdxl_base_1.0", arms)
    with pytest.raises(RuntimeError) as child:
        facts.facts_in_child("sdxl_base_1.0", arms, env, sys.executable)
    # The refusal is the whole message: no exit code, no warnings, no traceback.
    assert str(child.value) == str(here.value)
    assert "declares no flow-matching timestep sampling" in str(child.value)
    assert "Traceback" not in str(child.value) and "\n" not in str(child.value)


def test_a_crashed_facts_child_reports_its_code_and_a_tail_cut_at_a_line(monkeypatch):
    lines = [f"W1130 warning line {i} about something deprecated" for i in range(80)]
    stderr = "\n".join([*lines, "Traceback (most recent call last):", "KeyError: 'boom'"]) + "\n"
    monkeypatch.setattr(facts, "run_child", lambda argv, env, timeout_s, what="": (1, "", stderr))
    with pytest.raises(RuntimeError) as crashed:
        facts.facts_in_child("moss-image-base", {"a": {}}, {}, sys.executable)
    text = str(crashed.value)
    head, tail = text.split(": ", 1)
    assert head == "the product facts child exited with 1"
    assert stderr.endswith(tail)
    assert stderr[len(stderr) - len(tail) - 1] == "\n"  # the tail starts at a line start
    assert len(tail) <= 1500 and "KeyError: 'boom'" in tail


CONTEXT = {"resolutions": [1024], "bands": 8, "steps": 64, "noise_draws": 2}


def _family_table(definition_id, **changes):
    from app.engine.core.band_seed import family_band_table

    options = {"resolutions": [1024], "bands": 8, "steps": 64, "sampler_floor": 0.01, "controller": False, **changes}
    return family_band_table(registry.get_definition(definition_id), **options)["table"]


def test_setup_parity_a_seeded_arm_gets_the_factorys_table():
    got = facts.facts_here("moss-image-base", {"own": {}, "seeded": SEEDED}, CONTEXT)
    seeded = got["arms"]["seeded"]
    assert seeded["effective"]["band_table"] == _family_table("moss-image-base")
    assert seeded["source"]["band_table"] == "seed"
    assert seeded["band_seed"]["resolutions"] == [1024]
    assert "band_seed" not in got["arms"]["own"]
    assert got["family"] == registry.get_definition("moss-image-base").family


def test_a_16_band_seeded_arm_is_probed_on_a_16_band_sampler():
    got = facts.facts_here("moss-image-base", {"own": {}, "seeded": SEEDED}, {**CONTEXT, "bands": 16})
    assert len(got["arms"]["seeded"]["effective"]["band_table"]) == 16
    explicit = {"noise_sampler": "band_table", "band_table": [0.0625] * 16}
    facts.facts_here("moss-image-base", {"own": {}, "explicit": explicit}, {**CONTEXT, "bands": 16})
    with pytest.raises(ValueError, match="arm explicit: .*16.*8|arm explicit: .*8.*16"):
        facts.facts_here("moss-image-base", {"own": {}, "explicit": explicit}, CONTEXT)


def test_setup_parity_a_video_seed_gets_the_factorys_table_at_the_jobs_frames():
    definition = registry.get_definition("ltx2-3-base")
    context = facts.normalised_context({**CONTEXT, "resolutions": [768], "num_frames": 49})
    reason, seeds = facts._seeds(definition, {"seeded": SEEDED}, context)
    assert reason is None
    assert seeds["seeded"]["table"] == _family_table("ltx2-3-base", resolutions=[768], num_frames=49)
    assert seeds["seeded"]["table"] != _family_table("ltx2-3-base", resolutions=[768], num_frames=81)
    assert seeds["seeded"]["recipe"]["latent_frames"] == 7  # 49 frames at the VAE's temporal downscale of 8


@pytest.mark.parametrize("sampler", [LAB, {"noise_sampler": "two_phase"}])
def test_an_unseeded_noise_sampler_arm_trains_at_a_resolution_that_is_no_square_bucket(sampler):
    got = facts.facts_here("moss-image-base", {"own": {}, "lab": sampler}, {**CONTEXT, "resolutions": [1000, 1024]})
    assert got["arms"]["lab"]["effective"]["noise_sampler"] == sampler["noise_sampler"]
    # A seeded arm draws its table at every resolution of the job: it keeps the map's refusal.
    with pytest.raises(ValueError, match="arm seeded: .*no family band table at 1000"):
        facts.facts_here("moss-image-base", {"own": {}, "seeded": SEEDED}, {**CONTEXT, "resolutions": [1000, 1024]})


def test_a_missing_context_or_resolution_falls_back_to_the_schemas():
    from app.engine.core.noise_map import DEFAULT_BANDS, MapOptions
    from app.engine.models.base import BaseTrainingConfig

    fields = BaseTrainingConfig.model_fields
    assert facts.normalised_context(None) == {
        "resolutions": fields["resolutions"].default, "bands": DEFAULT_BANDS, "steps": MapOptions().steps,
        "noise_draws": fields["validation_noise_draws"].default, "num_frames": fields["num_frames"].default}
    assert facts.normalised_context({"num_frames": 0})["num_frames"] == 0  # the frame rule's ceiling
    for resolutions in (None, []):
        got = facts.facts_here("moss-image-base", {"own": {}, "seeded": SEEDED}, {**CONTEXT, "resolutions": resolutions})
        assert got["arms"]["seeded"]["band_seed"]["resolutions"] == fields["resolutions"].default
    got = facts.facts_here("moss-image-base", {"own": {}, "lab": LAB})
    assert got["arms"]["lab"]["effective"]["band_table"] == TABLE


def test_a_controller_arm_is_refused_with_trainings_own_sentence():
    with pytest.raises(ValueError, match="needs noise_sampler band_table"):
        facts.facts_here("moss-image-base", {"own": {}, "ctrl": {"radc_controller_enabled": True}}, CONTEXT)
    ctrl = {**LAB, "radc_controller_enabled": True}
    with pytest.raises(ValueError, match="needs validation_noise_draws of 2 or more"):
        facts.facts_here("moss-image-base", {"own": {}, "ctrl": ctrl}, {**CONTEXT, "noise_draws": 1})
    got = facts.facts_here("moss-image-base", {"own": {}, "ctrl": ctrl}, CONTEXT)
    assert got["arms"]["ctrl"]["effective"]["radc_controller_enabled"] is True
    assert got["arms"]["ctrl"]["source"]["radc_controller_enabled"] == "arm"


def test_the_controllers_start_conditions_come_before_the_seed():
    ctrl = {**SEEDED, "radc_controller_enabled": True}
    # 1000 is no square bucket, so no seed can be drawn; the controller's sentence comes first.
    with pytest.raises(ValueError, match="arm ctrl: .*needs validation_noise_draws of 2 or more"):
        facts.facts_here("moss-image-base", {"own": {}, "ctrl": ctrl},
                         {**CONTEXT, "resolutions": [1000], "noise_draws": 1})


def test_a_seeded_arm_is_lifted_to_its_own_floor_and_a_controller_arm_to_the_controllers():
    ctrl = {**SEEDED, "radc_controller_enabled": True}
    got = facts.facts_here("moss-image-base", {"own": {}, "seeded": SEEDED, "ctrl": ctrl}, {**CONTEXT, "bands": 4})
    assert got["arms"]["seeded"]["band_seed"]["lift_floor"] == 0.01
    assert got["arms"]["ctrl"]["band_seed"]["lift_floor"] == 0.02
    assert got["arms"]["seeded"]["effective"]["band_table"] == _family_table("moss-image-base", bands=4)
    assert got["arms"]["ctrl"]["effective"]["band_table"] == _family_table("moss-image-base", bands=4, controller=True)


def test_a_family_that_cannot_take_the_band_table_is_refused_naming_why():
    from app.engine.core.pipeline import validation_split
    from app.engine.core.pipeline.pipeline_base import applies_noise_weight

    found = None
    for definition_id in registry.list_models():
        definition = registry.get_definition(definition_id)
        family = registry.get_family_class(definition.family)(definition, {})
        trainer = family.get_trainer_class()
        offers = validation_split.refusal_reason(getattr(family, "family_name", None) or definition.family,
                                                 getattr(trainer, "validation_timestep_domain", None), [], {}, {}) is None
        if offers and not applies_noise_weight(trainer):
            found = definition_id
            break
    assert found is not None, "no definition that offers validation computes its own step loss"
    with pytest.raises(ValueError, match="does not apply the importance weight"):
        facts.facts_here(found, {"own": {}, "lab": LAB}, CONTEXT)
    for definition_id in ("hidream_o1_image", "wan2.2-t2v-a14b", "wan2.2-i2v-a14b", "bernini-r-14b"):
        with pytest.raises(ValueError, match="Validation is unavailable"):
            facts.facts_here(definition_id, {"own": {}, "ctrl": {"radc_controller_enabled": True}}, CONTEXT)


def test_measurement_identity_a_run_that_ran_the_controller_is_not_an_arm_without_it():
    off = {**TABLE_EFFECTIVE}
    assert facts.sampler_mismatch({**off, "radc_controller_enabled": True}, off) == \
        "the run's radc_controller_enabled is True, not False"
    on = {**off, "radc_controller_enabled": True}
    assert facts.sampler_mismatch(off, on) == "the run's radc_controller_enabled is False, not True"
    assert facts.sampler_mismatch({**off, "radc_controller_enabled": False}, off) is None
    assert facts.sampler_mismatch(on, on) is None


TABLE_EFFECTIVE = {"noise_sampler": "band_table", "band_table": TABLE}


def test_an_arm_without_a_controller_key_records_none():
    got = facts.facts_here("moss-image-base", {"own": {}, "lab": LAB}, CONTEXT)
    for arm in ("own", "lab"):
        assert "radc_controller_enabled" not in got["arms"][arm]["effective"]


def _hf_world(monkeypatch, external):
    from app.core import hf_auth
    from app.core.schemas.model_overrides import ModelSettings, ModelSourceType
    from app.engine.utils.model_override_manager import ModelOverrideManager
    from app.engine.utils.model_utils import ModelPathResolver

    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(hf_auth, "_EXTERNAL_HF_TOKEN", external)
    monkeypatch.setattr(ModelOverrideManager, "get_all", staticmethod(lambda: ModelSettings(hf_token="saved-token")))
    monkeypatch.setattr(ModelOverrideManager, "resolve_effective_source", staticmethod(
        lambda definition_id: (ModelSourceType.HF_HUB, None, False)))
    seen = []
    monkeypatch.setattr(ModelPathResolver, "ensure_definition_cached", staticmethod(
        lambda definition: seen.append((os.environ.get("HF_TOKEN"), os.environ.get("HUGGING_FACE_HUB_TOKEN")))))
    return seen


def test_the_prefetch_downloads_with_the_token_saved_in_settings(monkeypatch):
    seen = _hf_world(monkeypatch, external="")
    facts.prefetch_here("moss-image-base")
    assert seen == [("saved-token", "saved-token")]


def test_an_environment_token_still_wins_over_the_saved_one_in_the_prefetch(monkeypatch):
    seen = _hf_world(monkeypatch, external="env-token")
    facts.prefetch_here("moss-image-base")
    assert seen == [("env-token", "env-token")]
