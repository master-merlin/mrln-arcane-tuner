"""Product facts the comparison needs from the engine: each arm's effective sampler and the port
the trainer's loopback calls go to.

The engine imports torch, so the runner asks a child (``facts_in_child``); ``facts_here`` is
what that child runs. ``canonical_sampler`` and ``sampler_mismatch`` stay torch-free: they read
the sampler's names from ``timestep_keys``.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from app.core.sampler_compare.plan import BACKEND, SEED_KEY
from app.engine.models.base import BaseTrainingConfig
from app.engine.strategies.timestep_keys import (
    CONTROLLER_KEYS,
    NOISE_SAMPLER_KEYS,
    NOISE_SAMPLER_SCHEMA_DEFAULTS,
    PARAMETER_ALIASES,
    TIMESTEP_KEYS,
    TIMESTEP_PARAMETERS,
    TIMESTEP_SCHEMA_DEFAULTS,
    noise_sampler_setting,
)

MARKER = "SAMPLER-COMPARE-FACTS "
REFUSED_MARKER = "SAMPLER-COMPARE-REFUSED "
TAIL_CHARS = 1500
CHILD_TIMEOUT_S = 300
DOWNLOAD_TIMEOUT_S = 6 * 3600  # a missing model of tens of GB on a slow line, still bounded
MASKS_TIMEOUT_S = 3600  # every masked picture of a large dataset, made again once
KILL_WAIT_S = 30
_TOLERANCE = 1e-9


_TEXT_KEYS = frozenset({"timestep_sampling", "noise_sampler", "band_table_objective"})
_LIST_KEYS = frozenset({"fixed_sigmas", "band_table"})


def _canonical_value(key: str, value: Any) -> Any:
    if key in _TEXT_KEYS:
        return value
    if key in CONTROLLER_KEYS:
        return value.strip().lower() == "true" if isinstance(value, str) else bool(value)
    if key in _LIST_KEYS:
        return [float(v) for v in value] if isinstance(value, list) else value
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def canonical_sampler(config: dict) -> dict:
    """The config's timestep, noise sampler and controller keys under their canonical names, as
    training reads them: the canonical key first, else its older name. No defaults are added."""
    out: dict[str, Any] = {}
    for key in ("timestep_sampling", *TIMESTEP_PARAMETERS, *NOISE_SAMPLER_KEYS, *CONTROLLER_KEYS):
        if config.get(key) is not None:
            out[key] = _canonical_value(key, config[key])
            continue
        for alias in PARAMETER_ALIASES.get(key, ()):
            if config.get(alias) is not None:
                out[key] = _canonical_value(key, config[alias])
                break
    return out


def _logged_default(key: str) -> Any:
    if key in CONTROLLER_KEYS:  # the run-config schema's: the controller is off unless a run turns it on
        return BaseTrainingConfig.model_fields[key].default
    if key in NOISE_SAMPLER_SCHEMA_DEFAULTS:
        return NOISE_SAMPLER_SCHEMA_DEFAULTS[key]
    return TIMESTEP_SCHEMA_DEFAULTS.get(key)


def _differs(got: Any, want: Any) -> bool:
    if isinstance(got, float) and isinstance(want, float):
        return abs(got - want) > _TOLERANCE
    return got != want


def sampler_mismatch(logged_config: dict, effective: dict) -> str | None:
    """Why the sampler a run logged is not the effective one asked for, or None. A key the log
    carries under neither name counts as its schema default. An effective sampler without a noise
    sampler asks for it off, and one without the controller asks for the controller off."""
    logged = canonical_sampler(logged_config)
    wanted = {"noise_sampler": NOISE_SAMPLER_SCHEMA_DEFAULTS["noise_sampler"],
              **{key: _logged_default(key) for key in CONTROLLER_KEYS}, **effective}
    for key, want in wanted.items():
        got = logged.get(key, _logged_default(key))
        if not _differs(got, want):
            continue
        if key == "timestep_sampling":
            return f"the run's sampler is {got!r}, not {want!r}"
        return f"the run's {key} is {got!r}, not {want!r}"
    return None


def _own_draw(definition: Any) -> bool:
    """Whether the definition's trainer draws its own timesteps (``supports_flow_timestep_sampling``
    off): it takes no timestep key, only a noise sampler."""
    from app.engine.core.noise_map import capabilities

    return not capabilities(definition).get("supports_flow_timestep_sampling", True)


def normalised_context(context: dict | None) -> dict:
    """What a seeded table and the start conditions read (``plan.seed_context``), each key that is
    missing or empty filled from its source: the run-config schema's resolutions, noise draws and
    frame count (0 stays: the frame rule's default ceiling), the noise map's band count and steps."""
    from app.engine.core.band_seed import resolved_resolutions
    from app.engine.core.noise_map import DEFAULT_BANDS, MapOptions

    context = context or {}
    draws = context.get("noise_draws")
    frames = context.get("num_frames")
    return {
        "resolutions": resolved_resolutions(context.get("resolutions")),
        "bands": int(context.get("bands") or DEFAULT_BANDS),
        "steps": int(context.get("steps") or MapOptions().steps),
        "noise_draws": int(draws if draws is not None
                           else BaseTrainingConfig.model_fields["validation_noise_draws"].default),
        "num_frames": int(frames if frames is not None else BaseTrainingConfig.model_fields["num_frames"].default),
    }


def _seeds(definition: Any, arms: dict[str, dict], context: dict) -> tuple[str | None, dict[str, dict]]:
    """(why an arm's family-seeded table can't be made, or None; each seeded arm's table and recipe).
    The definition's band shares are mapped once, and lifted once per distinct floor and controller
    setting (an arm with the controller is lifted to the controller's floor too)."""
    from app.engine.core.band_seed import BandSeedUnavailable, latent_frames, lifted_table, mean_shares

    grid = {"resolutions": context["resolutions"], "bands": context["bands"], "steps": context["steps"]}
    frames = context["num_frames"]
    shares: list[float] | None = None
    lifted: dict[tuple[float, bool], dict] = {}
    out = {}
    for arm, settings in arms.items():
        if SEED_KEY not in settings:
            continue
        key = (float(noise_sampler_setting(settings, "band_table_floor")),
               canonical_sampler(settings).get("radc_controller_enabled", False))
        if key not in lifted:
            if shares is None:
                try:
                    shares = mean_shares(definition, **grid, num_frames=frames)
                except BandSeedUnavailable as exc:
                    return f"arm {arm}: {exc}", out
            lifted[key] = lifted_table(shares, **grid, sampler_floor=key[0], controller=key[1],
                                       latent_frames=latent_frames(definition, frames))
        out[arm] = lifted[key]
    return None, out


def _controller_refusal(arms: dict[str, dict], context: dict) -> str | None:
    """The controller's start conditions, as training checks them, for the first arm that misses one."""
    from app.engine.components.radc_controller.requirements import config_refusal

    for arm, settings in arms.items():
        reason = config_refusal({**settings, "validation_enabled": True,
                                 "validation_noise_draws": context["noise_draws"]})
        if reason:
            return f"arm {arm}: {reason}"
    return None


def _arm_refusal(definition: Any, arms: dict[str, dict], context: dict, seeds: dict[str, dict]) -> str | None:
    """The product's own setup and first draws of each arm with a noise sampler on (the seeded table
    in place of the directive), on the square bucket training makes at the job's first resolution."""
    from app.engine.core import noise_map

    for arm, settings in arms.items():
        if settings.get("noise_sampler", "off") in (None, "off"):
            continue
        config = {key: settings[key] for key in NOISE_SAMPLER_KEYS if key in settings}
        if arm in seeds:
            config["band_table"] = seeds[arm]["table"]
        # The shell builds the sampler from its config: the band count goes there.
        config["validation_timestep_bands"] = context["bands"]
        # The probe checks the sampler's setup and first draws, not the job's resolutions (training
        # snaps those to its buckets; a seeded arm's table was drawn at each of them already).
        resolution = noise_map.square_bucket(definition, context["resolutions"][0], steps=1, phases=1,
                                             bands=context["bands"])
        row = noise_map.map_definition(definition, noise_map.SamplerSpec(arm, config), resolution,
                                       steps=1, phases=1, bands=context["bands"])
        if row["status"] != "mapped":
            return f"arm {arm}: {row['reason']}"
    return None


def refusal(definition: Any, arms: dict[str, dict], own_draw: bool | None,
            context: dict) -> tuple[str | None, dict[str, dict]]:
    """(why no comparison can train ``definition`` with ``arms``, or None; each seeded arm's table
    and recipe): the product's own checks, as its trainer would make them once the weights are
    loaded. A definition whose trainer draws its own timesteps takes no timestep key (a noise
    sampler, or no setting, it takes), an arm with a noise sampler on sets no timestep key either,
    and every arm measures validation loss, which ``validation_split.refusal_reason`` refuses
    without the trainer's ``validation_timestep_domain``. Then, per arm, the controller's start
    conditions (training's own sentence), the family-seeded table, and the setup and first draws of
    a noise sampler. ``own_draw``: :func:`_own_draw`, or None to ask it; ``context``:
    :func:`normalised_context`'s output."""
    reason = _definition_refusal(definition, arms, own_draw) or _controller_refusal(arms, context)
    if reason:
        return reason, {}
    reason, seeds = _seeds(definition, arms, context)
    return reason or _arm_refusal(definition, arms, context, seeds), seeds


def _definition_refusal(definition: Any, arms: dict[str, dict], own_draw: bool | None) -> str | None:
    from app.engine.core.noise_map import NO_FLOW_SAMPLING
    from app.engine.core.pipeline import validation_split
    from app.engine.models.registry import registry

    if _own_draw(definition) if own_draw is None else own_draw:
        for arm, settings in arms.items():
            keys = sorted(set(settings) & TIMESTEP_KEYS)
            if keys:
                return (f"{definition.id} {NO_FLOW_SAMPLING}; arm {arm} sets {', '.join(keys)}, "
                        "which it does not take")
    for arm, settings in arms.items():
        # A noise sampler replaces the family's draw, so its timestep keys would go unread.
        sampler = settings.get("noise_sampler", "off")
        keys = sorted(set(settings) & TIMESTEP_KEYS)
        if sampler not in (None, "off") and keys:
            return (f"arm {arm} sets noise_sampler {sampler} together with {', '.join(keys)}, which no "
                    "draw reads while a noise sampler is on; leave those out or set noise_sampler off")
    family = registry.get_family_class(definition.family)(definition, {})
    trainer = family.get_trainer_class()
    return validation_split.refusal_reason(getattr(family, "family_name", None) or definition.family,
                                           getattr(trainer, "validation_timestep_domain", None), [], {}, {})


def hub_paths(definition: Any) -> list[str]:
    """Every component the loader fetches from the hub (``ModelPathResolver``'s ``huggingface:``
    paths, as ``model_utils`` prefetches them): ``isolation.model_source`` records each one's
    cached snapshot."""
    return sorted({c.path for c in definition.components.values()
                   if isinstance(getattr(c, "path", None), str) and c.path.startswith("huggingface:")})


def _effective(definition: Any, settings: dict, own_draw: bool, seed: dict | None) -> dict:
    """One arm's effective sampler and where each value comes from."""
    from app.engine.strategies.timestep_sampling import apply_family_timestep_defaults

    given = canonical_sampler(settings)
    effective: dict[str, Any] = {}
    source: dict[str, str] = {}
    if given.get("noise_sampler", "off") != "off":
        # A noise sampler replaces the timestep draw: its keys alone set what the run draws.
        for key in NOISE_SAMPLER_KEYS:
            effective[key] = given.get(key, _canonical_value(key, NOISE_SAMPLER_SCHEMA_DEFAULTS[key]))
            source[key] = "arm" if key in given else "schema"
        if seed is not None:
            effective["band_table"] = _canonical_value("band_table", seed["table"])
            source["band_table"] = "seed"
    elif not own_draw:  # a definition that draws its own way takes no key
        config = apply_family_timestep_defaults(definition, copy.deepcopy(settings))
        filled = canonical_sampler(config)
        for key in ("timestep_sampling", *TIMESTEP_PARAMETERS):
            if key in filled:
                effective[key] = filled[key]
                source[key] = "arm" if key in given else "family"
            elif key in TIMESTEP_SCHEMA_DEFAULTS:
                effective[key] = _canonical_value(key, TIMESTEP_SCHEMA_DEFAULTS[key])
                source[key] = "schema"
    for key in CONTROLLER_KEYS:
        if key in given:
            effective[key], source[key] = given[key], "arm"
    out = {"effective": effective, "source": source}
    if seed is not None:
        out["band_seed"] = seed["recipe"]
    return out


class Refused(ValueError):
    """The comparison can't run as asked; its message is the one sentence the user reads."""


def facts_here(definition_id: str, arms: dict[str, dict], context: dict | None = None) -> dict:
    """The facts, resolved in this process (it imports the engine, and with it torch). A definition
    no comparison can train (``refusal``) raises ``Refused`` naming why. ``context`` is what a
    seeded table and the controller's start conditions read (:func:`normalised_context`)."""
    from app.engine.core.pipeline.pipeline_data import _resolve_api_port
    from app.engine.models.registry import registry

    context = normalised_context(context)
    registry.initialize()
    definition = registry.get_definition(definition_id)
    if definition is None:
        raise Refused(f"no model definition {definition_id!r}")
    own_draw = _own_draw(definition)
    reason, seeds = refusal(definition, arms, own_draw, context)
    if reason:
        raise Refused(f"the comparison can't train {definition_id}: {reason}")
    resolved = {arm: _effective(definition, settings, own_draw, seeds.get(arm)) for arm, settings in arms.items()}
    return {"api_port": _resolve_api_port(), "family": definition.family, "arms": resolved,
            "hub_paths": hub_paths(definition), "local_hub_paths": loader_hub_paths(definition)}


class ChildrenSurvived(RuntimeError):
    """A child (a backend, a trainer, or a preparation child) outlived its kill: nothing more may
    start beside it on this machine. ``stop`` is the queue's stop once the queue has recorded the run."""

    stop: str | None = None


def kill_all(processes: list[psutil.Process], wait_s: float) -> list[psutil.Process]:
    """Kill every process given and wait up to ``wait_s`` for them to end; -> those not shown
    ended (``still_running``)."""
    deadline = time.monotonic() + wait_s
    for p in processes:
        try:
            p.kill()
        except psutil.Error:
            pass  # gone, or not ours to kill: the wait below decides
    try:
        return psutil.wait_procs(processes, timeout=wait_s)[1]
    except psutil.Error:  # a wait it can't make: whatever isn't shown ended counts as alive
        alive = still_running(processes)
        while alive and time.monotonic() < deadline:
            time.sleep(0.1)
            alive = still_running(alive)
        return alive


def still_running(processes: list[psutil.Process]) -> list[psutil.Process]:
    """Those of ``processes`` not shown ended. Only a process that is gone (its pid ended or now
    another process's) or a zombie or dead one is dropped; one that can't be inspected (access
    denied, or any other error) counts as still running."""
    out = []
    for p in processes:
        try:
            if not p.is_running() or p.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                continue
        except psutil.NoSuchProcess:  # a ZombieProcess too
            continue
        except psutil.Error:
            pass  # can't tell: alive
        out.append(p)
    return out


def survived_kill(processes: list, wait_s: float, unlisted: set[int] | frozenset[int] = frozenset()) -> str:
    """The reason ``ChildrenSurvived`` gives for ``processes`` outliving a kill, and for the roots in
    ``unlisted``, whose processes could not be listed, so that their end can't be shown."""
    parts = []
    if processes:
        pids = ", ".join(str(p.pid) for p in processes)
        parts.append(f"process{'es' if len(processes) > 1 else ''} {pids} survived a kill for {wait_s:g} s")
    if unlisted:
        roots = ", ".join(str(pid) for pid in sorted(unlisted))
        parts.append(f"the processes under process{'es' if len(unlisted) > 1 else ''} {roots} could not be "
                     "listed: their end after the kill is unverified")
    return "; ".join(parts)


def tree(pid: int, unlisted: set[int] | None = None) -> list[psutil.Process]:
    """The process ``pid`` and everything under it that could be listed. A root shown gone gives
    nothing; a root that can't be opened, or whose children can't be listed, is added to
    ``unlisted`` (what it started can't be shown ended), and the root itself is still given when
    it could be opened, to be killed and waited for."""
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return []
    except psutil.Error:
        if unlisted is not None:
            unlisted.add(pid)
        return []
    try:
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:  # the root ended while listed
        return [root]
    except psutil.Error:
        if unlisted is not None:
            unlisted.add(pid)
        return [root]


def run_child(argv: list[str], env: dict[str, str], timeout_s: float,
              what: str = "a child") -> tuple[int, str, str]:
    """(exit code, stdout, stderr) of ``argv``; past ``timeout_s`` it and every process under it
    are killed and ``subprocess.TimeoutExpired`` raises, or, when one of them outlives the kill
    (still running, still holding the pipes, or under it unlisted: ``tree``), ``ChildrenSurvived``
    naming ``what``."""
    proc = subprocess.Popen(argv, cwd=BACKEND, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as expired:
        unlisted: set[int] = set()
        alive = kill_all(tree(proc.pid, unlisted), KILL_WAIT_S)
        held = False
        try:
            proc.communicate(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            held = True  # something under it still holds the pipes
        alive = still_running(alive) or ([proc] if held else [])
        if alive or unlisted:
            raise ChildrenSurvived(f"{what} passed its {timeout_s:g} s and "
                                   f"{survived_kill(alive, KILL_WAIT_S, unlisted)}") from None
        raise expired from None
    return proc.returncode, out, err


def tail(text: str) -> str:
    """The last ``TAIL_CHARS`` of ``text``, starting at a line start rather than mid-word."""
    if len(text) <= TAIL_CHARS:
        return text
    cut = text[-TAIL_CHARS:]
    if text[-TAIL_CHARS - 1] == "\n":
        return cut
    newline = cut.find("\n")
    return cut[newline + 1:] if newline != -1 else cut


def _marked(stdout: str, marker: str) -> Any:
    """The JSON on the last ``marker`` line of ``stdout``, or None."""
    return next((json.loads(line[len(marker):]) for line in reversed(stdout.splitlines())
                 if line.startswith(marker)), None)


def facts_in_child(definition_id: str, arms: dict[str, dict], env: dict[str, str], python: str,
                   context: dict | None = None) -> dict:
    """``facts_here`` in a child of ``python`` under ``env``, bounded by ``CHILD_TIMEOUT_S``."""
    argv = [python, "-m", "app.core.sampler_compare.facts", definition_id, json.dumps(arms)]
    if context is not None:
        argv.append(json.dumps(context))
    try:
        code, stdout, stderr = run_child(argv, env, CHILD_TIMEOUT_S, what="the product facts child")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"the product facts child did not answer within {CHILD_TIMEOUT_S} s") from None
    if code != 0:
        refused = _marked(stdout, REFUSED_MARKER)
        if refused is not None:
            raise RuntimeError(refused)
        raise RuntimeError(f"the product facts child exited with {code}: {tail(stderr)}")
    found = _marked(stdout, MARKER)
    if found is None:
        raise RuntimeError(f"the product facts child printed no facts: {tail(stdout)}")
    return found


def _family_loader(definition: Any) -> Any:
    """The family's own component loader (the one ``GenericComponentLoader`` subclass its
    ``loader`` module defines, which its trainer builds), on the CPU; nothing is loaded."""
    import importlib
    import inspect

    from app.engine.core.pipeline.loader_base import GenericComponentLoader

    module = importlib.import_module(f"app.engine.models.families.{definition.family}.loader")
    found = [cls for _, cls in inspect.getmembers(module, inspect.isclass)
             if issubclass(cls, GenericComponentLoader) and cls.__module__ == module.__name__]
    if len(found) != 1:
        raise RuntimeError(f"family {definition.family} defines {len(found)} component loaders, not one")
    return found[0]("cpu")


def loader_hub_paths(definition: Any) -> list[str]:
    """The ``huggingface:`` paths the family's loader still resolves from the hub under a local
    Diffusers root: its own ``_resolve_component_path`` for every component of its manifest, run
    against an empty stand-in root, with ``ModelPathResolver.resolve`` only noting hub paths."""
    import tempfile

    from app.engine.utils.model_utils import ModelPathResolver

    loader, seen = _family_loader(definition), set()
    real = ModelPathResolver.resolve
    with tempfile.TemporaryDirectory(prefix="sampler-compare-root-") as root:
        def noting(path_str, base_dir=None, *, local_files_only=False):
            if isinstance(path_str, str) and path_str.startswith("huggingface:"):
                seen.add(path_str)
                return os.path.join(root, "hub")
            return real(path_str, base_dir, local_files_only=local_files_only)

        ModelPathResolver.resolve = staticmethod(noting)
        try:
            for spec in loader.get_component_manifest(definition):
                loader._resolve_component_path(spec, definition, root)
        finally:
            ModelPathResolver.resolve = staticmethod(real)
    return sorted(seen)


def prefetch_here(definition_id: str) -> None:
    """Download what the definition loads from the hub and the cache lacks, the product's way
    (``ModelPathResolver.ensure_definition_cached``, which leaves a local override alone), and
    under a local Diffusers root the hub components its loader still resolves (``loader_hub_paths``).
    The hub token is applied first, as the backend and the trainer apply it at their start."""
    from app.core.hf_auth import apply_hf_auth
    from app.core.schemas.model_overrides import ModelSourceType
    from app.engine.models.registry import registry
    from app.engine.utils.model_override_manager import ModelOverrideManager
    from app.engine.utils.model_utils import ModelPathResolver

    apply_hf_auth(ModelOverrideManager.get_all().hf_token)
    registry.initialize()
    definition = registry.get_definition(definition_id)
    if definition is None:
        raise ValueError(f"no model definition {definition_id!r}")
    ModelPathResolver.ensure_definition_cached(definition)
    source_type, _, _ = ModelOverrideManager.resolve_effective_source(definition.id)
    if source_type == ModelSourceType.LOCAL_DIFFUSERS:
        for path in loader_hub_paths(definition):
            ModelPathResolver.resolve(path, local_files_only=False)


def prefetch_in_child(definition_id: str, env: dict[str, str], python: str) -> None:
    """``prefetch_here`` in a child of ``python`` under ``env``, bounded by ``DOWNLOAD_TIMEOUT_S``."""
    argv = [python, "-m", "app.core.sampler_compare.facts", "--prefetch", definition_id]
    try:
        code, _, stderr = run_child(argv, env, DOWNLOAD_TIMEOUT_S, what="the weight download")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"the weight download did not finish within {DOWNLOAD_TIMEOUT_S / 3600:g} h") from None
    if code != 0:
        raise RuntimeError(f"the weight download exited with {code}: {tail(stderr)}")


def rebuild_masks_here(dataset: str, opacity: float) -> dict:
    """The masked pictures of ``dataset`` made again the way the trainer makes them for a job with
    ``recreate_masks`` (``pipeline_data``: ``MaskingService().mass_apply(path, opacity,
    overwrite=True)``); -> its counts and the stems of every mask whose picture was not written."""
    from app.core.masking.masking_service import MaskingService

    masks, masked = Path(dataset) / "masks", Path(dataset) / "masked"
    stems = sorted(os.path.splitext(name)[0] for name in os.listdir(masks)
                   if name.lower().endswith(".png")) if masks.is_dir() else []

    def written(stem: str) -> int | None:
        path = masked / f"{stem}.jpg"
        return path.stat().st_mtime_ns if path.exists() else None

    before = {stem: written(stem) for stem in stems}
    result = MaskingService().mass_apply(str(dataset), opacity, overwrite=True)
    failed = [stem for stem in stems if written(stem) is None or written(stem) == before[stem]]
    return {"applied": result["applied"], "skipped": result["skipped"], "failed": failed}


def rebuild_masks_in_child(dataset: Path, opacity: float, env: dict[str, str], python: str) -> None:
    """``rebuild_masks_here`` in a child of ``python`` under ``env``, bounded by ``MASKS_TIMEOUT_S``;
    raises naming every mask whose picture could not be rebuilt."""
    argv = [python, "-m", "app.core.sampler_compare.facts", "--masks", str(dataset), repr(float(opacity))]
    try:
        code, stdout, stderr = run_child(argv, env, MASKS_TIMEOUT_S, what="rebuilding the masked pictures")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"rebuilding the masked pictures did not finish within {MASKS_TIMEOUT_S} s") from None
    if code != 0:
        raise RuntimeError(f"rebuilding the masked pictures exited with {code}: {tail(stderr)}")
    result = _marked(stdout, MARKER)
    if result is None:
        raise RuntimeError(f"rebuilding the masked pictures printed no result: {tail(stdout)}")
    if result["failed"] or result["skipped"]:
        names = ", ".join(result["failed"]) or f"{result['skipped']} skipped"
        raise RuntimeError(f"the masked pictures of {names} could not be rebuilt from their masks; nothing "
                           "trained: fix those masks, or set recreate_masks off in the reference job")


def main(argv: list[str]) -> int:
    if argv[:1] == ["--prefetch"]:
        prefetch_here(argv[1])
        return 0
    if argv[:1] == ["--masks"]:
        sys.stdout.write(MARKER + json.dumps(rebuild_masks_here(argv[1], float(argv[2]))) + "\n")
        sys.stdout.flush()
        return 0
    definition_id, arms, *rest = argv
    context = json.loads(rest[0]) if rest else None
    try:
        found = facts_here(definition_id, json.loads(arms), context)
    except Refused as exc:  # the user reads this sentence alone, not a traceback under the engine's warnings
        sys.stdout.write(REFUSED_MARKER + json.dumps(str(exc)) + "\n")
        sys.stdout.flush()
        return 2
    sys.stdout.write(MARKER + json.dumps(found) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
