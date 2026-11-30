"""The family-seeded band table over every registered definition: the shares of the definition's
own default draws, lifted to the sampler's floor by the controller's own ``feasible_base``.

CPU only, no weights: each definition's own trainer class draws its own timesteps.
"""
from __future__ import annotations

import ast
import inspect
import re

import pytest
import torch

from app.engine.components.radc_controller.constraints import Limits, feasible_base
from app.engine.components.radc_controller.controller import RadcController
from app.engine.core import band_seed, noise_map
from app.engine.core.band_seed import BandSeedUnavailable, family_band_table
from app.engine.core.noise_map import MapOptions
from app.engine.core.pipeline.noise_bands import band_shares, noise_fraction_of
from app.engine.models.registry import registry
from app.engine.strategies.band_policy import BandPolicy
from app.engine.strategies.noise_samplers import make_noise_sampler

pytestmark = pytest.mark.usefixtures("initialized_registry")

BANDS, STEPS, RESOLUTION, FLOOR = 8, 64, 1024, 0.01
# A definition with a latent grid whose default draw the seed maps (asserted where it is used).
SEEDED = "moss-image-base"
registry.initialize()
DEFINITION_IDS = registry.list_models()
# Every registry family name and definition id.
NAMES = frozenset(DEFINITION_IDS) | {registry.get_definition(i).family for i in DEFINITION_IDS}
# The map's reason for a definition whose own draws it can't map, in BandSeedUnavailable's sentence.
_UNMAPPED = re.compile(rf"has no family band table at {RESOLUTION}: \S")


def _own_draws_shares(definition) -> list[float]:
    """The band shares of ``definition``'s own default draws, drawn here as the training loop draws
    them: the map's seed, draw count, latent shape and step hooks, and no ambient RNG state."""
    opts = MapOptions()
    caps = noise_map.capabilities(definition)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(opts.seed)
        trainer = noise_map.sampling_shell(definition, {"seed": opts.seed}, STEPS)
        downscale = None if caps.get("is_audio_family") else noise_map.latent_downscale(definition, caps)
        cells = noise_map._PROBE_CELLS[0] if downscale is None else RESOLUTION // downscale[0]
        latents = noise_map.latents_for(definition, cells, opts.latent_frames, opts.draws_per_step, caps)
        hook = getattr(trainer.driver, "on_optimizer_step", None)
        draws = []
        for step in range(STEPS):
            trainer.global_step = step
            if hook is not None:
                hook(step - 1)
            timesteps, _ = trainer.draw_training_timesteps(opts.draws_per_step, latents, latents)
            draws.append(timesteps.reshape(-1))
            trainer._latch_noise_policy(step)
        like = noise_map.latents_for(definition, 2, 4 if caps.get("is_audio_family") else 3, 1, caps)
        return band_shares(noise_fraction_of(trainer, torch.cat(draws), like), BANDS)


def _difference(definition, own_shares: list[float]) -> str | None:
    """Why the factory's table differs from ``own_shares`` (:func:`_own_draws_shares`) lifted to the
    floor, or None."""
    table = family_band_table(definition, resolutions=[RESOLUTION], bands=BANDS, steps=STEPS,
                              sampler_floor=FLOOR, controller=True)["table"]
    expected = feasible_base(own_shares, Limits(sampler_floor=FLOOR))
    if len(table) != len(expected) or any(abs(a - b) > 1e-12 for a, b in zip(table, expected, strict=True)):
        return f"{definition.id}: {table} != {list(expected)}"
    return None


def test_the_registry_has_every_definition():
    assert len(DEFINITION_IDS) >= 32


@pytest.mark.parametrize("definition_id", DEFINITION_IDS)
def test_setup_parity_every_definition_gets_the_shares_of_its_own_draws(definition_id):
    definition = registry.get_definition(definition_id)
    try:
        table = family_band_table(definition, resolutions=[RESOLUTION], bands=BANDS, steps=STEPS,
                                  sampler_floor=FLOOR, controller=True)["table"]
    except BandSeedUnavailable as exc:
        # Refused only with the map's own reason for a row it can't draw.
        assert _UNMAPPED.search(str(exc)), str(exc)
        return
    expected = feasible_base(_own_draws_shares(definition), Limits(sampler_floor=FLOOR))
    assert table == pytest.approx(list(expected), abs=1e-12, rel=0)


# The positive control below also proves some definition is seeded (SEEDED's table matches).
def test_positive_control_a_wrong_share_source_is_reported(monkeypatch):
    definition = registry.get_definition(SEEDED)
    shares = _own_draws_shares(definition)
    assert shares != shares[::-1]  # asymmetric, so a reversal shows
    assert _difference(definition, shares) is None
    real = noise_map.map_definition

    def reversed_shares(*args, **kwargs):
        row = real(*args, **kwargs)
        row["all"]["shares"] = row["all"]["shares"][::-1]
        return row

    monkeypatch.setattr(noise_map, "map_definition", reversed_shares)
    assert _difference(definition, shares) is not None


def _names_found(source: str) -> list[str]:
    """Every registry family name and definition id (:data:`NAMES`) ``source`` holds as a string,
    and ``definition.family`` where the source reads a definition's family."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.extend(name for name in NAMES if name == node.value or f'"{name}"' in node.value
                         or f"'{name}'" in node.value)
        elif isinstance(node, ast.Attribute) and node.attr == "family":
            found.append("definition.family")
    return sorted(set(found))


def test_new_family_never_bypasses_shared_factory_the_seed_module_names_no_family():
    assert _names_found(inspect.getsource(band_seed)) == []


def test_positive_control_the_name_scanner_finds_a_family_and_a_definition_id():
    family = registry.get_definition(SEEDED).family
    assert family in _names_found(f'if definition.family == "{family}": pass\n')
    assert _names_found(f'DEFAULT = "{SEEDED}"\n') == [SEEDED]


def test_the_seeded_table_is_the_controllers_version_0_and_the_samplers_table():
    definition = registry.get_definition(SEEDED)
    table = family_band_table(definition, resolutions=[RESOLUTION], bands=BANDS, steps=STEPS,
                              sampler_floor=FLOOR, controller=True)["table"]
    assert RadcController(table, 100, 0, Limits(sampler_floor=FLOOR)).policy == BandPolicy(0, tuple(table))
    make_noise_sampler({"noise_sampler": "band_table", "band_table": table}, band_count=BANDS, seed=0)
    assert min(table) >= FLOOR
    assert abs(sum(table) - 1) <= 1e-6


def test_a_resolution_training_makes_no_bucket_of_is_refused_with_the_maps_reason():
    definition = registry.get_definition(SEEDED)
    with pytest.raises(BandSeedUnavailable,
                       match="has no family band table at 1000: resolution 1000 is no square bucket training makes"):
        family_band_table(definition, resolutions=[1000], bands=BANDS, steps=STEPS, sampler_floor=FLOOR,
                          controller=True)


def test_a_table_without_the_controller_is_lifted_to_the_samplers_floor_only():
    shares = [0.997, 0.001, 0.001, 0.001]
    grid = {"resolutions": [RESOLUTION], "bands": 4, "steps": STEPS, "sampler_floor": FLOOR}
    alone = band_seed.lifted_table(shares, **grid, controller=False)
    with_controller = band_seed.lifted_table(shares, **grid, controller=True)
    assert FLOOR <= min(alone["table"]) < FLOOR + 1e-9
    assert Limits().exploration_mass / 4 <= min(with_controller["table"]) < Limits().exploration_mass / 4 + 1e-9
    assert (alone["recipe"]["lift_floor"], with_controller["recipe"]["lift_floor"]) == (FLOOR, 0.02)
    # Where both floors agree (8 bands at 0.01), the table is the same either way.
    eight = [0.993] + [0.001] * 7
    agree = {**grid, "bands": BANDS}
    assert band_seed.lifted_table(eight, **agree, controller=False)["table"] == \
        band_seed.lifted_table(eight, **agree, controller=True)["table"] == \
        list(feasible_base(eight, Limits(sampler_floor=FLOOR)))


def test_the_recipe_names_every_input():
    definition = registry.get_definition(SEEDED)
    recipe = family_band_table(definition, resolutions=[1024, 512, 1024], bands=BANDS, steps=STEPS,
                               sampler_floor=FLOOR, controller=True)["recipe"]
    assert recipe["resolutions"] == [512, 1024]
    assert (recipe["bands"], recipe["steps"], recipe["sampler_floor"], recipe["source"]) == (8, 64, 0.01, "family")
    assert recipe["sampler"] == "default"
    assert recipe["lift_floor"] == 0.01
    opts = MapOptions()
    assert (recipe["draws_per_step"], recipe["seed"], recipe["latent_frames"]) == (
        opts.draws_per_step, opts.seed, opts.latent_frames)
