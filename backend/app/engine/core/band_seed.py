"""The family-seeded band table: the shares of a definition's own default draws over the
validation noise bands, as a band-table sampler (and the RADC controller) can start from.

One factory for every definition: the shares come from the noise-coordinate map
(:func:`noise_map.map_definition`, the definition's own trainer drawing its own timesteps), and
the floor lift is the controller's own :func:`constraints.feasible_base`. No family is named here.
CPU only, no weights.
"""
from __future__ import annotations

from collections.abc import Sequence

from app.engine.components.radc_controller import constraints
from app.engine.core import noise_map
from app.engine.models.base import BaseTrainingConfig

SOURCE = "family"
SAMPLER = "default"


class BandSeedUnavailable(ValueError):
    """A definition whose own draws give no band table, with the reason."""


def resolved_resolutions(resolutions: Sequence[int] | None) -> list[int]:
    """The job's resolutions, distinct and sorted; none given is the run-config schema's default."""
    if not resolutions:
        resolutions = BaseTrainingConfig.model_fields["resolutions"].default
    return sorted({int(r) for r in resolutions})


def mean_shares(definition, *, resolutions: Sequence[int] | None, bands: int, steps: int) -> list[float]:
    """The equal-weight mean, over ``resolutions``, of the band shares of ``definition``'s default
    draws in a simulated training of ``steps`` steps. A definition without a latent grid draws the
    same at every resolution, so it is mapped at the first one only.

    A resolution the map can't draw raises :class:`BandSeedUnavailable` with the map's reason."""
    sampler = noise_map.parse_sampler(SAMPLER)
    chosen = resolved_resolutions(resolutions)
    grid_free = noise_map.grid_free(definition, steps=steps, phases=1, bands=bands)
    rows = []
    for resolution in chosen[:1] if grid_free else chosen:
        row = noise_map.map_definition(definition, sampler, resolution, steps=steps, phases=1, bands=bands)
        if row["status"] != "mapped":
            raise BandSeedUnavailable(f"{definition.id} has no family band table at {resolution}: {row['reason']}")
        rows.append(row["all"]["shares"])
    if grid_free:
        rows *= len(chosen)  # the same row at every resolution, averaged as before
    return [sum(column) / len(rows) for column in zip(*rows, strict=True)]


def seed_limits(sampler_floor: float, *, controller: bool) -> constraints.Limits:
    """The floor a seeded table is lifted to: with the controller, the controller's own (the larger
    of its exploration mass per band and ``sampler_floor``), so the table is its version 0; without
    it, the band-table sampler's ``sampler_floor`` alone."""
    if controller:
        return constraints.Limits(sampler_floor=sampler_floor)
    return constraints.Limits(exploration_mass=0.0, sampler_floor=sampler_floor)


def lifted_table(shares: Sequence[float], *, resolutions: Sequence[int] | None, bands: int, steps: int,
                 sampler_floor: float, controller: bool) -> dict:
    """``{"table": [...], "recipe": {...}}``: :func:`mean_shares`' ``shares`` lifted by
    ``feasible_base`` to :func:`seed_limits`' floor, which the recipe records as ``lift_floor``.
    The recipe names every input."""
    opts = noise_map.MapOptions()
    limits = seed_limits(sampler_floor, controller=controller)
    return {
        "table": list(constraints.feasible_base(shares, limits)),
        "recipe": {
            "source": SOURCE,
            "sampler": SAMPLER,
            "resolutions": resolved_resolutions(resolutions),
            "bands": bands,
            "steps": steps,
            "draws_per_step": opts.draws_per_step,
            "seed": opts.seed,
            "latent_frames": opts.latent_frames,
            "sampler_floor": sampler_floor,
            "lift_floor": limits.floor(len(shares)),
        },
    }


def family_band_table(definition, *, resolutions: Sequence[int] | None, bands: int, steps: int,
                      sampler_floor: float, controller: bool) -> dict:
    """:func:`lifted_table` of :func:`mean_shares`: the definition's own band shares, lifted to
    ``sampler_floor`` (and, for a run with the controller, to the controller's floor)."""
    shares = mean_shares(definition, resolutions=resolutions, bands=bands, steps=steps)
    return lifted_table(shares, resolutions=resolutions, bands=bands, steps=steps, sampler_floor=sampler_floor,
                        controller=controller)
