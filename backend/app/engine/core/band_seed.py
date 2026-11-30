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


def seed_limits(sampler_floor: float) -> constraints.Limits:
    """The controller's limits for a sampler with ``band_table_floor`` ``sampler_floor``, as
    training builds them."""
    return constraints.Limits(sampler_floor=sampler_floor)


def resolved_resolutions(resolutions: Sequence[int] | None) -> list[int]:
    """The job's resolutions, distinct and sorted; none given is the run-config schema's default."""
    if not resolutions:
        resolutions = BaseTrainingConfig.model_fields["resolutions"].default
    return sorted({int(r) for r in resolutions})


def family_band_table(definition, *, resolutions: Sequence[int] | None, bands: int, steps: int,
                      sampler_floor: float) -> dict:
    """``{"table": [...], "recipe": {...}}``: the equal-weight mean, over ``resolutions``, of the
    band shares of ``definition``'s default draws in a simulated training of ``steps`` steps,
    lifted to ``sampler_floor`` as the controller lifts its base. The recipe names every input.

    A resolution the map can't draw raises :class:`BandSeedUnavailable` with the map's reason."""
    sampler = noise_map.parse_sampler(SAMPLER)
    chosen = resolved_resolutions(resolutions)
    rows = []
    for resolution in chosen:
        row = noise_map.map_definition(definition, sampler, resolution, steps=steps, phases=1, bands=bands)
        if row["status"] != "mapped":
            raise BandSeedUnavailable(f"{definition.id} has no family band table at {resolution}: {row['reason']}")
        rows.append(row["all"]["shares"])
    mean = [sum(column) / len(rows) for column in zip(*rows, strict=True)]
    table = list(constraints.feasible_base(mean, seed_limits(sampler_floor)))
    opts = noise_map.MapOptions()
    return {
        "table": table,
        "recipe": {
            "source": SOURCE,
            "sampler": SAMPLER,
            "resolutions": chosen,
            "bands": bands,
            "steps": steps,
            "draws_per_step": opts.draws_per_step,
            "seed": opts.seed,
            "latent_frames": opts.latent_frames,
            "sampler_floor": sampler_floor,
        },
    }
