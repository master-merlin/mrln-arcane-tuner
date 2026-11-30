"""The run-config keys of the timestep sampler, and their schema defaults.

Torch-free, so a process that must not load torch (a tool that watches a run) reads the same
names the sampler reads. ``timestep_sampling`` re-exports every name here.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The run-config keys that parameterize a timestep mode. A definition may state a family default for
# each as ``timestep.<key>`` in ``architecture_params`` (or as ``<key>`` in its ``defaults:``).
TIMESTEP_PARAMETERS: tuple[str, ...] = (
    "logit_normal_mu",
    "logit_normal_sigma",
    "mode_scale",
    "flux_shift_base",
    "flux_shift_max",
    "model_shift_std",
    "timestep_uniform_prob",
    "radc_start",
    "radc_end",
    "radc_width",
    "radc_res_influence",
    "radc_uniform_prob",
    "fixed_sigmas",
)

# Older names the sampler still reads for a parameter: a config that carries one has set it.
PARAMETER_ALIASES: dict[str, tuple[str, ...]] = {
    "logit_normal_mu": ("logit_normal_mean",),
    "logit_normal_sigma": ("logit_normal_std",),
}

# The run-config schema's own defaults for the timestep keys (``BaseTrainingConfig``'s; a test
# pins the two equal): the value for a config that names none, of a definition that names none.
TIMESTEP_SCHEMA_DEFAULTS: dict[str, Any] = {
    "timestep_sampling": "logit_normal",
    "logit_normal_mu": 0.0,
    "logit_normal_sigma": 1.0,
    "mode_scale": 1.5,
    "flux_shift_base": 0.5,
    "flux_shift_max": 1.16,
    "model_shift_std": 1.0,
    "timestep_uniform_prob": 0.1,
    "radc_start": 0.8,
    "radc_end": 0.2,
    "radc_width": 0.5,
    "radc_res_influence": 0.15,
    "radc_uniform_prob": 0.0,
}

# Every run-config key that sets the timestep draw: the mode, each parameter and its older names.
TIMESTEP_KEYS: frozenset[str] = frozenset({
    "timestep_sampling", *TIMESTEP_PARAMETERS, *(name for names in PARAMETER_ALIASES.values() for name in names),
})

# The opt-in noise samplers (``strategies.noise_samplers``): when ``noise_sampler`` is not
# ``off``, the shared pipeline draws a noise fraction from one of them instead of the family's own
# ``timestep_sampling`` draw. Schema defaults, pinned equal to ``BaseTrainingConfig``'s by a test.
NOISE_SAMPLER_SCHEMA_DEFAULTS: dict[str, Any] = {
    "noise_sampler": "off",
    "two_phase_warm_fraction": 0.3,
    "two_phase_transition_fraction": 0.3,
    "two_phase_middle_width": 1.0,
    "two_phase_end_uniform": 1.0,
    "band_table": None,
    "band_table_floor": 0.01,
    "band_table_objective": "reweighted",
}

# Every run-config key of the opt-in noise samplers.
NOISE_SAMPLER_KEYS: tuple[str, ...] = tuple(NOISE_SAMPLER_SCHEMA_DEFAULTS)

# The opt-in RADC controller's run-config keys, each a bool: it moves the band-table noise
# sampler's table, so none of them is a timestep-sampling parameter.
CONTROLLER_KEYS: tuple[str, ...] = ("radc_controller_enabled",)


def noise_sampler_setting(config: Mapping[str, Any], key: str) -> Any:
    """A noise sampler key's value: the config's, else its schema default (no family has one)."""
    value = config.get(key)
    return NOISE_SAMPLER_SCHEMA_DEFAULTS[key] if value is None or value == "" else value


def noise_sampler_name(config: Mapping[str, Any]) -> str:
    """The configured noise sampler; ``off`` when the config names none."""
    return noise_sampler_setting(config, "noise_sampler")


def noise_sampler_objective(config: Mapping[str, Any]) -> str:
    """What the sampler's draws optimize: ``fixed_target`` keeps the configured table's objective;
    ``reweighted`` (two-phase always) lets the draw change it."""
    if noise_sampler_name(config) == "band_table":
        return noise_sampler_setting(config, "band_table_objective")
    return "reweighted"


def noise_sampler_labels(config: dict[str, Any]) -> dict[str, str]:
    """The labels a LoRA header and the step log carry: none when the sampler is off."""
    if noise_sampler_name(config) == "off":
        return {}
    return {
        "ss_noise_sampler": noise_sampler_name(config),
        "ss_noise_sampler_objective": noise_sampler_objective(config),
    }


def without_off_noise_sampler(config: dict[str, Any]) -> dict[str, Any]:
    """The config a checkpoint records: with the sampler off, a copy without any of its keys, so an
    off run writes what a run that never had them writes; with it on, the config itself."""
    if noise_sampler_name(config) != "off":
        return config
    return {key: value for key, value in config.items() if key not in NOISE_SAMPLER_KEYS}
