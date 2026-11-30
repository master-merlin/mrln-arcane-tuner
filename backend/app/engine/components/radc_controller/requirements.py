"""The RADC controller's start conditions, read from a run config alone (no torch).

Training raises the sentence before it builds the controller; a tool that checks a run config
before training asks the same function, so both name the same missing setting in the same order.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.engine.strategies.timestep_keys import noise_sampler_name


def config_refusal(config: Mapping[str, Any]) -> str | None:
    """Why a run config with ``radc_controller_enabled`` cannot start the controller, or None.

    None when the controller is off (nothing else is read) or every condition holds: validation
    on, 2 or more noise draws, and the band-table noise sampler."""
    if not config.get("radc_controller_enabled", False):
        return None
    if not config.get("validation_enabled", False):
        return (
            "radc_controller_enabled needs validation_enabled: the RADC controller moves the band "
            "table from the held-out validation passes, and this run measures none"
        )
    draws = config.get("validation_noise_draws")
    draws = 1 if draws is None else int(draws)
    if draws < 2:
        return (
            "radc_controller_enabled needs validation_noise_draws of 2 or more: the RADC controller "
            f"moves a band only when the noise draws agree, and this run measures {draws}"
        )
    sampler = noise_sampler_name(config)
    if sampler != "band_table":
        return (
            "radc_controller_enabled needs noise_sampler band_table: the RADC controller moves the "
            f"band table, and this run's noise_sampler is {sampler!r}"
        )
    return None
