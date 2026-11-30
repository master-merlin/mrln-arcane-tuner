"""The RADC controller's start conditions, read from a run config alone: one function that
training raises with and a tool that checks a config before training asks."""
from __future__ import annotations

from app.engine.components.radc_controller.requirements import config_refusal


def test_each_missing_setting_is_named_in_trainings_order():
    config = {"radc_controller_enabled": True}
    assert config_refusal(config).startswith("radc_controller_enabled needs validation_enabled")

    config["validation_enabled"] = True
    reason = config_refusal(config)
    assert "needs validation_noise_draws of 2 or more" in reason
    assert reason.endswith("this run measures 1")

    config["validation_noise_draws"] = 2
    assert config_refusal(config).endswith("this run's noise_sampler is 'off'")

    config["noise_sampler"] = "band_table"
    assert config_refusal(config) is None


def test_off_reads_nothing():
    assert config_refusal({}) is None
    assert config_refusal({"radc_controller_enabled": False, "validation_noise_draws": 0}) is None
