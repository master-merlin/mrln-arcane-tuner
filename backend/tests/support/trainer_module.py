"""The one way a test loads ``run_trainer`` in-process.

Importing ``run_trainer`` sets up process-wide state: ``setup_logging`` empties
the root logger (dropping the session's ``tests.log`` handler for the rest of
the worker), HF auth is applied, and environment variables are set. Here those
calls are patched out and the environment is restored, so a test that needs a
function of the trainer module leaves its worker as it found it.
``tests/test_trainer_module_import.py`` fails on any other import of it.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from unittest.mock import patch


def load_run_trainer() -> types.ModuleType:
    """``run_trainer``, imported without its process-wide setup (or the one loaded)."""
    loaded = sys.modules.get("run_trainer")
    if loaded is not None:
        return loaded
    saved_env = dict(os.environ)
    # Restored on every way out: the trainer sets variables before its
    # dependency imports, and may raise or exit part way.
    try:
        with (
            patch("app.core.logger.setup_logging"),
            patch("app.core.hf_auth.apply_hf_auth"),
            patch("app.engine.utils.model_override_manager.ModelOverrideManager.get_all"),
        ):
            return importlib.import_module("run_trainer")
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
