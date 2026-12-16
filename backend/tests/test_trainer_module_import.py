"""A test loads the trainer module only through ``tests.support.trainer_module``.

``run_trainer`` sets up process-wide state when it is imported: logging (which
drops the session's ``tests.log`` handler from the root logger for the rest of
the worker) and environment variables. A raw import in one test therefore
breaks unrelated tests that happen to share its worker.
"""
from __future__ import annotations

import ast
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ALLOWED = frozenset({"tests/support/trainer_module.py"})
_SKIPPED_DIRS = {"venv", "__pycache__", "node_modules"}
# ``backend/conftest.py`` puts ``backend`` on sys.path, so both names load the same file.
_NAMES = {"run_trainer", "backend.run_trainer"}


def _imports_the_trainer_module(source: str) -> bool:
    """Whether ``source`` imports the trainer module itself; unparsable counts as yes."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name in _NAMES for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            if node.module in _NAMES:
                return True
            if node.module == "backend" and any(a.name == "run_trainer" for a in node.names):
                return True
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            first = node.args[0]
            if (name in ("import_module", "__import__")
                    and isinstance(first, ast.Constant) and first.value in _NAMES):
                return True
    return False


def _python_files(root: Path) -> list[str]:
    """Every ``.py`` under ``root`` (no venv, caches or dot folders), as sorted
    posix paths relative to ``root``."""
    found: list[str] = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _SKIPPED_DIRS and not d.startswith(".")]
        found.extend(Path(folder, n).relative_to(root).as_posix()
                     for n in names if n.endswith(".py"))
    return sorted(found)


def _offenders(root: Path, allowed: set[str] | frozenset[str]) -> list[str]:
    """The discovered files that import the trainer module raw; unreadable counts too."""
    found: list[str] = []
    for rel in _python_files(root):
        if rel in allowed:
            continue
        try:
            source = (root / rel).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            found.append(rel)
            continue
        if _imports_the_trainer_module(source):
            found.append(rel)
    return found


def test_the_matcher_flags_every_spelling_of_the_trainer_module():
    for source in (
        "import run_trainer",
        "from run_trainer import main",
        'importlib.import_module("run_trainer")',
        "import backend.run_trainer",
        "from backend import run_trainer",
        "from backend.run_trainer import x",
        'importlib.import_module("backend.run_trainer")',
        '__import__("backend.run_trainer")',
    ):
        assert _imports_the_trainer_module(source), source
    for source in ('SCRIPT = "import run_trainer"', "import run_trainer_utils"):
        assert not _imports_the_trainer_module(source), source


def test_the_scan_finds_offenders_through_file_discovery(tmp_path):
    """Positive control through the same discovery the real scan uses."""
    files = {
        "pkg/raw.py": "import run_trainer\n",
        "pkg/qual.py": "from backend import run_trainer\n",
        "pkg/dyn.py": 'import importlib\nimportlib.import_module("backend.run_trainer")\n',
        "pkg/broken.py": "def (\n",
        "pkg/literal.py": 'SCRIPT = "import run_trainer"\n',
        "tests/support/trainer_module.py": "import run_trainer\n",
        "venv/lib/x.py": "import run_trainer\n",
    }
    for rel, source in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(source, encoding="utf-8")
    assert _offenders(tmp_path, {"tests/support/trainer_module.py"}) == [
        "pkg/broken.py", "pkg/dyn.py", "pkg/qual.py", "pkg/raw.py",
    ]


def test_no_python_file_imports_the_trainer_module_raw():
    discovered = _python_files(BACKEND)
    assert len(discovered) > 100
    assert {"run_trainer.py", "tests/test_trainer_module_import.py"} <= set(discovered)
    offenders = _offenders(BACKEND, ALLOWED)
    assert offenders == [], f"load run_trainer through tests.support.trainer_module: {offenders}"


def test_loading_the_trainer_module_keeps_root_handlers_and_environment(monkeypatch):
    from tests.support.trainer_module import load_run_trainer

    from tests.support.structlog_capture import logging_restored_ctx

    monkeypatch.delitem(sys.modules, "run_trainer", raising=False)
    root = logging.getLogger()
    marker = logging.NullHandler()
    # A failing load still leaves this worker's logging as it found it.
    with logging_restored_ctx():
        root.addHandler(marker)
        try:
            handlers = list(root.handlers)
            env = dict(os.environ)
            module = load_run_trainer()
            assert root.handlers == handlers
            assert all(a is b for a, b in zip(root.handlers, handlers, strict=True))
            assert dict(os.environ) == env
            assert load_run_trainer() is module
        finally:
            root.removeHandler(marker)


@pytest.mark.parametrize("failure", [SystemExit(2), ImportError("boom")])
def test_loading_restores_the_environment_when_the_import_fails(monkeypatch, failure):
    """The trainer sets variables before its dependency imports and may exit."""
    import app.core.logger
    from tests.support import trainer_module

    original_setup = app.core.logger.setup_logging

    def half_import(_name):
        os.environ["TRAINER_MODULE_PROBE"] = "1"
        raise failure

    # Recorded as absent, so even a leak under a broken loader is undone at teardown.
    monkeypatch.setenv("TRAINER_MODULE_PROBE", "0")
    monkeypatch.delenv("TRAINER_MODULE_PROBE")
    monkeypatch.delitem(sys.modules, "run_trainer", raising=False)
    monkeypatch.setattr(trainer_module, "importlib", SimpleNamespace(import_module=half_import))
    env = dict(os.environ)
    with pytest.raises(type(failure)):
        trainer_module.load_run_trainer()
    assert "TRAINER_MODULE_PROBE" not in os.environ
    assert dict(os.environ) == env
    assert app.core.logger.setup_logging is original_setup
