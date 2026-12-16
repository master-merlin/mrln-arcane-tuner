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


def _offenders(root: Path, allowed: frozenset[str]) -> list[str]:
    """Every ``.py`` under ``root`` (no venv, caches or dot folders) that imports the
    trainer module raw, by its path relative to ``root``; unreadable counts too."""
    found: list[str] = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS and not d.startswith("."))
        for name in sorted(n for n in names if n.endswith(".py")):
            path = Path(folder, name)
            rel = path.relative_to(root).as_posix()
            if rel in allowed:
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                found.append(rel)
                continue
            if _imports_the_trainer_module(source):
                found.append(rel)
    return found


def test_the_scan_walks_files_and_catches_every_raw_import(tmp_path):
    """Positive control through the same walk: each known-bad file is found, the
    allowed file, a string literal and the skipped folders are not."""
    bad = {
        "a.py": "import run_trainer\n",
        "b.py": "from backend import run_trainer\n",
        "c.py": "import backend.run_trainer\n",
        "d/e.py": 'import importlib\nimportlib.import_module("run_trainer")\n',
        "d/f.py": 'x = __import__("backend.run_trainer")\n',
        "g.py": "def broken(:\n",
    }
    good = {
        "ok.py": 'SCRIPT = "import run_trainer"\n',
        "tests/support/trainer_module.py": "import run_trainer\n",
        "venv/lib/h.py": "import run_trainer\n",
        ".cache/i.py": "import run_trainer\n",
    }
    for rel, source in {**bad, **good}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(source, encoding="utf-8")
    assert sorted(_offenders(tmp_path, ALLOWED)) == sorted(bad)


def test_no_python_file_imports_the_trainer_module_raw():
    offenders = _offenders(BACKEND, ALLOWED)
    assert offenders == [], f"load run_trainer through tests.support.trainer_module: {offenders}"


def test_loading_the_trainer_module_keeps_root_handlers_and_environment(monkeypatch):
    from tests.support.trainer_module import load_run_trainer

    monkeypatch.delitem(sys.modules, "run_trainer", raising=False)
    root = logging.getLogger()
    marker = logging.NullHandler()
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


@pytest.mark.parametrize("failure", [SystemExit(2), ImportError("no torch")])
def test_a_failed_trainer_import_still_restores_the_environment(monkeypatch, failure):
    """The trainer sets variables before its dependency imports and may exit."""
    from tests.support import trainer_module

    def half_import(_name):
        os.environ["TRAINER_MODULE_TEST_LEAK"] = "1"
        raise failure

    # Recorded as absent, so even a leak under a broken loader is undone at teardown.
    monkeypatch.setenv("TRAINER_MODULE_TEST_LEAK", "0")
    monkeypatch.delenv("TRAINER_MODULE_TEST_LEAK")
    monkeypatch.delitem(sys.modules, "run_trainer", raising=False)
    monkeypatch.setattr(trainer_module, "importlib", SimpleNamespace(import_module=half_import))
    env = dict(os.environ)
    with pytest.raises(type(failure)):
        trainer_module.load_run_trainer()
    assert dict(os.environ) == env
