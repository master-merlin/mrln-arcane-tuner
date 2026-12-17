"""A test loads the trainer module only through ``tests.support.trainer_module``.

``run_trainer`` sets up process-wide state when it is imported: logging (which
drops the session's ``tests.log`` handler from the root logger for the rest of
the worker) and environment variables. A raw import in one test therefore
breaks unrelated tests that happen to share its worker.
"""
from __future__ import annotations

import ast
import importlib.util
import logging
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ALLOWED = frozenset({"tests/support/trainer_module.py"})
_SKIPPED_DIRS = {"venv", "__pycache__", "node_modules"}
# First-party code only, as test_no_discarded_subprocess_output scopes it (plus tests/).
_FIRST_PARTY_DIRS = ("app", "scripts", "tests")
# ``backend/conftest.py`` puts ``backend`` on sys.path, so both names load the same file.
_NAMES = {"run_trainer", "backend.run_trainer"}


def _imports_the_trainer_module(source: str, package: str = "backend") -> bool:
    """Whether ``source`` imports the trainer module itself; unparsable counts as yes.

    ``package`` is the package of the file ``source`` sits in: a relative name
    whose package the code does not spell out is resolved against it.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return True
    # Every name an import function goes by here, aliases included
    # (``from importlib import import_module as load``).
    importers = {"import_module", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            importers |= {a.asname or a.name for a in node.names if a.name == "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name in _NAMES for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            if node.module in _NAMES:
                return True
            if node.module in ("backend", None) and any(a.name == "run_trainer" for a in node.names):
                return True
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in importers and any(
                    n in _NAMES for n in _imported_names(node, package, name == "__import__")):
                return True
            if name in _FILE_LOADERS and any(_names_the_trainer(n) for n in _call_strings(node)):
                return True
    return False


def _call_arg(call: ast.Call, index: int, keyword: str) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == keyword), None)


def _literal(node: ast.expr | None, kind: type) -> object | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, kind) else None


def _imported_names(call: ast.Call, package: str, dunder: bool) -> list[str]:
    """The absolute module names an ``import_module``/``__import__`` call names.

    A relative name is resolved against a literal ``package`` (for ``__import__``
    a literal ``__package__`` entry of its globals), else against the file's own
    ``package`` (``__package__``, ``__import__``'s caller), so it is never
    passed unseen. ``__import__`` (``dunder``) takes its depth from a literal
    ``level`` and also names each literal ``fromlist`` entry's module.
    """
    text = _literal(_call_arg(call, 0, "name"), str)
    if text is None:
        return []
    if dunder:
        level = _literal(_call_arg(call, 4, "level"), int)
        text = "." * (level or 0) + text
        package = _globals_package(_call_arg(call, 1, "globals")) or package
    else:
        package = _literal(_call_arg(call, 1, "package"), str) or package
    if text.startswith("."):
        try:
            text = importlib.util.resolve_name(text, package)
        except (ImportError, ValueError):
            return []
    names = [text]
    fromlist = _call_arg(call, 3, "fromlist") if dunder else None
    if isinstance(fromlist, (ast.List, ast.Tuple, ast.Set)):
        names += [f"{text}.{e}" for e in (_literal(n, str) for n in fromlist.elts) if e]
    return names


_UNREAD = object()  # a ``__package__`` the dict display may set, but not literally


def _globals_package(node: ast.expr | None) -> str | None:
    """The ``__package__`` a literal globals dict ends with, if it is literal."""
    package = _package_entry(node, None) if isinstance(node, ast.Dict) else None
    return package if isinstance(package, str) else None


def _package_entry(node: ast.Dict, package: object) -> object:
    """``package`` after ``node``'s entries and ``**`` unpackings, in order.

    As the display builds the dict, the last ``__package__`` wins; an entry or
    unpacking that may set it with no literal value leaves it ``_UNREAD``.
    """
    for key, value in zip(node.keys, node.values):
        if key is None:
            package = _package_entry(value, package) if isinstance(value, ast.Dict) else _UNREAD
        elif not isinstance(key, ast.Constant):
            package = _UNREAD
        elif key.value == "__package__":
            package = _literal(value, str) or _UNREAD
    return package


# Loaders by file or by runner: any string in their arguments that is the
# trainer's file or its module name counts.
_FILE_LOADERS = {"spec_from_file_location", "SourceFileLoader", "run_path", "run_module"}


def _call_strings(call: ast.Call) -> list[str]:
    """Every string constant in ``call``'s arguments, nested ones included."""
    values = call.args + [k.value for k in call.keywords]
    return [n.value for v in values for n in ast.walk(v)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _names_the_trainer(text: str) -> bool:
    return text in _NAMES or text.replace("\\", "/").rsplit("/", 1)[-1] == "run_trainer.py"


def _python_files(root: Path) -> tuple[list[str], list[str]]:
    """Every first-party ``.py`` under ``root``: its top-level files and those
    under ``app/``, ``scripts/`` and ``tests/`` (no venv, caches or dot folders;
    never user data such as datasets or outputs), as sorted posix paths relative
    to ``root``, and every folder the walk could not read (never skipped in
    silence)."""
    found: list[str] = [p.name for p in root.glob("*.py") if p.is_file()]
    unreadable: list[str] = []

    def note(error: OSError) -> None:
        where = Path(error.filename) if error.filename else root
        unreadable.append(where.relative_to(root).as_posix() + "/")

    for top in _FIRST_PARTY_DIRS:
        if not (root / top).is_dir():
            continue
        for folder, dirs, names in os.walk(root / top, onerror=note):
            dirs[:] = [d for d in dirs if d not in _SKIPPED_DIRS and not d.startswith(".")]
            found.extend(Path(folder, n).relative_to(root).as_posix()
                         for n in names if n.endswith(".py"))
    return sorted(found), sorted(unreadable)


def _offenders(
        root: Path, allowed: set[str] | frozenset[str],
        discovered: tuple[list[str], list[str]] | None = None) -> list[str]:
    """The discovered files that import the trainer module raw; an unreadable
    file or folder counts too."""
    files, unreadable = discovered or _python_files(root)
    found: list[str] = list(unreadable)
    for rel in files:
        if rel in allowed:
            continue
        try:
            source = (root / rel).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            found.append(rel)
            continue
        if _imports_the_trainer_module(source, _package_of(rel)):
            found.append(rel)
    return found


def _package_of(rel: str) -> str:
    """The package a file at ``rel`` (posix, relative to ``backend``) runs in,
    named from ``backend``: the deepest name, so every relative depth that can
    reach the trainer module resolves to it."""
    return ".".join(("backend", *Path(rel).parent.parts))


def test_the_matcher_flags_every_spelling_of_the_trainer_module():
    for source in (
        "import run_trainer",
        "from run_trainer import main",
        'importlib.import_module("run_trainer")',
        "import backend.run_trainer",
        "import backend.run_trainer as rt",
        "from backend import run_trainer",
        "from backend import run_trainer as trainer",
        "from . import run_trainer",
        "from backend.run_trainer import x",
        'importlib.import_module("backend.run_trainer")',
        'importlib.import_module(name="run_trainer")',
        '__import__("backend.run_trainer")',
        '__import__(name="run_trainer")',
        'from importlib import import_module as load\nload("backend.run_trainer")',
        "from .. import run_trainer",
        "from .run_trainer import main",
        'importlib.import_module(".run_trainer", "backend")',
        'importlib.import_module(".run_trainer", package="backend")',
        'importlib.import_module(name="..run_trainer", package="backend.tests")',
        'importlib.import_module(".run_trainer", __package__)',
        '__import__("backend", fromlist=["run_trainer"])',
        '__import__("backend", None, None, ("run_trainer",))',
        '__import__("", globals(), fromlist=["run_trainer"], level=1)',
    ):
        assert _imports_the_trainer_module(source), source
    for source in ('SCRIPT = "import run_trainer"', "import run_trainer_utils",
                   'load("run_trainer")',
                   'importlib.import_module(".run_trainer", "app.engine")',
                   'importlib.import_module(".hf_fetch_worker", "backend")',
                   '__import__("app", fromlist=["run_trainer"])',
                   '__import__("backend", fromlist=["hf_fetch_worker"])'):
        assert not _imports_the_trainer_module(source), source


def test_the_matcher_resolves_an_implicit_package_by_the_files_place():
    """A relative name against a package the code does not spell out
    (``__package__``, ``__import__``'s ``level``) is resolved against the
    package of the file it sits in, at its own depth."""
    for source, package in (
        ('importlib.import_module("..run_trainer", __package__)', "backend.tests"),
        ('importlib.import_module("...run_trainer", __package__)', "backend.tests.deep"),
        ('__import__("run_trainer", globals(), locals(), [], 2)', "backend.tests"),
        ('__import__("", globals(), fromlist=["run_trainer"], level=2)', "backend.tests"),
    ):
        assert _imports_the_trainer_module(source, package), (source, package)
    for source, package in (
        ('importlib.import_module(".run_trainer", __package__)', "backend.tests"),
        ('importlib.import_module("..run_trainer", __package__)', "backend.app.engine"),
        ('__import__("", globals(), fromlist=["run_trainer"], level=1)', "backend.app"),
    ):
        assert not _imports_the_trainer_module(source, package), (source, package)


def test_the_matcher_resolves_dunder_import_against_a_literal_package_in_its_globals():
    """``__import__`` resolves a relative name against the ``__package__`` of
    the globals it is given: a literal one there wins over the file's own."""
    for source, package in (
        ('__import__("run_trainer", {"__package__": "backend"}, level=1)', "backend.tests"),
        ('__import__("run_trainer", globals={"__package__": "backend"}, level=1)', "backend.app"),
        ('__import__("", {"__package__": "backend.tests"}, None, ["run_trainer"], 2)',
         "backend.app.engine"),
    ):
        assert _imports_the_trainer_module(source, package), (source, package)
    for source, package in (
        ('__import__("run_trainer", {"__package__": "app.engine"}, level=1)', "backend"),
        ('__import__("", {"__package__": "app"}, fromlist=["run_trainer"], level=1)', "backend"),
    ):
        assert not _imports_the_trainer_module(source, package), (source, package)


def test_the_matcher_reads_the_globals_package_as_the_dict_display_builds_it():
    """A dict display assigns its entries and ``**`` unpackings in order, so
    the last ``__package__`` wins; an unpacking it can't read leaves the
    package unknown, and the file's own package is used."""
    for source, package in (
        ('__import__("run_trainer", {"__package__": "app", "__package__": "backend"}, level=1)',
         "app.engine"),
        ('__import__("run_trainer", {"__package__": "app", **{"__package__": "backend"}}, level=1)',
         "app.engine"),
        ('__import__("run_trainer", {**{"__package__": "app"}, "__package__": "backend"}, level=1)',
         "app.engine"),
        ('__import__("run_trainer", {"__package__": "app.engine", **extra}, level=1)', "backend"),
        ('__import__("run_trainer", {"__package__": "app", **{"x": 1}, **{"__package__": "backend"}},'
         ' level=1)', "app.engine"),
    ):
        assert _imports_the_trainer_module(source, package), (source, package)
    for source, package in (
        ('__import__("run_trainer", {"__package__": "backend", "__package__": "app"}, level=1)',
         "backend"),
        ('__import__("run_trainer", {"__package__": "backend", **{"__package__": "app"}}, level=1)',
         "backend"),
        ('__import__("run_trainer", {**extra, "__package__": "app.engine"}, level=1)', "backend"),
        ('__import__("run_trainer", {"__package__": "app", **{"x": 1}}, level=1)', "backend"),
    ):
        assert not _imports_the_trainer_module(source, package), (source, package)


def test_the_matcher_flags_loading_the_trainer_module_by_file_or_runner():
    for source in (
        'importlib.util.spec_from_file_location("rt", BACKEND / "run_trainer.py")',
        'spec_from_file_location("run_trainer", path)',
        'importlib.util.spec_from_file_location(name="x", location="backend/run_trainer.py")',
        'SourceFileLoader("rt", "run_trainer.py").load_module()',
        'importlib.machinery.SourceFileLoader("backend.run_trainer", p)',
        'runpy.run_path("backend\\\\run_trainer.py")',
        'runpy.run_path(path_name=str(BACKEND / "run_trainer.py"))',
        'runpy.run_module("run_trainer", run_name="__main__")',
        'run_module("backend.run_trainer")',
    ):
        assert _imports_the_trainer_module(source), source
    for source in (
        'importlib.util.spec_from_file_location("torch_stack", BACKEND / "torch_stack.py")',
        'runpy.run_path("my_run_trainer.py")',
        'runpy.run_module("app.engine.utils.hf_fetch_worker", run_name="__main__")',
        'open("run_trainer.py")',
    ):
        assert not _imports_the_trainer_module(source), source


def test_the_scan_finds_offenders_through_file_discovery(tmp_path, monkeypatch):
    """Positive control through the same discovery the real scan uses: a raw
    import, a broken file and an unreadable folder are each reported; user data
    outside the first-party folders is never read."""
    files = {
        "app/pkg/raw.py": "import run_trainer\n",
        "app/pkg/qual.py": "from backend import run_trainer as trainer\n",
        "app/pkg/dyn.py": 'import importlib\nimportlib.import_module(name="backend.run_trainer")\n',
        "app/pkg/rel.py": 'import importlib\nimportlib.import_module(".run_trainer", "backend")\n',
        "app/pkg/other.py": 'import importlib\nimportlib.import_module(".run_trainer", "app.x")\n',
        "app/pkg/dunder.py": '__import__("backend", fromlist=["run_trainer"])\n',
        "app/pkg/dunder_other.py": '__import__("app", fromlist=["run_trainer"])\n',
        "app/pkg/implicit.py": 'import importlib\nimportlib.import_module("...run_trainer", __package__)\n',
        "app/pkg/implicit_other.py": 'import importlib\nimportlib.import_module("..run_trainer", __package__)\n',
        "tests/implicit.py": 'import importlib\nimportlib.import_module("..run_trainer", __package__)\n',
        "tests/dunder_globals.py": '__import__("run_trainer", {"__package__": "backend"}, level=1)\n',
        # Top level: the file's own package would resolve it to the trainer.
        "dunder_globals_other.py":
            '__import__("run_trainer", {"__package__": "app.engine"}, level=1)\n',
        "app/pkg/broken.py": "def (\n",
        "app/pkg/literal.py": 'SCRIPT = "import run_trainer"\n',
        "app/locked/hidden.py": "import run_trainer\n",
        "app/venv/lib/x.py": "import run_trainer\n",
        "scripts/tool.py": "import run_trainer\n",
        "tests/support/trainer_module.py": "import run_trainer\n",
        "top.py": "import run_trainer\n",
        "datasets/user/x.py": "import run_trainer\n",
        "outputs/run/x.py": "import run_trainer\n",
    }
    for rel, source in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(source, encoding="utf-8")
    locked = tmp_path / "app" / "locked"
    scandir = os.scandir

    def refusing_scandir(path="."):
        if Path(path) == locked:
            raise PermissionError(13, "denied", str(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refusing_scandir)
    assert _offenders(tmp_path, {"tests/support/trainer_module.py"}) == [
        "app/locked/", "app/pkg/broken.py", "app/pkg/dunder.py", "app/pkg/dyn.py",
        "app/pkg/implicit.py", "app/pkg/qual.py", "app/pkg/raw.py", "app/pkg/rel.py",
        "scripts/tool.py", "tests/dunder_globals.py", "tests/implicit.py", "top.py",
    ]


def test_no_python_file_imports_the_trainer_module_raw():
    discovered = _python_files(BACKEND)
    files, unreadable = discovered
    assert len(files) > 100
    assert {"run_trainer.py", "tests/test_trainer_module_import.py"} <= set(files)
    assert unreadable == []
    offenders = _offenders(BACKEND, ALLOWED, discovered)
    assert offenders == [], f"load run_trainer through tests.support.trainer_module: {offenders}"


@pytest.fixture
def fresh_trainer_module(monkeypatch):
    """No ``run_trainer`` in the module cache for the test; afterwards the cache
    holds what it held before, an absent entry deleted again."""
    # setitem records the entry's state before the test (absent included) and
    # is undone last; delitem then clears it for the test.
    monkeypatch.setitem(sys.modules, "run_trainer", sys.modules.get("run_trainer"))
    monkeypatch.delitem(sys.modules, "run_trainer")


def test_loading_the_trainer_module_keeps_root_handlers_and_environment(fresh_trainer_module):
    from tests.support.structlog_capture import logging_restored_ctx
    from tests.support.trainer_module import load_run_trainer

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


@pytest.mark.parametrize("failure", [ImportError("boom"), RuntimeError("boom")])
def test_loading_restores_the_environment_when_the_import_fails(
        monkeypatch, fresh_trainer_module, failure):
    """The real trainer import runs: it sets its variables first, then fails in
    its dependency block and exits. The environment is restored all the same."""
    import app.core.logger
    from tests.support.trainer_module import load_run_trainer

    original_setup = app.core.logger.setup_logging
    probe = "HF_HUB_DISABLE_SYMLINKS"  # set by the trainer before its imports
    # Recorded as absent, so even a leak under a broken loader is undone at teardown.
    monkeypatch.setenv(probe, "0")
    monkeypatch.delenv(probe)
    monkeypatch.setattr(app.core.logger, "get_logger", MagicMock(side_effect=failure))
    env = dict(os.environ)
    with pytest.raises(SystemExit):
        load_run_trainer()
    assert probe not in os.environ
    assert dict(os.environ) == env
    assert app.core.logger.setup_logging is original_setup
    assert "run_trainer" not in sys.modules
