"""Every file the product appends to is declared, with why a resume can't leave it with two histories.

A new append writer fails this test until it is added here: either a history every start trims
(``run_history.HISTORY_FILES``), or a file that is safe as it is, with the reason.
"""
from __future__ import annotations

import ast
from pathlib import Path

from app.engine.components.run_history import HISTORY_FILES

APP = Path(__file__).resolve().parents[2] / "app"

TRIMMED = "trimmed on every start (run_history.HISTORY_FILES)"

# Each production source that opens a file for appending, by its path under backend/app.
DECLARED: dict[str, str] = {
    "engine/core/pipeline/validation_pass.py": TRIMMED,
    "engine/components/radc_controller/log.py": TRIMMED,
    "engine/components/job_log_writer.py": (
        "safe: a time-ordered log of processes, each line stamped; rotated on every restart"
    ),
    "core/sampler_compare/runner.py": (
        "safe: runs.jsonl lies outside any training folder; the report reads each label's last record"
    ),
    "core/sampler_compare/telemetry.py": "safe: telemetry.csv lies outside any training folder",
}

# Which declared source writes each history a start trims.
HISTORY_WRITERS: dict[str, str] = {
    "validation_metrics.jsonl": "engine/core/pipeline/validation_pass.py",
    "radc_controller.jsonl": "engine/components/radc_controller/log.py",
}


def _is_append_mode(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("a")


def append_opens(source: str) -> list[int]:
    """The line of every ``open(path, "a...")`` and ``<path>.open("a...")`` in ``source``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            mode = node.args[1] if len(node.args) >= 2 else None
        elif isinstance(func, ast.Attribute) and func.attr == "open":
            mode = node.args[0] if node.args else None
        else:
            continue
        for keyword in node.keywords:
            if keyword.arg == "mode":
                mode = keyword.value
        if _is_append_mode(mode):
            lines.append(node.lineno)
    return lines


def _production_sources():
    for path in sorted(APP.rglob("*.py")):
        relative = path.relative_to(APP)
        if "tests" in relative.parts[:-1]:
            continue  # a test's own fixtures, not the product's files
        yield relative.as_posix(), path.read_text(encoding="utf-8")


def test_every_append_writer_is_declared():
    found = {name for name, source in _production_sources() if append_opens(source)}
    assert found - set(DECLARED) == set(), "an append writer without a verdict: declare it in DECLARED"
    assert set(DECLARED) - found == set(), "a declared writer no longer appends: remove it"
    assert set(HISTORY_WRITERS) == set(HISTORY_FILES)
    sources = dict(_production_sources())
    for history, writer in HISTORY_WRITERS.items():
        assert DECLARED[writer] == TRIMMED
        assert f'"{history}"' in sources[writer], f"{writer} doesn't name {history}"
    trimmed = {writer for writer, verdict in DECLARED.items() if verdict == TRIMMED}
    assert trimmed == set(HISTORY_WRITERS.values())


def test_the_sweep_catches_an_undeclared_append_writer():
    source = (
        "from pathlib import Path\n"
        "def write(path, text):\n"
        "    with open(path, 'a', encoding='utf-8') as f:\n"
        "        f.write(text)\n"
        "    with open(path, mode='ab') as f:\n"
        "        f.write(b'')\n"
        "    with Path(path).open('a') as f:\n"
        "        f.write(text)\n"
        "    with open(path, 'w') as f:\n"
        "        f.write(text)\n"
    )
    assert append_opens(source) == [3, 5, 7]
