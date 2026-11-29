"""No backend test reads structlog events through a raw ``capture_logs``.

A raw ``structlog.testing.capture_logs`` reads an empty log whenever an earlier
test in the same worker reconfigured logging after a module logger first
logged; ``tests.support.structlog_capture.capture_structlog`` does not. The
scan is by ``ast``, so prose in docstrings and comments is not a use.
"""

from __future__ import annotations

import ast
from pathlib import Path

_TESTS = Path(__file__).resolve().parent

_ALLOWED: dict[str, str] = {
    "support/structlog_capture.py": "the one wrapper every other test goes through",
    "test_structlog_capture.py": "the raw capture is the red half of the proof",
    "test_definition_stats_calibration_fit.py": "the innocent later caller that proves the restore teardown",
}


def raw_capture_uses(source: str) -> list[int]:
    """Line numbers of every import of the name ``capture_logs`` and every ``.capture_logs``."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and any(a.name == "capture_logs" for a in node.names):
            lines.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "capture_logs":
            lines.append(node.lineno)
    return sorted(lines)


def test_the_scan_flags_both_shapes_and_ignores_prose():
    assert raw_capture_uses("from structlog.testing import capture_logs\n") == [1]
    assert raw_capture_uses("import structlog\nwith structlog.testing.capture_logs() as logs:\n    pass\n") == [2]
    assert raw_capture_uses('"""capture_logs() misses it."""\n# capture_logs(\n') == []


def test_no_test_uses_capture_logs_outside_the_shared_capture():
    # Only a file that names ``capture_logs`` can use it; the ast scan then rules out prose.
    offenders = [
        f"{rel}:{line}"
        for path in sorted(_TESTS.rglob("*.py"))
        if (rel := path.relative_to(_TESTS).as_posix()) not in _ALLOWED
        and "capture_logs" in (text := path.read_text(encoding="utf-8"))
        for line in raw_capture_uses(text)
    ]
    assert offenders == [], (
        "raw structlog capture_logs reads an empty log after an earlier logging reconfiguration; "
        f"use tests.support.structlog_capture.capture_structlog instead: {offenders}"
    )


def test_every_allowed_file_still_has_a_raw_use():
    for rel in _ALLOWED:
        path = _TESTS / rel
        assert path.is_file(), f"stale allow-list entry, no such file: {rel}"
        assert raw_capture_uses(path.read_text(encoding="utf-8")), f"stale allow-list entry, no raw use: {rel}"
