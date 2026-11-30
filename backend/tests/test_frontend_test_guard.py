"""The frontend test step must account for every spec file it schedules.

A vitest worker that never starts leaves its spec file out of the summary, and
the run still reports every test green. ``frontend/src/testing/spec-completeness.ts``
is a reporter that fails the run with the names of such files. It works only
while the runner config installs it and no command replaces the reporters: the
Angular unit-test builder deletes the config's reporters when the command line
passes ``--reporters``. The worker count is bounded in the same config.

Why this check is in the PYTHON suite: it reads ``package.json``, ``angular.json``
and the workflow files, and the Angular test environment has no filesystem.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND = REPO_ROOT / "frontend"
RUNNER_CONFIG = FRONTEND / "vitest-base.config.mts"
GATE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "gate.yml"

#: `--reporters`, `--reporter`, with `=` or a space: each replaces the config's list.
REPORTER_FLAG = re.compile(r"--reporters?\b")
#: `maxWorkers: 4`, or `maxWorkers: Math.min(4, ...)`: the number is the ceiling.
WORKER_CAP = re.compile(r"\bmaxWorkers\s*:\s*(?:Math\.min\(\s*)?(\d+)")
REPORTERS_LIST = re.compile(r"\breporters\s*:\s*\[(.*?)\]", re.DOTALL)


def reporter_overrides(commands: Iterable[str]) -> list[str]:
    """The commands that pass a reporter flag, searched over each whole command."""
    return [command for command in commands if REPORTER_FLAG.search(command)]


def workflow_run_commands(text: str) -> list[str]:
    """Every step's complete ``run`` value in a workflow, multiline bodies whole."""
    workflow = yaml.safe_load(text) or {}
    commands: list[str] = []
    for job in (workflow.get("jobs") or {}).values():
        for step in (job or {}).get("steps") or []:
            run = (step or {}).get("run")
            if isinstance(run, str):
                commands.append(run)
    return commands


def config_worker_cap(text: str) -> int | None:
    """The ``maxWorkers`` number the runner config sets, or None when it sets none."""
    match = WORKER_CAP.search(text)
    return int(match.group(1)) if match else None


def test_runner_config_installs_the_completeness_reporter() -> None:
    text = RUNNER_CONFIG.read_text(encoding="utf-8")
    reporters = REPORTERS_LIST.search(text)
    assert reporters is not None, "the runner config sets no reporters list"
    assert "'default'" in reporters.group(1)
    assert "SpecCompletenessReporter" in reporters.group(1)

    angular = json.loads((FRONTEND / "angular.json").read_text(encoding="utf-8"))
    test_target = angular["projects"]["frontend"]["architect"]["test"]
    options = test_target["options"]
    assert options["runnerConfig"] == "vitest-base.config.mts"
    assert "reporters" not in options
    for name, configuration in (test_target.get("configurations") or {}).items():
        assert "reporters" not in configuration, f"test configuration {name!r} replaces the reporters"


def test_no_test_command_replaces_the_reporters() -> None:
    scripts = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))["scripts"]
    assert reporter_overrides(scripts.values()) == []

    gate_commands = workflow_run_commands(GATE_WORKFLOW.read_text(encoding="utf-8"))
    assert "npm run test -- --watch=false" in gate_commands
    for workflow in sorted(GATE_WORKFLOW.parent.glob("*.y*ml")):
        commands = workflow_run_commands(workflow.read_text(encoding="utf-8"))
        assert reporter_overrides(commands) == [], workflow.name

    # Positive controls: a flag on one line, and a flag inside a multiline body.
    assert reporter_overrides(["ng test --reporters=dot"]) == ["ng test --reporters=dot"]
    multiline = "jobs:\n  j:\n    steps:\n      - run: |\n          npm ci\n          ng test --reporters=dot\n"
    found = workflow_run_commands(multiline)
    assert len(found) == 1
    assert reporter_overrides(found) == found


def test_runner_config_caps_workers_at_four() -> None:
    text = RUNNER_CONFIG.read_text(encoding="utf-8")
    assert config_worker_cap(text) == 4
    assert "VITEST_MAX_WORKERS" not in text
    assert "process.env" not in text

    # Positive controls.
    assert config_worker_cap("maxWorkers: 8") == 8
    assert config_worker_cap("maxWorkers: Math.min(8, cores)") == 8
    assert config_worker_cap("") is None
