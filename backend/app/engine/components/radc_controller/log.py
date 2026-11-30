"""The one reader and writer of ``radc_controller.jsonl``: one JSON line per decision.

A line that cannot be written is never a reason to stop a training, and never silent: the
writer returns the reason for the caller to show.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.engine.components.radc_controller.controller import ACCEPT, APPLY, HOLD, REVERT, Decision
from app.engine.strategies.band_policy import BandPolicy

# The controller's actions in the order a summary lists them.
ACTIONS = (APPLY, ACCEPT, REVERT, HOLD)
LOG_NAME = "radc_controller.jsonl"
LOG_SCHEMA = 1
PREFIX = "RADC controller"
ADVICE_LINE = f"{PREFIX}: advice: validation is getting worse while training improves; consider stopping"


def _finite_or_null(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite_or_null(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_null(v) for v in value]
    return value


def append_decision(output_dir: str, decision: Decision, policy: BandPolicy, segment: str | None = None) -> str | None:
    """Appends one line; ``None`` when it is stored, else ``"<path>: <ErrorName>: <text>"``.

    ``segment`` names the start of the training that wrote it, when given."""
    return _append(output_dir, {**decision.to_dict(), "probabilities": list(policy.probabilities)}, segment)


def append_event(output_dir: str, event: dict[str, Any], segment: str | None = None) -> str | None:
    """Appends one event line (``{"event": "resume", "step": n}``), as :func:`append_decision` does."""
    return _append(output_dir, dict(event), segment)


def _append(output_dir: str, fields: dict[str, Any], segment: str | None) -> str | None:
    path = os.path.join(output_dir, LOG_NAME)
    line = {"schema": LOG_SCHEMA, **fields}
    if segment is not None:
        line["segment"] = segment
    try:
        text = json.dumps(_finite_or_null(line), allow_nan=False)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
            handle.flush()
    except (OSError, TypeError, ValueError) as exc:
        return f"{path}: {type(exc).__name__}: {exc}"
    return None


def read_decisions(output_dir: str) -> tuple[list[dict], int]:
    """The lines of this schema, and how many lines were skipped (cut short, or of another schema)."""
    path = os.path.join(output_dir, LOG_NAME)
    try:
        with open(path, encoding="utf-8") as handle:
            texts = handle.read().splitlines()
    except FileNotFoundError:
        return [], 0
    lines, skipped = [], 0
    for text in texts:
        if not text.strip():
            continue
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(line, dict) and line.get("schema") == LOG_SCHEMA:
            lines.append(line)
        else:
            skipped += 1
    return lines, skipped


@dataclass(frozen=True)
class DecisionSummary:
    """A decision log summed up: each action's count (in the order the log first shows it), the
    event lines, the lines skipped (cut short, or of another schema), the last table version,
    whether any line names an action, and the lines read. Reads only ``action``, ``event`` and
    ``version``, so a log with more fields reads the same."""

    actions: dict[str, int]
    events: int
    skipped: int
    last_version: int | None
    decided: bool
    lines: int

    @property
    def empty(self) -> bool:
        """No line at all, read or skipped."""
        return not self.lines and not self.skipped

    def counts(self) -> dict[str, Any]:
        """``{"actions", "events", "skipped", "last_version"}``."""
        return {"actions": dict(self.actions), "events": self.events, "skipped": self.skipped,
                "last_version": self.last_version}


def ordered_actions(actions: dict[str, int]) -> list[tuple[str, int]]:
    """Each counted action of a summary's ``actions`` and its count: the controller's own in
    :data:`ACTIONS` order, then any other by name."""
    order = [*ACTIONS, *sorted(set(actions) - set(ACTIONS))]
    return [(action, actions[action]) for action in order if actions.get(action)]


def summarise_decisions(output_dir: str) -> DecisionSummary:
    """The log in ``output_dir`` (:func:`read_decisions`) summed up as a :class:`DecisionSummary`."""
    lines, skipped = read_decisions(output_dir)
    actions = Counter(str(line["action"]) for line in lines if line.get("action") is not None)
    versions = [line.get("version") for line in lines if line.get("version") is not None]
    return DecisionSummary(
        actions=dict(actions),
        events=sum(1 for line in lines if line.get("event") is not None),
        skipped=skipped,
        last_version=int(versions[-1]) if versions else None,
        decided=any(line.get("action") is not None for line in lines),
        lines=len(lines),
    )


def line_for_job_log(decision: Decision) -> str:
    """The decision as the job log shows it, one line; advice is shown apart, as :data:`ADVICE_LINE`."""
    reason = f" ({decision.reasons[0]})" if decision.reasons else ""
    if decision.action == "apply":
        return f"{PREFIX}: applied table v{decision.version}"
    if decision.action == "accept":
        return f"{PREFIX}: accepted table v{decision.version}"
    if decision.action == "revert":
        # The accepted table it returns to, which runs on under the next version.
        parent = (decision.evidence or {}).get("parent")
        if parent is None:
            return f"{PREFIX}: reverted to table v{decision.version}{reason}"
        return f"{PREFIX}: reverted to table v{parent} (as v{decision.version}){reason}"
    return f"{PREFIX}: {decision.action}{reason}"
