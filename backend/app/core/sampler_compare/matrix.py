"""A family matrix: the sampler comparison's short impact test for every listed family, in turn.

Each family is one ``plan.Comparison``, checked by the same checker a comparison file goes through,
with its own work folder ``<matrix work folder>/families/<family>``. The matrix keeps no state of
its own: every start walks every family in config order, and a family's finished runs are reused
by its comparison's own rule.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.sampler_compare import launch, plan, promotion, runner
from app.core.sampler_compare.plan import BACKEND, Comparison, ConfigError
from app.core.sampler_compare.runner import Seams

MATRIX_VERSION = 1
CANDIDATE = "candidate"
DEFAULT_KEPT = "default kept"
NO_VERDICT = "no verdict"
UNSUPPORTED = "unsupported"
VERDICTS = (CANDIDATE, DEFAULT_KEPT, NO_VERDICT, UNSUPPORTED)
NO_REFERENCE = "no reference job"

FAMILIES_FOLDER = "families"
_FAMILY = re.compile(r"^[a-z0-9][a-z0-9_]{0,31}$")
_REQUIRED = ("version", "name", "families", "arms", "baseline", "seeds", "steps", "validation", "port", "limits")
_OPTIONAL = ("cpu_affinity", "allow_downloads", "work_dir")
# The keys every family's comparison takes from the matrix as they are given.
_SHARED = ("arms", "baseline", "seeds", "steps", "validation", "port", "limits", "cpu_affinity", "allow_downloads")
_FAMILY_KEYS = ("family", "reference_job")
_FAMILY_OPTIONAL = ("dataset", "global_triggerword", "steps")
# The reference job a family without one is checked with: no comparison of it is ever run.
_PLACEHOLDER_JOB = "none"


@dataclass(frozen=True)
class Family:
    name: str
    reference_job: str | None
    comparison: Comparison | None  # None for a family without a reference job


@dataclass(frozen=True)
class Matrix:
    name: str
    families: tuple[Family, ...]
    settings: dict[str, Any]  # the shared keys as the config gives them
    work_dir: Path


def _family_given(given: dict, entry: dict, name: str, work_dir: Path) -> dict:
    """The comparison config of one family: the shared keys, the family's own, its folder."""
    out = {"version": plan.CONFIG_VERSION, "name": f"{given['name']}-{name}",
           "reference_job": entry["reference_job"] or _PLACEHOLDER_JOB, "family": name,
           "work_dir": str(work_dir / FAMILIES_FOLDER / name)}
    out.update({key: given[key] for key in _SHARED if key in given})
    out.update({key: entry[key] for key in _FAMILY_OPTIONAL if key in entry})
    return out


def load_matrix(path: Path) -> Matrix:
    """Read and check a family matrix's config file; every family's comparison is checked here."""
    path = Path(path)
    try:
        given = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from None
    plan._keys(str(path), given, _REQUIRED, _OPTIONAL)
    if given["version"] != MATRIX_VERSION:
        raise ConfigError(f"version {given['version']!r} is not {MATRIX_VERSION}")
    name = given["name"]
    if not isinstance(name, str) or not plan._NAME.match(name):
        raise ConfigError(f"name {name!r} must be letters, digits, '.', '_' or '-'")
    if given["baseline"] is None:
        raise ConfigError("a family matrix needs a baseline: the arm that sets no key (the family default)")
    entries = given["families"]
    if not isinstance(entries, list) or not entries:
        raise ConfigError("families must list one or more families")
    work = given.get("work_dir")
    if work is None:
        work_dir = BACKEND / "outputs" / "sampler_compare_matrix" / name
    elif isinstance(work, str) and work:
        work_dir = Path(work) if Path(work).is_absolute() else path.resolve().parent / work
    else:
        raise ConfigError("work_dir must be a folder path")
    families, seen = [], set()
    for i, entry in enumerate(entries):
        plan._keys(f"families[{i}]", entry, _FAMILY_KEYS, _FAMILY_OPTIONAL)
        family = entry["family"]
        if not isinstance(family, str) or not _FAMILY.match(family):
            raise ConfigError(f"the family name {family!r} must be lowercase letters, digits or '_', "
                              "up to 32, as the registry spells it")
        if family in seen:
            raise ConfigError(f"family {family!r} repeats: list each family once")
        seen.add(family)
        job = entry["reference_job"]
        if job is not None and (not isinstance(job, str) or not job):
            raise ConfigError(f"family {family}: reference_job must be a job id or null")
        c = plan.comparison_from(_family_given(given, entry, family, work_dir), f"{path} family {family}",
                                 path.resolve().parent)
        families.append(Family(family, job, c if job is not None else None))
    settings = {key: given[key] for key in _SHARED if key in given}
    return Matrix(name, tuple(families), settings, work_dir)


# ── One row per family ──────────────────────────────────────────────────────


def _verdict(family: Family, outcome: launch.Outcome | None) -> tuple[str, str, list[str]]:
    """(verdict, reason, candidate arms), by one rule order: no reference job, no report written
    in this pass, a stopped queue, a candidate arm, an arm without a verdict, else the default kept.
    A missing result is never read as the default kept."""
    if family.comparison is None:
        return UNSUPPORTED, NO_REFERENCE, []
    written = outcome.report if outcome is not None else None
    if written is None:
        return NO_VERDICT, (outcome.stop if outcome is not None and outcome.stop else "no report was written"), []
    if written.get("queue_stop"):
        return NO_VERDICT, written["queue_stop"], []
    arms = (written.get("promotion") or {}).get("arms") or {}
    if not arms:
        return NO_VERDICT, "the report holds no arm's promotion verdict", []
    candidates = [arm for arm, verdict in arms.items() if verdict["verdict"] == promotion.CANDIDATE]
    if candidates:
        return CANDIDATE, f"{', '.join(candidates)} beat the family default by more than the noise floor", candidates
    for arm, verdict in arms.items():
        if verdict["verdict"] != promotion.NOT_CANDIDATE:
            return NO_VERDICT, f"{arm}: {verdict['reason']}", []
    return DEFAULT_KEPT, "no arm beats the family default by more than the noise floor", []


def _samplers(written: dict) -> dict[str, str]:
    """Each arm's effective sampler, as its first run in the report reads it."""
    out: dict[str, str] = {}
    for row in written.get("runs") or []:
        out.setdefault(row["arm"], ", ".join(f"{key} {value}" for key, value in row["sampler"].items()))
    return out


def family_row(family: Family, outcome: launch.Outcome | None) -> dict:
    """One family's row of the matrix, from the report its comparison wrote in this pass."""
    verdict, reason, candidates = _verdict(family, outcome)
    written = outcome.report if outcome is not None else None
    found = (written or {}).get("promotion") or {}
    return {
        "family": family.name,
        "reference_job": family.reference_job,
        "model": written["settings"]["model"] if written else None,
        "verdict": verdict,
        "reason": reason,
        "candidates": candidates,
        "arms": found.get("arms") or {},
        "floor": found.get("floor"),
        "samplers": _samplers(written) if written else {},
        "queue_stop": outcome.stop if outcome is not None else None,
        "report": str(family.comparison.work_dir / "report.json") if written else None,
    }


# ── The walk ────────────────────────────────────────────────────────────────


def _busy(m: Matrix) -> str:
    return (f"another family matrix is running in {m.work_dir} (it holds {m.work_dir / runner.LOCK_FILE}); "
            "wait for it to end, or give this one another name")


def matrix_lock(m: Matrix):
    """The matrix's work folder for this process alone (``runner.folder_lock``)."""
    return runner.folder_lock(m.work_dir, _busy(m))


def lock_problem(m: Matrix) -> str | None:
    """Why the matrix's work folder is busy now, or None; creates nothing."""
    return runner.folder_lock_problem(m.work_dir, _busy(m))


def dry_run(m: Matrix, seams_for: Callable[[Comparison], Seams], say: Callable[[str], None]) -> int:
    """Every family's own dry run (``launch.dry_run``), each problem named with its family; starts
    no backend or trainer and creates nothing."""
    problems = 0

    def problem(text: str) -> None:
        nonlocal problems
        problems += 1
        say(f"PROBLEM: {text}")

    say(f"family matrix {m.name}: work folder {m.work_dir}")
    busy = lock_problem(m)
    if busy:
        problem(busy)
    runs, minutes = 0, 0.0
    for family in m.families:
        c = family.comparison
        if c is None:
            say(f"family {family.name}: {UNSUPPORTED} ({NO_REFERENCE})")
            continue
        say(f"family {family.name}: reference job {family.reference_job}")
        runs += len(plan.queue(c))
        minutes += len(plan.queue(c)) * c.limits.run_minutes

        def family_say(text: str, name: str = family.name) -> None:
            if text.startswith("PROBLEM: "):
                problem(f"family {name}: {text[len('PROBLEM: '):]}")
            else:
                say(text)

        try:
            launch.dry_run(c, seams_for(c), family_say)
        except Exception as exc:  # noqa: BLE001 - this family's reason; the next family is still checked
            problem(f"family {family.name}: {type(exc).__name__}: {exc}")
    say(f"matrix: {runs} runs, up to {minutes:g} minutes by limits.run_minutes")
    say("matrix dry run: " + ("OK" if not problems else "PROBLEMS above"))
    return 0 if not problems else 1


def run_matrix(m: Matrix, seams_for: Callable[[Comparison], Seams], report_only: bool) -> list[dict]:
    """Every family in config order, one at a time, each through its comparison's own launch:
    -> one row per family. A family that stops is its own ``no verdict`` and the walk goes on;
    another process on the matrix's folder raises ``runner.WorkFolderBusy`` before anything starts."""
    rows = []
    with matrix_lock(m):
        for family in m.families:
            outcome = None
            if family.comparison is not None:
                try:
                    outcome = launch.run(family.comparison, seams_for(family.comparison), report_only)
                except Exception as exc:  # noqa: BLE001 - this family's reason; the next family still runs
                    why = f"{type(exc).__name__}: {exc}"
                    outcome = launch.Outcome(f"stopped: {why}", why, None, 1)
            rows.append(family_row(family, outcome))
    return rows
