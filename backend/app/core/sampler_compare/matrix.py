"""A family matrix: the sampler comparison's short impact test for every listed family, in turn.

Each family is one ``plan.Comparison``, checked by the same checker a comparison file goes through,
with its own work folder ``<matrix work folder>/families/<family>``. The matrix keeps no state of
its own: every start walks every family in config order, and a family's finished runs are reused
by its comparison's own rule.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.sampler_compare import launch, plan, promotion, report, runner
from app.core.sampler_compare.plan import BACKEND, Comparison, ConfigError
from app.core.sampler_compare.promotion import CANDIDATE, DEFAULT_KEPT, NO_VERDICT
from app.core.sampler_compare.runner import Seams

MATRIX_VERSION = 1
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
# The reference job a family without one is checked with (the shared keys and its own, as its
# comparison would take them): the comparison is dropped, never run.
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


def _family_given(name: str, settings: dict, entry: dict, family: str, work_dir: Path) -> dict:
    """The comparison config of one family: the shared settings, the family's own keys, its folder."""
    return {"version": plan.CONFIG_VERSION, "name": f"{name}-{family}",
            "reference_job": entry["reference_job"] or _PLACEHOLDER_JOB, "family": family,
            "work_dir": str(work_dir / FAMILIES_FOLDER / family),
            **settings, **{key: entry[key] for key in _FAMILY_OPTIONAL if key in entry}}


def load_matrix(path: Path) -> Matrix:
    """Read and check a family matrix's config file; every family's comparison is checked here."""
    path = Path(path)
    given = plan.read_config(path)
    plan.check_keys(str(path), given, _REQUIRED, _OPTIONAL)
    if given["version"] != MATRIX_VERSION:
        raise ConfigError(f"version {given['version']!r} is not {MATRIX_VERSION}")
    name = plan.check_name(given["name"])
    if given["baseline"] is None:
        raise ConfigError("a family matrix needs a baseline: the arm that sets no key (the family default)")
    entries = given["families"]
    if not isinstance(entries, list) or not entries:
        raise ConfigError("families must list one or more families")
    base_dir = path.resolve().parent
    work_dir = plan.resolve_work_dir(given.get("work_dir"), BACKEND / "outputs" / "sampler_compare_matrix" / name,
                                     base_dir)
    settings = {key: given[key] for key in _SHARED if key in given}
    seen: list[str] = []
    for i, entry in enumerate(entries):
        plan.check_keys(f"families[{i}]", entry, _FAMILY_KEYS, _FAMILY_OPTIONAL)
        family = entry["family"]
        if not isinstance(family, str) or not _FAMILY.match(family):
            raise ConfigError(f"the family name {family!r} must be lowercase letters, digits or '_', "
                              "up to 32, as the registry spells it")
        if family in seen:
            raise ConfigError(f"family {family!r} repeats: list each family once")
        seen.append(family)
        job = entry["reference_job"]
        if job is not None and (not isinstance(job, str) or not job):
            raise ConfigError(f"family {family}: reference_job must be a job id or null")
    _check_name_fits(name, seen)
    families = []
    for entry, family in zip(entries, seen, strict=True):
        job = entry["reference_job"]
        try:
            c = plan.comparison_from(_family_given(name, settings, entry, family, work_dir), "its comparison",
                                     base_dir)
        except ConfigError as exc:  # every refusal names the family it is about
            raise ConfigError(f"{path} family {family}: {exc}") from None
        families.append(Family(family, job, c if job is not None else None))
    return Matrix(name, tuple(families), settings, work_dir)


def _check_name_fits(name: str, families: list[str]) -> None:
    """Each family's comparison is named ``<name>-<family>`` (``_family_given``): the matrix name
    leaves room for the longest family's."""
    longest = max(families, key=len)
    limit = plan.NAME_MAX - 1 - len(longest)
    if len(name) > limit:
        raise ConfigError(f"the matrix name {name!r} is {len(name)} characters; each family's comparison is named "
                          f"<name>-<family>, and with the family {longest!r} that passes {plan.NAME_MAX}: "
                          f"give a matrix name of {limit} characters or fewer")


# ── One row per family ──────────────────────────────────────────────────────


def _verdict(family: Family, outcome: launch.Outcome | None, written: dict | None) -> tuple[str, str, list[str]]:
    """(verdict, reason, candidate arms), by one rule order: no reference job, no report written
    in this pass, a stopped queue, then the report's own ``promotion.overall``. A missing result
    is never read as the default kept."""
    if family.comparison is None:
        return UNSUPPORTED, NO_REFERENCE, []
    if written is None:
        return NO_VERDICT, (outcome.stop if outcome is not None and outcome.stop else "no report was written"), []
    if written.get("queue_stop"):
        return NO_VERDICT, written["queue_stop"], []
    return promotion.overall(written.get("promotion"))


def _samplers(written: dict) -> dict[str, str]:
    """Each arm's effective sampler, as its first run in the report reads it."""
    out: dict[str, str] = {}
    for row in written.get("runs") or []:
        out.setdefault(row["arm"], report.sampler_line(row["sampler"]))
    return out


def family_row(family: Family, outcome: launch.Outcome | None) -> dict:
    """One family's row of the matrix, from the report its comparison wrote in this pass."""
    written = outcome.report if outcome is not None else None
    verdict, reason, candidates = _verdict(family, outcome, written)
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
    no backend or trainer and creates nothing. After a preparation child that outlived its kill,
    every later family is a problem, not checked, and starts nothing."""
    problems = 0

    def problem(text: str) -> None:
        nonlocal problems
        problems += 1
        say(f"PROBLEM: {text}")

    say(f"family matrix {m.name}: work folder {m.work_dir}")
    busy = lock_problem(m)
    if busy:
        problem(busy)
    runs, minutes, survived = 0, 0.0, None
    for family in m.families:
        c = family.comparison
        if c is None:
            say(f"family {family.name}: {UNSUPPORTED} ({NO_REFERENCE})")
            continue
        say(f"family {family.name}: reference job {family.reference_job}")
        queued = len(plan.queue(c))
        runs += queued
        minutes += queued * c.limits.run_minutes
        if survived is not None:
            problem(f"family {family.name}: not checked: {survived} in an earlier family")
            continue
        try:
            launch.dry_run(c, seams_for(c), say, lambda text, name=family.name: problem(f"family {name}: {text}"))
        except runner.ChildrenSurvived as exc:  # said by its dry run; nothing more may start beside it
            survived = str(exc)
        except Exception as exc:  # noqa: BLE001 - this family's reason; the next family is still checked
            problem(f"family {family.name}: {type(exc).__name__}: {exc}")
    say(f"matrix: {runs} runs, up to {minutes:g} minutes by limits.run_minutes")
    say("matrix dry run: " + ("OK" if not problems else "PROBLEMS above"))
    return 0 if not problems else 1


def walk(m: Matrix, seams_for: Callable[[Comparison], Seams], report_only: bool) -> list[dict]:
    """Every family in config order, one at a time, each through its comparison's own launch:
    -> one row per family. A family that stops is its own ``no verdict`` and the walk goes on,
    unless a child of its runs or of its preparation outlived its kill: then every family after it is ``no verdict``
    with that reason and starts nothing. The caller holds the matrix's lock (``matrix_lock``)."""
    rows, survived = [], None
    for family in m.families:
        outcome = None
        if family.comparison is not None and survived is not None:
            outcome = launch.Outcome.stopped(f"not started: {survived} in an earlier family", survived)
        elif family.comparison is not None:
            try:
                outcome = launch.run(family.comparison, seams_for(family.comparison), report_only)
            except Exception as exc:  # noqa: BLE001 - this family's reason; the next family still runs
                outcome = launch.Outcome.stopped(f"{type(exc).__name__}: {exc}",
                                                 str(exc) if isinstance(exc, runner.ChildrenSurvived) else None)
            survived = outcome.survived
        rows.append(family_row(family, outcome))
    return rows


def run_matrix(m: Matrix, seams_for: Callable[[Comparison], Seams], report_only: bool) -> list[dict]:
    """``walk`` under the matrix's lock: another process on the matrix's folder raises
    ``runner.WorkFolderBusy`` before anything starts."""
    with matrix_lock(m):
        return walk(m, seams_for, report_only)
