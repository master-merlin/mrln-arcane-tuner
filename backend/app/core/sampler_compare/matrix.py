"""A family matrix: the sampler comparison's short impact test for every listed family, in turn.

Each family is one ``plan.Comparison``, checked by the same checker a comparison file goes through,
with its own work folder ``<matrix work folder>/families/<family>``. The matrix keeps no state of
its own: every start walks every family in config order, and a family's finished runs are reused
by its comparison's own rule.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.sampler_compare import plan
from app.core.sampler_compare.plan import BACKEND, Comparison, ConfigError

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
