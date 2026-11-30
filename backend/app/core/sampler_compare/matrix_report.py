"""The family matrix's files: ``family_matrix.json`` (one row per family, in config order) and
``family_matrix.txt``, which lists the candidates, every negative result and every unsupported
family, each section printed even when it is empty."""
from __future__ import annotations

import datetime
from collections.abc import Callable

from app.core.sampler_compare import isolation, matrix, promotion
from app.core.sampler_compare.matrix import Matrix
from app.core.sampler_compare.plan import Comparison
from app.core.sampler_compare.runner import Seams

JSON_FILE = "family_matrix.json"
TEXT_FILE = "family_matrix.txt"


def _arm_lines(row: dict) -> list[str]:
    lines = []
    for arm, verdict in row["arms"].items():
        if verdict["verdict"] == promotion.NO_VERDICT:
            lines.append(f"    {arm}: {promotion.NO_VERDICT}: {verdict['reason']}")
            continue
        gap = "" if verdict["gap"] is None else f", gap {verdict['gap']:+.5f}"
        lines.append(f"    {arm}: {verdict['verdict']} ({verdict['reason']}{gap})")
    return lines


def _family_line(row: dict) -> str:
    model = f" ({row['model']})" if row["model"] else ""
    return f"  {row['family']}{model}: {row['verdict']}: {row['reason']}"


def _section(title: str, lines: list[str]) -> list[str]:
    return [title, *(lines or ["  none"]), ""]


def text(out: dict) -> str:
    """``family_matrix.txt`` from what ``family_matrix.json`` holds."""
    rows, counts = out["families"], out["counts"]
    candidates, negative, unsupported = [], [], []
    for row in rows:
        if row["verdict"] == matrix.CANDIDATE:
            candidates += [_family_line(row), *_arm_lines(row)]
        elif row["verdict"] == matrix.DEFAULT_KEPT:
            negative += [_family_line(row), *_arm_lines(row)]
        elif row["verdict"] == matrix.NO_VERDICT:
            negative.append(_family_line(row))
        else:
            unsupported.append(f"  {row['family']}: {row['reason']}")
    lines = [f"Family matrix {out['name']}: " + ", ".join(f"{counts[v]} {v}" for v in matrix.VERDICTS), ""]
    lines += _section("Candidates:", candidates)
    lines += _section("Negative results:", negative)
    lines += _section("Unsupported:", unsupported)
    lines += _section("Reports:", [f"  {row['family']}: {row['report']}" for row in rows if row["report"]])
    return "\n".join(lines)


def write_matrix(m: Matrix, rows: list[dict]) -> int:
    """Write both files through fresh files; -> 0 when no family is ``no verdict``, else 1."""
    out = {
        "version": matrix.MATRIX_VERSION,
        "written": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "name": m.name,
        "settings": m.settings,
        "counts": {verdict: sum(row["verdict"] == verdict for row in rows) for verdict in matrix.VERDICTS},
        "families": rows,
    }
    isolation.write_json(m.work_dir / JSON_FILE, out)
    isolation.write_bytes(m.work_dir / TEXT_FILE, text(out).encode("utf-8"))
    return 1 if out["counts"][matrix.NO_VERDICT] else 0


def run_and_write(m: Matrix, seams_for: Callable[[Comparison], Seams], report_only: bool) -> int:
    """Walk the families and write the matrix files, under one hold of the matrix's folder from
    the first family to the second file's move into place: no other start publishes in between,
    and no older walk writes over a newer one. The only caller of ``write_matrix`` outside tests."""
    with matrix.matrix_lock(m):
        return write_matrix(m, matrix.run_matrix(m, seams_for, report_only))
