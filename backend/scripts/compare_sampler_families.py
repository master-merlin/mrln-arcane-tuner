"""Run the short sampler impact test for every listed family, one family at a time.

    python backend/scripts/compare_sampler_families.py my-matrix.json --dry-run
    python backend/scripts/compare_sampler_families.py my-matrix.json
    python backend/scripts/compare_sampler_families.py my-matrix.json --report-only

The config (see ``compare_sampler_families.example.json``) names the matrix, the ``families`` (each
a registry family id with a finished reference job of that family, or ``null`` when there is none
yet) and the keys every family's comparison shares: the arms, the ``baseline`` arm (the family
default, required), the seeds, the steps, the validation cadence, the port and the limits. A
family may set its own ``dataset``, ``global_triggerword`` and ``steps``.

Every family runs as its own comparison (see ``compare_samplers.py``) in
``<work folder>/families/<family>``, after the one before it ended; a family that stops is
recorded and the next one runs (unless a process of its runs outlived its kill: then the families
after it start nothing and get ``no verdict`` with that reason). Each family gets one verdict: ``candidate`` (an arm beats the
family default by more than the noise floor), ``default kept``, ``no verdict`` (with its reason)
or ``unsupported`` (no reference job). ``family_matrix.json`` and ``family_matrix.txt`` in the
work folder list them all, negative results included. Started again, the matrix trains only
what is not finished: each family reuses its finished runs by the comparison's own rule.

``--dry-run`` runs every family's own dry run and starts no backend or trainer;
``--report-only`` writes every family's report and the matrix over the runs that finished. Exit
codes: 0 every family with a reference job has a verdict, 1 a family has no verdict, the work
folder is busy or a check failed (the reason is printed), 2 the config can't be used.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # the checkout is shared and only read while a comparison runs

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

_BACKEND = Path(__file__).absolute().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.sampler_compare import matrix, matrix_report, plan, runner  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", type=Path, help="the family matrix's config file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="check every family; start no backend or trainer")
    mode.add_argument("--report-only", action="store_true", help="write the reports over the finished runs")
    return parser


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _seams_for(seams: runner.Seams | None):
    """Each family's seams: the given ones, else the real ones, made once, when a family first asks."""
    def seams_for(c: plan.Comparison) -> runner.Seams:
        nonlocal seams
        if seams is None:
            seams = runner.Seams.real(c)
        return seams

    return seams_for


def main(argv: list[str] | None = None, seams: runner.Seams | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.config is None:
        parser.error("the config file is required")
    try:
        m = matrix.load_matrix(args.config)
    except plan.ConfigError as exc:
        sys.stderr.write(f"compare_sampler_families: {exc}\n")
        return 2
    seams_for = _seams_for(seams)
    if args.dry_run:
        return matrix.dry_run(m, seams_for, _say)
    try:
        code, headline = matrix_report.run_and_write(m, seams_for, args.report_only)
    except runner.WorkFolderBusy as exc:
        _say(f"stopped: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - the reason, never a traceback
        _say(f"stopped: {type(exc).__name__}: {exc}")
        return 1
    _say(headline)
    _say(f"report: {m.work_dir / matrix_report.TEXT_FILE}")
    return code


if __name__ == "__main__":
    sys.exit(main())
