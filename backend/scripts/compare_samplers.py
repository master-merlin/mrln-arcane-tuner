"""Compare timestep samplers on one model and dataset, beside your running backend.

    python backend/scripts/compare_samplers.py my-comparison.json --dry-run
    python backend/scripts/compare_samplers.py my-comparison.json
    python backend/scripts/compare_samplers.py my-comparison.json --report-only

The config (see ``compare_samplers.example.json``) names a finished reference job, the arms (each
a set of timestep keys, or an opt-in noise sampler's keys), two or more seeds, the validation cadence, a port of its own and the
limits that stop a run. Every run trains the reference job's settings with only the arm's sampler
and the seed changed, on its own copy of the dataset, database and settings under the work folder,
with a backend of its own on the configured port. ``report.txt`` and ``report.json`` in the work
folder give the noise floor and every pair's verdict.

Two more arm keys: ``radc_controller_enabled`` (true or false) runs the RADC controller, which
needs ``noise_sampler`` ``band_table`` in the arm and ``validation.noise_draws`` of 2 or more;
``band_table_seed`` ``"family"`` (with ``noise_sampler`` ``band_table`` and no ``band_table``)
starts the band table from the family's own band shares: the band shares of the model's default
draws at the reference job's ``resolutions``, lifted to the arm's ``band_table_floor``. Every
run records the resolved table and its recipe, and a retry with either changed is refused.

``baseline`` names the arm that sets no key (the family default). The report then gives every
other arm ``candidate`` when its pair verdict against the baseline beats the noise floor with a
lower held-out loss, ``not a candidate`` when it is within the floor or worse, and ``no verdict``
with the reason when any run was not accepted or the pair has no verdict.

``--dry-run`` checks everything and starts no backend or trainer; ``--report-only`` writes the
report over the runs that finished. Exit codes: 0 done, 1 the queue stopped or a check failed
(the reason is printed), 2 the config can't be used.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # the checkout is shared and only read while a comparison runs

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

_BACKEND = Path(__file__).absolute().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.sampler_compare import launch, plan, runner  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", type=Path, help="the comparison's config file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="check everything; start no backend or trainer")
    mode.add_argument("--report-only", action="store_true", help="write the report over the finished runs")
    return parser


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None, seams: runner.Seams | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.config is None:
        parser.error("the config file is required")
    try:
        c = plan.load_comparison(args.config)
    except plan.ConfigError as exc:
        sys.stderr.write(f"compare_samplers: {exc}\n")
        return 2
    seams = seams or runner.Seams.real(c)
    if args.dry_run:
        try:
            return launch.dry_run(c, seams, _say)
        except runner.ChildrenSurvived:  # said already, with the reason
            return 1
    outcome = launch.run(c, seams, args.report_only)  # the work folder held through the report
    _say(outcome.line)
    return outcome.code


if __name__ == "__main__":
    sys.exit(main())
