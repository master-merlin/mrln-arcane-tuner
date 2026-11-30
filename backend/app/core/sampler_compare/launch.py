"""A comparison's dry run and its launch, as ``scripts/compare_samplers.py`` runs them and a family
matrix runs them for each family."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from huggingface_hub.constants import HF_HUB_CACHE

from app.core.sampler_compare import isolation, plan, report, runner
from app.core.sampler_compare.plan import Comparison
from app.core.sampler_compare.runner import Seams

# What stops a launch before its queue, said as its one sentence.
FAILURES = (plan.ConfigError, RuntimeError, OSError, sqlite3.Error, ValueError, KeyError)


def dry_run(c: Comparison, seams: Seams, say: Callable[[str], None],
            say_problem: Callable[[str], None] | None = None) -> int:
    """Every check a run makes before it starts, and what it would copy; starts no backend or trainer.
    Each problem goes to ``say_problem``, else to ``say`` as ``PROBLEM: <text>``. A preparation
    child that outlives its kill is said as a problem and then raised (``runner.ChildrenSurvived``)."""
    problems: list[str] = []

    def problem(text: str) -> None:
        problems.append(text)
        if say_problem is None:
            say(f"PROBLEM: {text}")
        else:
            say_problem(text)

    say(f"comparison {c.name}: work folder {c.work_dir}")
    busy = runner.lock_problem(c)
    if busy:
        problem(busy)
    labels = [plan.label(arm, seed) for arm, seed in plan.queue(c)]
    say(f"queue ({len(labels)} runs): {', '.join(labels)}")
    if c.baseline is not None:
        say(f"baseline: {c.baseline}")
    try:
        prepared = runner.prepare(c, seams, copy=False)
    except runner.ChildrenSurvived as exc:  # nothing more may start beside it: no later check runs
        problem(str(exc))
        say(f"dry run: stopped: {exc}")
        raise
    except FAILURES as exc:
        problem(str(exc))
        prepared = None
    if prepared is not None:
        say(f"reference job {c.reference_job}: {prepared.definition_id}, read from {seams.user_db} (read-only)")
        for arm in c.arms:
            say(f"arm {arm}: " + report.sampler_line(report.sampler_text(prepared.facts, arm)))
        work = c.work_dir
        say(f"copy plan: dataset {prepared.dataset!r} from {prepared.source} ({len(prepared.manifest)} files, "
            f"without .cache and .thumbnails) -> {work / isolation.DATASET_FOLDER}; database {seams.user_db} "
            f"(read-only) -> {work / isolation.METADATA_SNAPSHOT} once, and from it "
            f"{work / isolation.ISOLATED_PATHS['MRLN_DB_PATH']}/<run>.db for each run; settings "
            f"{seams.user_settings} -> {work / isolation.ISOLATED_PATHS['MRLN_SETTINGS_PATH']}; server log -> "
            f"{work / isolation.ISOLATED_PATHS['MRLN_SERVER_LOG_PATH']}; runs -> {work / 'runs'}")
        for arm, seed in plan.queue(c):
            name = plan.label(arm, seed)
            folder = runner.run_dir(c, name, prepared.definition_id)
            state, why = runner.existing_run(c, name, folder, prepared.requested[name], prepared.manifest,
                                             record=False)
            if state == "refuse":
                problem(f"{name} (run earlier) would be refused: {why}")
            elif state == "reuse":
                say(f"{name}: finished earlier; reused")
            elif state == "partial":
                say(f"{name}: partial; would be moved aside to {c.work_dir / 'partial'}")
    for failed, read in runner.checks(c, seams, seams.read_card()):
        if failed:
            problem(failed)
        else:
            say(read)
    if c.allow_downloads:
        say(f"downloads on: a missing weight downloads, and the shared weight cache {HF_HUB_CACHE} is written to")
    else:
        say("downloads off: a missing weight fails the run; the shared weight cache is only read")
    say("dry run: " + ("OK" if not problems else "PROBLEMS above"))
    return 0 if not problems else 1


@dataclass(frozen=True)
class Outcome:
    """How a launch ended: the one line it says, the queue's (or the launch's) stop, the report it
    wrote in this launch (None when it wrote none), the exit code, and, when a child of a run or a
    preparation child outlived its kill (``runner.ChildrenSurvived``), that error: nothing more may
    start beside it."""

    line: str
    stop: str | None
    report: dict | None
    code: int
    survived: str | None = None

    @classmethod
    def stopped(cls, why: str, survived: str | None = None) -> Outcome:
        """A launch that wrote no report: ``stopped: <why>``, exit code 1."""
        return cls(f"stopped: {why}", why, None, 1, survived)


def run(c: Comparison, seams: Seams, report_only: bool) -> Outcome:
    """The queue (or, with ``report_only``, none) and the report, holding the work folder through
    both: a work folder another process holds is left untouched."""
    try:
        with runner.work_lock(c):
            return _launch(c, seams, report_only)
    except runner.WorkFolderBusy as exc:
        return Outcome.stopped(str(exc))


def _launch(c: Comparison, seams: Seams, report_only: bool) -> Outcome:
    try:
        prepared = runner.prepare(c, seams, copy=not report_only)
    except runner.ChildrenSurvived as exc:  # a preparation child outlived its kill
        return Outcome.stopped(str(exc), str(exc))
    except FAILURES as exc:
        return Outcome.stopped(str(exc))
    survived = None
    try:
        try:
            stop = None if report_only else runner.run_queue(c, seams, prepared)
        except runner.ChildrenSurvived as exc:  # the queue recorded the run: its report is still written
            stop, survived = exc.stop or str(exc), str(exc)
        code, written = report.write_report(c, stop, prepared)
    except Exception as exc:  # noqa: BLE001 - the reason, never a traceback
        return Outcome.stopped(f"{type(exc).__name__}: {exc}", survived)
    return Outcome(f"queue {'stopped: ' + stop if stop else 'done'}; report: {c.work_dir / 'report.txt'}",
                   stop, written, 1 if stop else code, survived)
