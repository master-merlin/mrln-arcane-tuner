"""Whether a trainer of a run's jobs may still be alive.

A job record that says "completed" proves nothing about the process: a backend
restart can lose track of a trainer that is still writing checkpoints. So a
run folder is only cleaned when every trainer of its jobs is shown gone.
Failing to look is never read as "gone".
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field

TRAINER_SCRIPT = "run_trainer"
# Seconds a process start may lie outside its job's lifetime and still be its
# trainer: both clocks are the wall clock, read at slightly different moments.
CLOCK_SLACK = 2.0

Lifetime = tuple[float | None, float | None]  # (job created, job finished); None: unknown, not over


@dataclass(frozen=True)
class Trainers:
    """One look at the process table, shared by every run it is checked against.

    ``cmdlines``: ``(pid, command line)`` of each readable process that runs
    the trainer script. ``unreadable``: pids whose command line can't be read
    and that are not shown gone or zombie. ``error``: the listing failed.
    ``started``: the start time of each unreadable pid whose start could be read.
    """

    cmdlines: tuple[tuple[int, str], ...]
    unreadable: frozenset[int]
    error: str | None
    started: Mapping[int, float] = field(default_factory=dict)


def scan_trainers(process_iter: Callable | None = None) -> Trainers:
    """List the processes once; psutil is imported here, never at startup."""
    import psutil

    listing = process_iter or psutil.process_iter
    cmdlines: list[tuple[int, str]] = []
    unreadable: set[int] = set()
    started: dict[int, float] = {}
    try:
        for proc in listing(["pid", "cmdline", "status", "create_time"]):
            pid = proc.info.get("pid")
            cmdline = proc.info.get("cmdline")
            if cmdline:
                text = " ".join(str(a) for a in cmdline)
                if TRAINER_SCRIPT in text:
                    cmdlines.append((pid, text))
            elif proc.info.get("status") != psutil.STATUS_ZOMBIE:
                unreadable.add(pid)
                if isinstance(proc.info.get("create_time"), (int, float)):
                    started[pid] = float(proc.info["create_time"])
    except (psutil.Error, OSError) as exc:
        return Trainers((), frozenset(), f"the process list cannot be read ({exc})")
    return Trainers(tuple(cmdlines), frozenset(unreadable), None, started)


def trainers_of(pids: Collection[int]) -> Trainers:
    """``scan_trainers`` looking at ``pids`` only: one process each, not the
    whole table (a full scan can take seconds on Windows). A pid that is gone
    is left out; one whose details are denied is unreadable."""

    def listing(attrs):  # noqa: ANN001, ANN202
        import psutil

        for pid in pids:
            try:
                proc = psutil.Process(pid)
                proc.info = proc.as_dict(attrs, ad_value=None)
            except psutil.NoSuchProcess:
                continue
            yield proc

    return scan_trainers(listing)


def attempt_finish(finished: float | None, starts: Collection[float | None]) -> float | None:
    """When the job's latest attempt ended: ``finished``, unless an attempt
    started after it (a relaunch whose end is not known yet): then None."""
    if finished is None or any(s is not None and s > finished for s in starts):
        return None
    return finished


def _reused(start: float | None, lifetime: Lifetime | None) -> bool:
    """Whether a process that started at ``start`` is shown not to be the
    trainer of a job alive over ``lifetime``: it began before the job or
    after the job ended. Anything unknown proves nothing."""
    if start is None or lifetime is None:
        return False
    created, finished = lifetime
    if created is not None and start < created - CLOCK_SLACK:
        return True
    return finished is not None and start > finished + CLOCK_SLACK


def live_trainer_reason(
    trainers: Trainers,
    job_ids: Collection[str],
    pids: Collection[int],
    lifetimes: Mapping[int, Lifetime] | None = None,
) -> str | None:
    """A reason the folder must stay untouched, or None when no trainer is alive.

    The trainer's command line carries the job's config as JSON, job id
    included (``StandardPlugin.start_training``), so a readable command line
    names its job. A process whose command line can't be read (another user's,
    access denied) counts only when its pid is one held for these jobs, so an
    ordinary host's unreadable system processes don't block every folder;
    and, the job finished, only until its start time shows the pid reused
    (``lifetimes``: each pid's job lifetime).
    """
    if trainers.error:
        return trainers.error
    ids = [j for j in job_ids if j]
    for pid, text in trainers.cmdlines:
        hit = next((j for j in ids if j in text), None)
        if hit:
            return f"a trainer of job {hit} is still running (pid {pid})"
    for pid in pids:
        if pid in trainers.unreadable and not _reused(trainers.started.get(pid), (lifetimes or {}).get(pid)):
            return f"process {pid} of this run cannot be inspected and may still be alive"
    return None
