"""Whether a trainer of a run's jobs may still be alive.

A job record that says "completed" proves nothing about the process: a backend
restart can lose track of a trainer that is still writing checkpoints. So a
run folder is only cleaned when every trainer of its jobs is shown gone.
Failing to look is never read as "gone".
"""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass

TRAINER_SCRIPT = "run_trainer"


@dataclass(frozen=True)
class Trainers:
    """One look at the process table, shared by every run it is checked against.

    ``cmdlines``: ``(pid, command line)`` of each readable process that runs
    the trainer script. ``unreadable``: pids whose command line can't be read
    and that are not shown gone or zombie. ``error``: the listing failed.
    """

    cmdlines: tuple[tuple[int, str], ...]
    unreadable: frozenset[int]
    error: str | None


def scan_trainers(process_iter: Callable | None = None) -> Trainers:
    """List the processes once; psutil is imported here, never at startup."""
    import psutil

    listing = process_iter or psutil.process_iter
    cmdlines: list[tuple[int, str]] = []
    unreadable: set[int] = set()
    try:
        for proc in listing(["pid", "cmdline", "status"]):
            pid = proc.info.get("pid")
            cmdline = proc.info.get("cmdline")
            if cmdline:
                text = " ".join(str(a) for a in cmdline)
                if TRAINER_SCRIPT in text:
                    cmdlines.append((pid, text))
            elif proc.info.get("status") != psutil.STATUS_ZOMBIE:
                unreadable.add(pid)
    except (psutil.Error, OSError) as exc:
        return Trainers((), frozenset(), f"the process list cannot be read ({exc})")
    return Trainers(tuple(cmdlines), frozenset(unreadable), None)


def live_trainer_reason(
    trainers: Trainers, job_ids: Collection[str], pids: Collection[int]
) -> str | None:
    """A reason the folder must stay untouched, or None when no trainer is alive.

    The trainer's command line carries the job's config as JSON, job id
    included (``StandardPlugin.start_training``), so a readable command line
    names its job. A process whose command line can't be read (another user's,
    access denied) counts only when its pid is one held for these jobs, so an
    ordinary host's unreadable system processes don't block every folder.
    """
    if trainers.error:
        return trainers.error
    ids = [j for j in job_ids if j]
    for pid, text in trainers.cmdlines:
        hit = next((j for j in ids if j in text), None)
        if hit:
            return f"a trainer of job {hit} is still running (pid {pid})"
    for pid in pids:
        if pid in trainers.unreadable:
            return f"process {pid} of this run cannot be inspected and may still be alive"
    return None
