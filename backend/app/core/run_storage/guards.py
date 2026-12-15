"""Whether a trainer of a run's jobs may still be alive.

A job record that says "completed" proves nothing about the process: a backend
restart can lose track of a trainer that is still writing checkpoints. So a
run folder is only cleaned when every trainer of its jobs is shown gone.
Failing to look is never read as "gone".
"""
from __future__ import annotations

from collections.abc import Callable, Collection

TRAINER_SCRIPT = "run_trainer"


def _zombie_or_gone(proc) -> bool | None:  # noqa: ANN001
    """True when the process is gone or a zombie, False when alive, None unknown."""
    import psutil

    try:
        return proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return None


def live_trainer_reason(
    job_ids: Collection[str],
    stored_pids: Collection[int],
    *,
    process_iter: Callable | None = None,
) -> str | None:
    """A reason the folder must stay untouched, or None when no trainer is alive.

    The trainer's command line carries the job's config as JSON, job id
    included (``StandardPlugin.start_training``), so a readable command line
    names its job. A process whose command line can't be read (another user's,
    access denied) counts only when its pid is one stored for these jobs, so
    an ordinary host's unreadable system processes don't block every folder.
    """
    import psutil

    listing = process_iter or psutil.process_iter
    ids = [j for j in job_ids if j]
    stored = set(stored_pids)
    try:
        for proc in listing(["pid", "cmdline"]):
            pid, cmdline = proc.info.get("pid"), proc.info.get("cmdline")
            if cmdline:
                args = [str(a) for a in cmdline]
                if any(TRAINER_SCRIPT in a for a in args):
                    hit = next((j for j in ids if any(j in a for a in args)), None)
                    if hit:
                        return f"a trainer of job {hit} is still running (pid {pid})"
            elif pid in stored:
                gone = _zombie_or_gone(proc)
                if gone is None:
                    return f"process {pid} of this run cannot be inspected"
                if not gone:
                    return f"process {pid} of this run is still alive"
    except psutil.Error as exc:
        return f"the process list cannot be read ({exc})"
    except OSError as exc:
        return f"the process list cannot be read ({exc})"
    return None
