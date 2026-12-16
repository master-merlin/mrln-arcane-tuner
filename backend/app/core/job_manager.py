"""Training job lifecycle manager.

Orchestrates job creation, subprocess launching, log streaming,
pause/resume/stop signals, and event broadcasting.  Runs as a
singleton ``job_manager`` instance.
"""

from __future__ import annotations

import asyncio
import copy
import json as _json
import os
import re
import signal
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path

import structlog

from typing import Any

from app.core.events import event_manager
from app.core.job import (
    PRE_ADAPTIVE_TARGETED_LAYERS,
    Job,
    JobStatus,
    restore_user_targeted_layers,
)
from app.core.naming import model_part_from_definition_id
from app.core.log_tailer import LogTailer, LOG_FILENAME
from app.core.plugin_manager import plugin_manager
from app.core.run_storage.guards import TRAINER_SCRIPT, Trainers, attempt_finish, live_trainer_reason
from app.core.run_storage.inventory import (
    JobRef,
    RunFolder,
    anchored,
    group_runs,
    parent_of,
    real_child,
    run_key,
)

logger = structlog.get_logger(__name__)

# A job in one of these may still write to its run folder.
_ACTIVE_STATUSES = tuple(s.value for s in (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.PAUSED))


class JobConflictError(Exception):
    """Raised when an operation refuses to act on a job in its current state
    without an explicit override (e.g. deleting a RUNNING/PAUSED job without
    ``force=True``). Routes translate this to HTTP 409."""


class GpuOccupied(ValueError):
    """Another job holds the GPU (see ``JobManager._gpu_occupant``)."""


class LaunchClaimed(GpuOccupied):
    """Another thread is launching this job (see ``JobManager._claim_launch``)."""


def _parse_persisted_log_lines(log_path: str, limit: int = 1000) -> list[str]:
    """Reconstruct a job's display log tail from its persisted ``job_log.jsonl``.

    Lets a stopped/failed job (or one whose in-memory buffer was lost to a
    backend restart) still show its tail. Returns the last *limit* renderable
    lines: ``log`` data verbatim, ``warning``/``exit`` flagged inline. Per-step
    metric entries are skipped — parity with the in-memory buffer, which only
    stores ``log`` lines.
    """
    if not os.path.isfile(log_path):
        return []
    out: list[str] = []
    try:
        with open(log_path, encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = _json.loads(raw)
                except ValueError:
                    continue
                msg_type = entry.get("type")
                data = entry.get("data")
                if msg_type == "log":
                    out.append(str(data))
                elif msg_type == "warning":
                    out.append(f"[WARNING] {data}")
                elif msg_type == "exit" and isinstance(data, dict) and data.get("code"):
                    err = data.get("error") or f"exited with code {data.get('code')}"
                    out.append(f"[EXIT] {err}")
    except OSError:
        pass
    return out[-limit:]


_MIRROR_LEVEL = {"log": "info", "warning": "warning"}

# Live status_label shown while start_job's preflight downloads the base
# model. A module constant because start_job later CLEARS the label only if
# it still equals this exact string (a preflight FAILURE label must survive
# the clear) — set-site and clear-compare must never drift apart.
_PREFLIGHT_DOWNLOAD_LABEL = "Downloading base model…"

# The defaults the writers give a config that leaves a naming field out
# (``run_dirs_of_config``): this resolver's and ``run_trainer``'s lora name,
# then the trainer's (``pipeline_optimization``, ``sampling``); and the
# definition ``StandardPlugin.start_training`` launches with.
_LORA_NAME_DEFAULTS = ("untitled", "lora")
_LAUNCH_DEFINITION_DEFAULT = "sdxl_base_1.0"


def _definition_id_of(config: dict) -> str:
    """The config's ``definition_id`` as the folder resolvers read it: a
    missing or null one is ``""`` (``run_dirs_of_config`` adds the launch's
    default), any other value its text, so a stored row never breaks a listing."""
    value = config.get("definition_id")
    return "" if value is None else str(value)


def _check_naming_fields(config: dict) -> None:
    """Refuse a naming field the writers can't use: a ``definition_id`` that
    is neither missing, null nor text (the launch passes it to the trainer as
    a command-line argument), and an ``output_dir`` or ``lora_name`` given as
    anything but text (the trainer joins them into its folder)."""
    value = config.get("definition_id")
    if value is not None and not isinstance(value, str):
        raise ValueError(f"definition_id must be text, not {type(value).__name__}")
    for field in ("output_dir", "lora_name"):
        if field in config and not isinstance(config[field], str):
            raise ValueError(f"{field} must be text, not {type(config[field]).__name__}")

# Training-state folder names a job can resume from (mirrors the saver +
# the validation regex in job_routes.py). Anchored, so it also blocks path
# traversal in the user-supplied checkpoint_dir.
_RESUMABLE_DIR_RE = re.compile(r"^(final|checkpoint-\d{3,})$")


def _trainer_msg_for_server_log(msg_type: str, data: Any) -> tuple[str, str] | None:
    """Map a trainer job-log entry to a ``(level, text)`` pair for the SERVER log.

    Returns ``None`` for entry types that would only flood the server log
    (per-step metrics, UI status labels, cache-ready, clean exits). The trainer
    is a separate process, so mirroring these into the main logger is what makes
    them visible in the Server log viewer (and its download) and persisted in
    ``server.log``.
    """
    if msg_type in _MIRROR_LEVEL:
        return (_MIRROR_LEVEL[msg_type], str(data))
    if msg_type == "exit" and isinstance(data, dict) and data.get("code"):
        err = data.get("error") or f"exited with code {data.get('code')}"
        return ("error", f"trainer exited: {err}")
    return None


class JobManager:
    """Manages the lifecycle of training jobs (create → run → finish)."""

    # ── Auto-resume on transient GPU fault ───────────────────────────────
    # A TDR / ``GpuRcReset`` wedges the device and the trainer dies with
    # ``cudaErrorUnknown`` (surfaced at whatever CUDA call touches the dead
    # context — usually ``loss.backward()``). The run's checkpoints are intact,
    # so we relaunch from the latest one instead of stranding it FAILED.
    _AUTO_RESUME_ERROR_MARKERS = (
        "cuda error: unknown error",        # cudaErrorUnknown (post-TDR context death)
        "cudaerrorunknown",
        # cudaErrorIllegalAddress — the other way post-TDR context death
        # surfaces (which one you get depends on how the RC reset lands).
        # A deterministic in-kernel OOB would also match, but the stall
        # guard below stops that after 2 no-progress resumes.
        "an illegal memory access",
        "cudaerrorillegaladdress",
        "the launch timed out",             # cudaErrorLaunchTimeout (classic TDR)
        "unspecified launch failure",       # cudaErrorLaunchFailure
        "gpurcreset",                       # NVIDIA Robust-Channel reset
    )
    # Give up after this many consecutive resumes that made NO forward progress
    # (crash at the same checkpoint) — that smells deterministic, not transient.
    _AUTO_RESUME_MAX_STALL = 2
    # Absolute backstop per job per backend session against a slow crash-loop.
    _AUTO_RESUME_MAX_TOTAL = 20
    # Let the driver/GPU settle after a reset before relaunching.
    _AUTO_RESUME_COOLDOWN_S = 45.0

    # ── Adaptive rebuild relaunches ──────────────────────────────────────
    # Backend-side backstop on how many times ONE job may be relaunched for a
    # rebuild in a single backend session. Deliberately above the controller's
    # own per-run cap, so it never binds a healthy run — it exists for the case
    # where the trainer's counter is NOT consulted at all: if the log rotation
    # in _reset_job_log_state ever fails (Windows refuses the rename while the
    # file is open), the next tailer re-reads this run's OWN rebuild_request +
    # exit(0) and relaunches forever without the trainer emitting anything.
    # Two independent caps for the same failure class as auto-resume above.
    _MAX_REBUILD_RESTARTS = 8

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        # Auto-resume bookkeeping keyed by job_id: {"total", "stall", "from_step"}.
        self._auto_resume_state: dict[str, dict[str, Any]] = {}
        # Adaptive-targeting rebuild handoffs announced but not yet acted on,
        # keyed by job_id (the trainer's ``rebuild_request`` adapt event). The
        # trainer's rebuild exit is an ORDINARY exit(0), so this entry is the
        # only thing that tells a rebuild apart from a genuine completion.
        # It must never survive a run and hijack the next one, so EVERY path
        # that ends a run pops it: the exit handler unconditionally, plus the
        # ones that end a run without an exit line ever arriving — the PID
        # watchdog's finalize, the phantom reconcile, stop_job, restart_job and
        # delete_job. Keep this list exhaustive: a pop site missing from it
        # reads as deliberate the next time someone audits the map.
        self._pending_rebuilds: dict[str, dict[str, Any]] = {}
        # LANE-157: the Popen handle start_training returned, per job. The pid
        # watchdog polls it for the worker's exit code; every path that sets
        # ``job.pid = None`` releases it. (A kept handle holds no resources the
        # OS has not already torn down once the child exits.)
        self._processes: dict[str, Any] = {}
        # Rebuild relaunches performed this session, keyed by job_id. Budget
        # for _MAX_REBUILD_RESTARTS; cleared wherever a job legitimately starts
        # a fresh session (delete, clean completion, restart-fresh) exactly like
        # _auto_resume_state.
        self._rebuild_restarts: dict[str, int] = {}
        # Reference to the main event loop for scheduling async broadcasts from threads
        self._loop: asyncio.AbstractEventLoop | None = None
        # Jobs needing post-startup recovery (re-launch paused, re-attach alive)
        self._recovery_jobs: list[dict] = []
        # Active log tailers keyed by job_id
        self._tailers: dict[str, LogTailer] = {}
        # Storage cleanup: run-folder keys a cleanup holds (no launch may start
        # on them), and keys a launch is being admitted on (no cleanup may
        # hold them). Both change only under self._lock, so a launch and a
        # cleanup on one folder are one decision, never two that interleave.
        self._cleanup_holds: set[str] = set()
        self._launching: Counter[str] = Counter()
        self._admitted_jobs: Counter[str] = Counter()  # job ids being launched: no config edit
        # job id → (thread ident, depth): the one thread launching that job
        # (the queue's pick included). A launch held is the GPU taken.
        self._launch_owners: dict[str, tuple[int, int]] = {}
        # Notified as a job's launch ends, for a launch that waits its turn.
        self._launch_released = threading.Condition(self._lock)
        # The queue passed over a held launch: its release runs the queue again.
        self._queue_deferred: bool = False
        # FAILED jobs whose auto-resume met a cleanup hold: retried once as a hold ends.
        self._deferred_auto_resume: set[str] = set()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Store the main event loop for cross-thread broadcasts."""
        self._loop = loop

    def load_from_db(self) -> None:
        """Hydrate the in-memory job registry from the SQLite job_history table.

        Called once at startup so previously-created jobs survive backend
        restarts.  Jobs that were ``running`` or ``paused`` at shutdown are
        demoted to ``stopped`` because the training subprocess is no longer
        alive.

        Two passes: ``list_by_statuses`` fetches EVERY pending/running/paused
        row unbounded first, then ``list_recent(limit=200)`` tops up with
        recent terminal rows (skipping ids already hydrated). Active rows
        must never depend on the recency window — a pending job older than
        the 200 most-recent records would otherwise never load into
        ``_jobs``: invisible to the queue, the UI, and ``advance_queue``,
        permanently stranded until someone notices and manually intervenes.
        """
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository

            repo = JobHistoryRepository()
            active_rows = repo.list_by_statuses(["pending", "running", "paused"])
            recent_rows = repo.list_recent(limit=200, include_active=True)

            loaded = 0
            hydrated_ids: set[str] = set()
            with self._lock:
                for row in active_rows:
                    if self._hydrate_row(row, repo):
                        loaded += 1
                    hydrated_ids.add(row["id"])

                for row in recent_rows:
                    if row["id"] in hydrated_ids:
                        continue  # already hydrated by the active-status pass
                    if self._hydrate_row(row, repo):
                        loaded += 1
                    hydrated_ids.add(row["id"])

            logger.info("jobs_loaded_from_db", count=loaded)
        except Exception as e:
            logger.warning("jobs_load_from_db_failed", error=str(e))

    def _hydrate_row(self, row: dict, repo: Any) -> bool:
        """Build one ``Job`` from a persisted row and register it in ``_jobs``.

        Shared by both passes of :meth:`load_from_db` (the active-status
        hydration and the recency top-up). Must be called with ``self._lock``
        already held. Returns ``False`` (no-op) if the id is already
        registered — either a live in-memory job predating this call, or a
        row already hydrated by the other pass.
        """
        if row["id"] in self._jobs:
            return False  # Don't overwrite live jobs

        status_str = row.get("status", "pending")
        stored_pid = row.get("pid")
        # A row still running or paused is mid-attempt: a finish time it holds
        # is an earlier attempt's, never this one's.
        finished_at = None if status_str in ("running", "paused") else row.get("finished_at")

        # For running/paused jobs, check if OUR trainer subprocess survived.
        # Identity-match (not bare pid_exists) so a reused PID — or an
        # unrelated orphan — can't masquerade as a live trainer and keep the
        # job RUNNING, wedging the queue.
        if status_str in ("running", "paused"):
            if self._is_trainer_process(stored_pid, row["id"]):
                # Process survived the restart — keep status
                logger.info(
                    "job_process_still_alive",
                    job_id=row["id"],
                    pid=stored_pid,
                    status=status_str,
                )
                # Store for post-load re-attachment of LogTailer + watchdog
                self._recovery_jobs.append({
                    "id": row["id"],
                    "status": status_str,
                    "pid": stored_pid,
                })
            else:
                # Process is dead
                if status_str == "paused":
                    # Paused jobs should be re-launched and re-paused
                    logger.info(
                        "paused_job_process_dead_will_relaunch",
                        job_id=row["id"],
                        pid=stored_pid,
                    )
                    self._recovery_jobs.append({
                        "id": row["id"],
                        "status": "relaunch_paused",
                    })
                    status_str = "pending"  # Load as pending, will re-launch later
                else:
                    # Running job whose process died → stopped
                    status_str = "stopped"
                    try:
                        repo.update_status(
                            row["id"], status="stopped", error="Interrupted by system restart", finished_at=None,
                        )
                    except Exception as e:
                        logger.warning("failed_to_update_interrupted_job_status", error=str(e))

        # Resolve plugin_id: DB stores definition_id which may be the HF
        # model path (legacy) or 'standard' (correct).
        raw_def_id = row.get("definition_id", "")
        resolved_plugin_id = raw_def_id if raw_def_id in ("standard",) else "standard"

        self._jobs[row["id"]] = Job(
            id=row["id"],
            plugin_id=resolved_plugin_id,
            config=row.get("config") or {},
            status=JobStatus(status_str),
            created_at=row.get("created_at", 0),
            started_at=row.get("started_at"),
            finished_at=finished_at,
            error=row.get("error"),
            pid=stored_pid,
            priority=row.get("priority") or 0,
        )
        return True

    def recover_jobs(self) -> None:
        """Post-startup recovery for jobs whose state needs action.

        Must be called AFTER ``load_from_db()`` and ``set_loop()`` so that
        the event loop and plugin manager are ready.

        Handles:
        - ``relaunch_paused``: Process died while paused → re-launch then
          immediately write a pause signal file so the trainer pauses
          after loading the latest checkpoint.
        - ``running`` / ``paused`` with live PID: Process survived — re-attach
          a LogTailer so we resume streaming and start a PID watchdog.
        """
        from app.engine.components.signal_manager import TrainingSignalManager

        for entry in self._recovery_jobs:
            job_id = entry["id"]
            job = self.get_job(job_id)
            if not job:
                continue

            if entry["status"] == "relaunch_paused":
                try:
                    # Write pause signal BEFORE launching so the trainer
                    # sees it on first check after startup.
                    output_dir = self._get_job_output_dir(job)
                    TrainingSignalManager.send_signal(output_dir, "pause")

                    logger.info("relaunching_paused_job", job_id=job_id)
                    # Keep the pause signal we just wrote — don't let start_job
                    # clear it, that's how the trainer knows to pause after
                    # loading the latest checkpoint. preflight=False: a resumed
                    # run is already cached, and recovery may run on the event
                    # loop where a blocking pre-fetch download would be unsafe.
                    self.start_job(
                        job_id, clear_stale_signal=False, preflight=False,
                    )

                    # After start_job the status is RUNNING; set it to PAUSED
                    # because the trainer will block on the pause signal.
                    with self._lock:
                        job.status = JobStatus.PAUSED
                        job.paused_at = time.time()
                    self._persist_status(job_id, "paused")

                    if self._loop:
                        asyncio.run_coroutine_threadsafe(
                            event_manager.broadcast("job_update", job.model_dump()),
                            self._loop,
                        )
                except Exception as e:
                    logger.error("relaunch_paused_job_failed", job_id=job_id, error=str(e))
                    with self._lock:
                        job.status = JobStatus.STOPPED
                        job.error = f"Failed to re-launch after restart: {e}"
                    self._persist_status(job_id, "stopped", error=job.error)

            elif entry["status"] in ("running", "paused"):
                # Process alive — re-attach LogTailer + PID watchdog
                pid = entry.get("pid")
                output_dir = self._get_job_output_dir(job)
                log_path = os.path.join(output_dir, LOG_FILENAME)

                logger.info(
                    "reattaching_orphaned_job",
                    job_id=job_id,
                    status=entry["status"],
                    pid=pid,
                    log_path=log_path,
                )

                # Re-attach LogTailer (resumes from saved offset)
                tailer = LogTailer(job_id, log_path, self._dispatch_log_entry)
                tailer.start()
                self._tailers[job_id] = tailer

                # Start PID watchdog
                self._start_pid_watchdog(job_id, pid)

        self._recovery_jobs.clear()

    def _require_available_definition(self, definition_id: str | None) -> None:
        """Refuse a job against a definition gated by ``unavailable_reason``.

        Belt and braces for the user-facing enumeration gate (ECOSYSTEM §6): a
        definition hidden from the picker is still reachable over HTTP, and a
        hidden-but-reachable endpoint is how this defect comes back. Raises
        ``ValueError`` (the training routes map that to HTTP 400) carrying the
        definition's own stated reason, so the answer is honest rather than a
        bare 404.

        Runs at BOTH ends of the job lifecycle deliberately. ``create_job``
        stops the queue entry ever existing; ``start_job`` is the seam every
        launch path funnels through — the API route, ``advance_queue``'s
        auto-start, ``restart_job``, ``resume_from_checkpoint`` and crash
        recovery — and the one that triggers the multi-hundred-GB preflight
        download, so a row already in the DB from before the gate cannot spend
        a night fetching weights it will then refuse to train on.

        Unknown ids pass: existence is not this guard's question (see
        ``ModelRegistry.is_definition_available``), and a registry that has not
        finished initializing must not turn every job into a refusal.
        """
        if not definition_id:
            return
        try:
            from app.engine.models.registry import registry

            reason = registry.unavailable_reason(definition_id)
        except Exception as e:  # registry not ready — fail open, same as above
            logger.warning(
                "availability_gate_lookup_failed",
                definition_id=definition_id,
                error=str(e),
            )
            return
        if reason:
            logger.info(
                "job_refused_unavailable_definition",
                definition_id=definition_id,
                reason=reason,
            )
            raise ValueError(f"'{definition_id}' cannot be trained: {reason}")

    def _apply_video_contract(
        self, config: dict[str, Any], definition_id: str | None
    ) -> None:
        """Derive model-owned video settings into ``config`` and hard-reject
        illegal video settings (audio on a non-audio model, i2v on a t2v-only
        model, a frame count that breaks the model's Nn+1 rule, …).

        This is the single server-side choke point: the route passes the client
        config through untouched, so the contract must be enforced here. Raises
        ``ValueError`` on an invalid config (the training routes map that to
        HTTP 400). Notably injects ``frame_rule`` so temporal bucketing engages.
        """
        if not definition_id:
            return
        try:
            from app.engine.models.registry import registry

            definition = registry.get_definition(definition_id)
        except Exception as e:  # registry not ready / unknown id — don't block
            logger.warning(
                "video_contract_lookup_failed",
                definition_id=definition_id,
                error=str(e),
            )
            return
        if definition is None:
            return

        from app.engine.core.video_contract import apply_video_contract

        apply_video_contract(definition, config)

    def _apply_capability_allowlist(
        self,
        config: dict[str, Any],
        definition_id: str | None,
        *,
        stored_job_id: str | None = None,
    ) -> list[str]:
        """Silently drop top-level config keys the target family's descriptor
        gates OFF (the same ``field_visibility`` source the Training UI reads to
        strip unsupported fields before submit).

        Runs at the SAME choke points as :meth:`_apply_video_contract`, but
        AFTER it: the video contract deliberately HARD-rejects illegal video /
        audio / expert settings (``train_audio`` on a non-audio model, etc.), so
        it must see the raw config first — this sweep then removes the remaining
        capability-gated keys. Unlike the contract this NEVER rejects: it
        silent-drops (preserving template-import permissiveness and old DB rows)
        and logs one INFO line naming the family + dropped keys. Unknown / vendor
        keys and exempt runtime keys are left untouched. Fails open (a lookup /
        resolve error skips the sweep rather than blocking the job).

        Also runs at :meth:`start_job` on the STORED config (``stored_job_id``
        set): a row saved before a key became gated still carries it, and the
        trainer would receive it (LANE-168: ``min_snr_gamma`` went SDXL-only,
        so a stale row made the savers claim a weighting never applied). That
        drop is logged once as a WARNING naming the job — the stored record is
        being rewritten — instead of the create/update INFO line.

        Returns the dropped keys (empty when nothing was dropped or the sweep
        was skipped).
        """
        if not definition_id:
            return []
        try:
            from app.engine.models.registry import registry

            definition = registry.get_definition(definition_id)
        except Exception as e:  # registry not ready / unknown id — don't block
            logger.warning(
                "capability_allowlist_lookup_failed",
                definition_id=definition_id,
                error=str(e),
            )
            return []
        if definition is None:
            return []

        from app.engine.core.config_allowlist import apply_capability_allowlist

        try:
            dropped = apply_capability_allowlist(config, definition)
        except Exception as e:  # never let the sweep block a job
            logger.warning(
                "capability_allowlist_failed",
                definition_id=definition_id,
                error=str(e),
            )
            return []
        dropped = list(dropped or [])
        if dropped and stored_job_id is not None:
            logger.warning(
                "stored_config_capability_filtered",
                job_id=stored_job_id,
                definition_id=definition_id,
                dropped=dropped,
            )
        elif dropped:
            logger.info(
                "capability_allowlist_dropped",
                definition_id=definition_id,
                dropped=dropped,
            )
        return dropped

    def create_job(self, plugin_id: str, config: dict[str, Any]) -> Job:
        """Create a new pending job and register it."""
        _check_naming_fields(config)
        # Availability gate FIRST: refuse before any contract derivation, DB row
        # or broadcast, so a gated definition leaves no trace behind.
        self._require_available_definition(config.get("definition_id") or plugin_id)
        self._apply_video_contract(config, config.get("definition_id") or plugin_id)
        self._apply_capability_allowlist(
            config, config.get("definition_id") or plugin_id
        )
        job = Job.create(plugin_id, config)
        job.config["job_id"] = job.id
        with self._lock:
            self._refuse_held(job.config)
            self._jobs[job.id] = job

        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository
            repo = JobHistoryRepository()
            
            payload = {
                "id": job.id,
                "project_id": config.get("project_id"),
                "lora_name": config.get("lora_name", ""),
                "definition_id": config.get("definition_id") or plugin_id,
                "status": "pending",
                "config": job.config,
                "created_at": job.created_at,
                "priority": job.priority,
            }
            
            datasets = config.get("datasets", [])
            if datasets:
                payload["datasets_config"] = [
                    {
                        "dataset_name": ds.get("dataset_name", ""),
                        "dataset_id": ds.get("dataset_id"),
                        "num_repeats": ds.get("num_repeats", 1),
                        "masking_enabled": ds.get("masking_enabled", False),
                        "caption_dropout": float(ds.get("caption_dropout_rate", 0)),
                    }
                    for ds in datasets
                ]
            repo.create(payload)
        except Exception as e:
            logger.warning("jobs_create_db_failed", error=str(e))

        loop = self._loop
        if loop is not None:
            from app.core.events import emit_entity_change
            asyncio.run_coroutine_threadsafe(
                emit_entity_change(
                    event_manager.broadcast,
                    entity="job",
                    op="created",
                    id=job.id,
                    payload=job.model_dump(),
                ),
                loop,
            )

        return job

    def list_jobs(self) -> list[Job]:
        """Return all jobs sorted by creation time (newest first)."""
        with self._lock:
            return sorted(list(self._jobs.values()), key=lambda x: x.created_at, reverse=True)

    def reorder_pending(self, job_id: str, direction: str) -> None:
        """Move a pending job up/down in the run queue.

        Reassigns the ``priority`` of all pending jobs to reflect the new order
        (lower priority = runs sooner) and persists it, so the arrangement
        survives a backend restart (priority is the primary run-order key;
        ``created_at`` is only the FIFO tiebreaker). Edge moves are no-ops.
        """
        if direction not in ("up", "down"):
            raise ValueError(f"Invalid direction: {direction}")
        new_priorities: list[tuple[str, int]] = []
        with self._lock:
            pending = sorted(
                (j for j in self._jobs.values() if j.status == JobStatus.PENDING),
                key=lambda j: (j.priority, j.created_at),
            )
            idx = next((i for i, j in enumerate(pending) if j.id == job_id), -1)
            if idx == -1:
                raise ValueError("Pending job not found")
            swap = idx - 1 if direction == "up" else idx + 1
            if swap < 0 or swap >= len(pending):
                return  # already at an edge
            pending[idx], pending[swap] = pending[swap], pending[idx]
            for order, j in enumerate(pending):
                j.priority = order
                new_priorities.append((j.id, order))

        # Persist outside the lock (disk I/O) so the manual order survives a
        # restart instead of reverting to FIFO-by-created_at.
        for jid, priority in new_priorities:
            self._persist_priority(jid, priority)

    def get_job(self, job_id: str) -> Job | None:
        """Look up a job by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    # States whose config may be edited: pending (the edit changes what the job
    # will run) or any terminal state (edits the historical record). Running and
    # paused jobs are locked — their config is in flight.
    _CONFIG_EDITABLE_STATES = {"pending", "completed", "failed", "stopped"}

    def update_job_config(self, job_id: str, new_config: dict[str, Any]) -> dict[str, Any]:
        """Edit a job's stored training config.

        For a pending job the in-memory copy is updated too, so the upcoming
        run (``start_job`` reads ``job.config``) uses the edited values. Running
        and paused jobs are rejected. Returns the refreshed DB row.
        """
        from app.core.db.repositories.job_repo import JobHistoryRepository
        repo = JobHistoryRepository()

        job = self.get_job(job_id)
        if job is not None:
            status = job.status.value if hasattr(job.status, "value") else str(job.status)
        else:
            row = repo.get_by_id(job_id)
            if not row:
                raise ValueError("Job not found")
            status = str(row.get("status"))

        if status not in self._CONFIG_EDITABLE_STATES:
            raise ValueError(f"Cannot edit the config of a {status} job")

        _check_naming_fields(new_config)
        trainer = self._surviving_trainer_reason(job_id)
        if trainer:
            raise ValueError(f"Cannot edit the config while {trainer}")
        # Keep the self-reference the rest of the pipeline relies on.
        new_config = dict(new_config)
        new_config["job_id"] = job_id

        # Re-validate + re-derive video settings on edit (same contract as create).
        self._apply_video_contract(new_config, new_config.get("definition_id"))
        self._apply_capability_allowlist(new_config, new_config.get("definition_id"))

        with self._lock:
            # One decision with ``hold_run_folder`` and ``_admit_run_folder``:
            # never move a job onto a folder being cleaned, nor edit one starting.
            if self._admitted_jobs.get(job_id):
                raise ValueError("the job is starting")
            self._refuse_held(new_config)
            # Until the row is written, the edit counts as a launch on the
            # folders it names: a hold reading the rows meanwhile would miss it.
            keys = Counter(self._folder_keys(new_config))
            self._launching += keys
            if job is not None:
                job.config = new_config
        try:
            repo.update_config(job_id, new_config)
        finally:
            with self._lock:
                self._launching -= keys

        loop = self._loop
        if loop is not None:
            from app.core.events import emit_entity_change
            asyncio.run_coroutine_threadsafe(
                emit_entity_change(
                    event_manager.broadcast,
                    entity="job",
                    op="updated",
                    id=job_id,
                ),
                loop,
            )

        return repo.get_by_id(job_id) or {}

    # ── DB persistence helpers ───────────────────────────────────────

    def _persist_status(self, job_id: str, status: str, **kwargs) -> None:
        """Sync a status change to the database (fire-and-forget)."""
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository
            JobHistoryRepository().update_status(job_id, status=status, **kwargs)
        except Exception as e:
            logger.warning("persist_status_failed", job_id=job_id, error=str(e))

    def _persist_priority(self, job_id: str, priority: int) -> None:
        """Sync a pending job's run-queue priority to the database."""
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository
            JobHistoryRepository().set_priority(job_id, priority)
        except Exception as e:
            logger.warning("persist_priority_failed", job_id=job_id, error=str(e))

    def _persist_config(self, job_id: str, config: dict[str, Any]) -> None:
        """Sync an edited config to the database (fire-and-forget)."""
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository
            JobHistoryRepository().update_config(job_id, config)
        except Exception as e:
            logger.warning("persist_config_failed", job_id=job_id, error=str(e))

    def _persist_delete(self, job_id: str) -> None:
        """Remove a job record from the database."""
        try:
            from app.core.db.repositories.job_repo import JobHistoryRepository
            JobHistoryRepository().delete(job_id)
        except Exception as e:
            logger.warning("persist_delete_failed", job_id=job_id, error=str(e))

    @staticmethod
    def _is_pid_alive(pid: int | None) -> bool:
        """Check if a process with the given PID is still running."""
        if pid is None or pid <= 0:
            return False
        try:
            import psutil
            return psutil.pid_exists(pid)
        except Exception:
            return False

    @staticmethod
    def _is_trainer_process(pid: int | None, job_id: str) -> bool | None:
        """True iff *pid* is a live process that is THIS job's trainer subprocess;
        None when that can't be told (psutil refused or failed to inspect it).
        False only when confirmed: no pid, the process gone, or another one.

        Stronger than a bare ``pid_exists``: the trainer is launched as
        ``run_trainer.py --config '{… "job_id": <id> …}'`` (see
        ``StandardPlugin.start_training``), so both ``run_trainer`` and the job
        id appear verbatim in its cmdline. Matching on them defeats PID reuse —
        a recycled PID now running an unrelated process won't carry our markers,
        so a dead trainer can't be mistaken for a live one and wedge the
        single-GPU queue across a restart.
        """
        if not pid or pid <= 0:
            return False
        try:
            import psutil
        except Exception:
            return None
        try:
            cmdline = " ".join(psutil.Process(int(pid)).cmdline())
        except psutil.NoSuchProcess:
            return False
        except Exception:
            return None   # AccessDenied and the like: alive or not, unknown
        return TRAINER_SCRIPT in cmdline and job_id in cmdline

    @staticmethod
    def _handle_running(process: Any) -> bool:
        """Whether a kept trainer handle may still run: ``poll()`` says so or fails."""
        if process is None:
            return False
        try:
            return process.poll() is None
        except Exception:
            return True

    def _gpu_occupant(self, job_id: str | None) -> str | None:
        """The job other than ``job_id`` that holds the GPU, else None.

        The one occupancy rule, read under ``self._lock`` by every launch:
        a job holds the GPU while its launch is held (``_launch_owners``, the
        queue's pick included), while it is RUNNING or PAUSED, and while it
        keeps a trainer handle whose end is not confirmed.
        """
        for other in self._launch_owners:
            if other != job_id:
                return other
        for job in self._jobs.values():
            if job.id != job_id and job.status in (JobStatus.RUNNING, JobStatus.PAUSED):
                return job.id
        for other, process in self._processes.items():
            if other != job_id and self._handle_running(process):
                return other
        return None

    def _reap_failed_spawn(self, job_id: str, process: Any) -> bool:
        """Kill the trainer tree a failed launch spawned; True once it is confirmed gone.

        Confirmed means the launcher's handle has exited and no pid of the
        tree is left. A kill or an inspection that fails is never taken as
        the tree gone.
        """
        pid = getattr(process, "pid", None)
        if pid is None:
            return True   # nothing was spawned that could hold the GPU
        try:
            import psutil

            targeted = self._terminate_process_tree(pid)
            gone = process.poll() is not None and not any(psutil.pid_exists(p) for p in targeted)
        except Exception as e:
            logger.error("failed_launch_reap_error", job_id=job_id, pid=pid, error=str(e))
            return False
        if not gone:
            logger.error("failed_launch_trainer_not_confirmed_gone", job_id=job_id, pid=pid)
        return gone

    @staticmethod
    def _terminate_process_tree(pid: int | None, timeout: float = 8.0) -> list[int]:
        """Kill a trainer launcher PID **and all its descendants**.

        On Windows the venv ``python.exe`` is a redirector that re-launches the
        base interpreter as a CHILD — and that child is the process that holds
        the CUDA context. Killing only the launcher (the old
        ``os.kill(job.pid, …)``) orphaned the worker, which kept tens of GB of
        VRAM and even kept training/sampling: the "zombie from a cancelled
        session". Enumerating + terminating the whole tree frees the GPU for
        real. Best-effort — already-dead PIDs are skipped.

        Returns the PIDs it asked to terminate (for logging).
        """
        if not pid or pid <= 0:
            return []
        try:
            import psutil
        except Exception:
            # No psutil → at least take out the launcher itself.
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            return [pid]
        try:
            parent = psutil.Process(pid)
        except Exception:
            return []
        try:
            procs = parent.children(recursive=True)
        except Exception:
            procs = []
        procs.append(parent)
        targeted = [p.pid for p in procs]
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        try:
            _, alive = psutil.wait_procs(procs, timeout=timeout)
        except Exception:
            alive = []
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
        return targeted

    @classmethod
    def _resolve_worker_pid(cls, pid: int | None, job_id: str) -> int | None:
        """Resolve the trainer WORKER pid to monitor.

        The launcher (``job.pid``) redirects to a base-interpreter child on
        Windows; that child is the process actually doing the work / holding the
        GPU. Return the deepest descendant whose cmdline is THIS job's trainer,
        or ``pid`` itself when there is no such child (POSIX / single-process).
        """
        if not pid or pid <= 0:
            return pid
        try:
            import psutil
            proc = psutil.Process(pid)
            workers = [
                c.pid
                for c in proc.children(recursive=True)
                if cls._is_trainer_process(c.pid, job_id)
            ]
            return workers[-1] if workers else pid
        except Exception:
            return pid

    def _trainer_tree_dead(
        self, launcher_pid: int | None, worker_pid: int | None
    ) -> bool:
        """True when a job's process tree is effectively dead.

        Dead if the launcher is gone, OR a distinct worker we were tracking has
        died while the launcher lingers — the redirector launcher can outlive a
        hard-killed worker, which used to leave the queue card stuck on
        "running" forever (the stale-UI report).
        """
        if not self._is_pid_alive(launcher_pid):
            return True
        if (
            worker_pid
            and worker_pid != launcher_pid
            and not self._is_pid_alive(worker_pid)
        ):
            return True
        return False

    def delete_job(
        self, job_id: str, force: bool = False, delete_files: bool = False
    ) -> dict[str, object]:
        """Remove a job from the registry and the database. Broadcasts entity.changed.

        ``delete_files`` additionally removes the run's output folder — the
        LoRA files, checkpoint folders, samples and logs. It defaults to False,
        and that default is the contract: for its whole life this method removed
        only the record while the confirm dialog told users their files were
        "permanently removed from disk". DECISION-29 answered (c): the caller
        chooses, and whichever it chooses is what actually happens.

        Returns ``{"files_deleted": bool, "files_error": str | None}`` so the
        caller can tell the user the truth. ``files_deleted`` is only True when
        the folder is verifiably gone.

        A RUNNING/PAUSED job has a live trainer subprocess holding VRAM.
        Deleting its registry entry without stopping it first would orphan a
        GPU-zombie trainer that the single-GPU guard (``_claim_next_pending``)
        can no longer see — auto-queue would then launch a second trainer on
        top of it. Refuses with :class:`JobConflictError` unless
        ``force=True``, which kills the process tree first (the same kill
        :meth:`stop_job` performs) before removing the job.
        """
        job = self.get_job(job_id)
        freed_gpu = False
        if job and job.status in (JobStatus.RUNNING, JobStatus.PAUSED):
            if not force:
                raise JobConflictError(
                    f"Job {job_id} is {job.status.value}; stop it first or pass force=true"
                )
            if job.pid:
                killed = self._terminate_process_tree(job.pid)
                logger.info(
                    "delete_job_force_killed_tree",
                    job_id=job_id,
                    root_pid=job.pid,
                    killed_pids=killed,
                )
            freed_gpu = True

        self._auto_resume_state.pop(job_id, None)
        self._rebuild_restarts.pop(job_id, None)
        self._pending_rebuilds.pop(job_id, None)
        self._processes.pop(job_id, None)  # LANE-157: the kept Popen handle
        self._stop_tailer(job_id)
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
        self._persist_delete(job_id)

        loop = self._loop
        if loop is not None:
            from app.core.events import emit_entity_change
            asyncio.run_coroutine_threadsafe(
                emit_entity_change(
                    event_manager.broadcast,
                    entity="job",
                    op="deleted",
                    id=job_id,
                ),
                loop,
            )

        # The GPU is now free (a force-delete just killed the trainer that
        # was holding it) — advance the queue so the next pending job
        # auto-starts, matching stop_job's placement/reasoning
        # (job_manager.py's stop_job, a few hundred lines below). Without
        # this a force-delete strands every queued job in "pending" until a
        # manual Start, even with auto-queue enabled. (No-op when auto-queue
        # is off, another job is still active, or nothing is pending.)
        if freed_gpu:
            self.schedule_advance_queue()

        # Files LAST, and only now. Two orderings matter and neither is taste:
        # the trainer must already be dead, because a live process holds handles
        # on Windows and the tree would half-delete; and `job` was captured at
        # the top, before the record left the registry, because the output path
        # is derived from the job's CONFIG and cannot be resolved once it is
        # gone. Getting this backwards yields a delete that reports success and
        # leaves the folder — the exact defect this option exists to fix.
        files_deleted = False
        files_error: str | None = None
        if delete_files:
            if job is None:
                files_error = "no job record, so its output folder could not be located"
            else:
                try:
                    with self._admit_run_folder(job):
                        files_deleted, files_error = self._delete_job_output_dir(job)
                except ValueError as exc:
                    files_error = str(exc)
        return {"files_deleted": files_deleted, "files_error": files_error}

    # ── Log Tailer Dispatcher ────────────────────────────────────────

    def _dispatch_log_entry(self, job_id: str, entry: dict[str, Any]) -> None:
        """Route a parsed log entry from ``LogTailer`` to the appropriate handler.

        Called from the tailer's background thread for each JSON line
        read from ``job_log.jsonl``.
        """
        msg_type = entry.get("type", "")
        data = entry.get("data")
        timestamp = entry.get("t", time.time())

        job = self.get_job(job_id)
        if not job:
            return

        # Mirror trainer (side-process) messages into the MAIN server log so
        # they appear in the Server log viewer + its download and persist in
        # server.log. Independent of the broadcast loop below: even with no WS
        # clients, the file write still happens. Noise types (step/status) are
        # filtered out by _trainer_msg_for_server_log.
        mirror = _trainer_msg_for_server_log(msg_type, data)
        if mirror:
            level, text = mirror
            getattr(logger, level)(
                "trainer_message", job_id=job_id, source="lora-worker", msg=text,
            )

        loop = self._loop
        if not loop:
            return

        if msg_type == "log":
            with self._lock:
                job.logs.append(str(data))
                if len(job.logs) > 1000:
                    job.logs.pop(0)
            # Reflect a trainer-side signal pause/resume in the live job status.
            # The trainer pauses itself whenever it reads a pause signal — which
            # may NOT have come from an explicit pause_job() (e.g. a leftover
            # signal). Without this, the job would sit as RUNNING/"Training"
            # with no GPU load and the user would have no way to resume it.
            self._reconcile_signal_pause(job_id, str(data))
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_log", {
                    "job_id": job_id,
                    "message": str(data),
                    "timestamp": timestamp,
                }),
                loop,
            )

        elif msg_type == "status":
            with self._lock:
                job.status_label = str(data)
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                loop,
            )

        elif msg_type == "step":
            # Forward step metrics to WebSocket for real-time chart updates
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_log", {
                    "job_id": job_id,
                    "message": _json.dumps(data) if isinstance(data, dict) else str(data),
                    "timestamp": timestamp,
                }),
                loop,
            )

        elif msg_type == "adapt":
            # Adaptive layer targeting (spec §6). Wrapped under an "adapt" key
            # so the Jobs screen can tell these apart from the plain step
            # metrics that share the job_log channel. Mirrored into job.logs
            # as well as broadcast: a client that reconnects mid-run rebuilds
            # its event list from the buffer, and would otherwise show an
            # empty timeline for a run that has already narrowed.
            if not isinstance(data, dict):
                # Never drop one silently: a malformed payload here can only
                # mean the trainer's event contract changed, and one of these
                # carries the rebuild handoff.
                logger.warning(
                    "adapt_entry_malformed", job_id=job_id,
                    data_type=type(data).__name__,
                )
            else:
                message = _json.dumps({"adapt": data})
                with self._lock:
                    job.logs.append(message)
                    if len(job.logs) > 1000:
                        job.logs.pop(0)
                    if data.get("kind") == "rebuild_request":
                        # Record BEFORE the trainer's exit line arrives: the
                        # exit is a normal exit(0) and carries no marker of
                        # its own (see _handle_exit_message).
                        self._pending_rebuilds[job_id] = data
                asyncio.run_coroutine_threadsafe(
                    event_manager.broadcast("job_log", {
                        "job_id": job_id,
                        "message": message,
                        "timestamp": timestamp,
                    }),
                    loop,
                )

        elif msg_type == "warning":
            with self._lock:
                job.warnings.append(str(data))
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_warning", {
                    "job_id": job_id,
                    "message": str(data),
                    "timestamp": timestamp,
                }),
                loop,
            )

        elif msg_type == "cache_ready":
            self._handle_cache_ready(data, loop)

        # (pause/resume reconciliation handled inside the "log" branch above)

        elif msg_type == "exit":
            self._handle_exit_message(job_id, data)

    def _reconcile_signal_pause(self, job_id: str, message: str) -> None:
        """Sync job status with trainer-side pause/resume signal log events.

        The trainer logs ``training_paused_by_signal`` when it blocks on a pause
        signal and ``training_resumed_by_signal`` when it continues. We mirror
        that into ``job.status`` so the live status is authoritative regardless
        of how the pause arose (explicit pause_job, crash-recovery, or a stale
        leftover signal) — and so the user can always Resume a paused run.

        Only flips between RUNNING and PAUSED; never overrides a terminal state
        (stopped/completed/failed) that may have raced in.
        """
        if "training_paused_by_signal" in message:
            target = JobStatus.PAUSED
        elif "training_resumed_by_signal" in message:
            target = JobStatus.RUNNING
        else:
            return

        job = self.get_job(job_id)
        if not job:
            return
        with self._lock:
            if job.status == target or job.status not in (JobStatus.RUNNING, JobStatus.PAUSED):
                return
            job.status = target
            job.paused_at = time.time() if target == JobStatus.PAUSED else None

        self._persist_status(job_id, "paused" if target == JobStatus.PAUSED else "running")
        loop = self._loop
        if loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                loop,
            )

    def _handle_cache_ready(self, ds_names: Any, loop: asyncio.AbstractEventLoop) -> None:
        """Mark datasets as cache-bearing after trainer reports readiness."""
        try:
            from app.core.dataset_manager import dataset_manager as dm
            if isinstance(ds_names, list):
                dm.set_loop(loop)
                dm.mark_cache_created(ds_names)
        except Exception as e:
            logger.warning("cache_ready_handle_error", error=str(e))

    def _handle_exit_message(self, job_id: str, data: Any) -> None:
        """Process an exit message from the trainer subprocess."""
        # Popped FIRST and unconditionally, before any early return: a rebuild
        # announcement that isn't consumed here (crash, vanished job) must not
        # linger and turn a LATER clean exit of the same job into a relaunch.
        pending = self._pending_rebuilds.pop(job_id, None)

        job = self.get_job(job_id)
        if not job:
            return

        code = data.get("code", 1) if isinstance(data, dict) else 1
        error = data.get("error") if isinstance(data, dict) else None
        # A soft stop: the trainer saved a resumable checkpoint and exited 0 on
        # purpose. The run is unfinished, so it ends STOPPED, as a hard stop does.
        soft_stopped = code == 0 and isinstance(data, dict) and data.get("stopped") is True

        # An adaptive rebuild: the trainer checkpointed, announced where, and
        # exited 0 through its NORMAL path — indistinguishable from a finished
        # run except for the pending entry. Relaunch instead of completing.
        # A non-zero exit means it crashed after announcing: that is an
        # ordinary failure and falls through to the normal path below. STOPPED
        # means the user intervened while the handoff was in flight — a
        # deliberate Stop must never be answered with a relaunch.
        if pending is not None and code == 0 and job.status != JobStatus.STOPPED:
            self._restart_for_rebuild(job_id, pending)
            return

        # Diagnostic: if the trainer reported exit but its PID or any
        # descendants are still alive, training work is still running
        # (e.g. orphaned DataLoader workers, async CUDA cleanup) and we
        # are about to remove the job from the active queue while the
        # GPU is still busy.  Log loudly so the next repro pinpoints the
        # leaking subsystem.
        pid = job.pid
        if pid:
            try:
                import psutil
                if psutil.pid_exists(pid):
                    proc = psutil.Process(pid)
                    children = proc.children(recursive=True)
                    if proc.is_running() or children:
                        logger.warning(
                            "exit_message_while_process_alive",
                            job_id=job_id,
                            pid=pid,
                            exit_code=code,
                            parent_running=proc.is_running(),
                            child_pids=[c.pid for c in children],
                        )
            except Exception:
                pass

        with self._lock:
            job.finished_at = time.time()
            job.pid = None
            self._processes.pop(job.id, None)
            if soft_stopped:
                job.status = JobStatus.STOPPED
            elif code == 0:
                job.status = JobStatus.COMPLETED
            elif job.status != JobStatus.STOPPED:
                job.status = JobStatus.FAILED
                job.error = error or f"Process exited with code {code}"

        if soft_stopped:
            final_status = "stopped"
        else:
            final_status = "completed" if code == 0 else (
                "stopped" if job.status == JobStatus.STOPPED else "failed"
            )
        kwargs: dict[str, Any] = {"finished_at": job.finished_at}
        if job.error:
            kwargs["error"] = job.error
        self._persist_status(job_id, final_status, **kwargs)

        self._stop_tailer(job_id)

        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

        # A run that ended on its own (completed or failed) frees the GPU —
        # advance the queue. A user hard-stop leaves status STOPPED here and is
        # intentionally skipped: stopping is a deliberate intervention.
        if job.status == JobStatus.COMPLETED:
            self._auto_resume_state.pop(job_id, None)  # success clears the budget
            self._rebuild_restarts.pop(job_id, None)   # …and the rebuild budget
            self.schedule_advance_queue()
        elif job.status == JobStatus.FAILED:
            # A transient GPU device fault (TDR/RC-reset) leaves valid
            # checkpoints — relaunch from the latest one instead of stranding
            # the run. Only advance the queue if we're NOT auto-resuming (the
            # resumed job reclaims the GPU after a short cooldown).
            if not self._maybe_auto_resume(job, job.error):
                self.schedule_advance_queue()

    # ── Auto-resume on transient GPU fault ───────────────────────────────

    @staticmethod
    def _auto_resume_enabled() -> bool:
        """Read the persisted ``jobs.auto_resume_on_gpu_fault`` preference.

        Defaults ON (including on read error): resuming a crashed run from its
        last checkpoint after a transient device fault is the safe recovery.
        """
        try:
            from app.core.settings_manager import get_settings_manager
            mod = get_settings_manager().get_module_settings("jobs")
            return bool(mod.get("auto_resume_on_gpu_fault", True))
        except Exception as e:
            logger.warning("auto_resume_setting_read_failed", error=str(e))
            return True

    def _is_gpu_fault_error(self, error: str | None) -> bool:
        """True when ``error`` looks like a transient, resume-worthy device
        fault. Deterministic failures (OOM, illegal access, shape/value errors)
        are deliberately excluded so we don't crash-loop on a real bug."""
        if not error:
            return False
        low = error.lower()
        if "out of memory" in low:  # will just OOM again — not transient
            return False
        return any(m in low for m in self._AUTO_RESUME_ERROR_MARKERS)

    def _latest_resumable_checkpoint(self, job: Job) -> tuple[str, int] | None:
        return self._select_resumable_checkpoint(job)[0]

    def _select_resumable_checkpoint(
        self, job: Job
    ) -> tuple[tuple[str, int] | None, list[tuple[str, str]]]:
        """Newest ``(dir_name, rank)`` under the run that VALIDATES as intact
        (manifest + zip central directories), or None. Newer folders that fail
        are skipped with a logged warning naming the folder and the reason.

        The selection restores ``.replaced-*`` backups, so it runs admitted on
        the run folder; while a storage cleanup holds it, nothing is selected.
        """
        # Lazy: the checkpoint module pulls torch, which the API process must
        # not pay for at import time.
        from app.engine.components.checkpoints import select_resumable_checkpoint

        try:
            with self._admit_run_folder(job):
                # The folder is read under the admission: one read before it
                # could name a folder the job's config has left since.
                try:
                    run_dir = self._get_job_output_dir(job)
                except Exception:
                    return None, []
                if not run_dir or not os.path.isdir(run_dir):
                    return None, []
                best, skipped = select_resumable_checkpoint(run_dir)
        except ValueError:
            # Tried again once when a cleanup hold ends (``hold_run_folder``).
            with self._lock:
                self._deferred_auto_resume.add(job.id)
            logger.warning("auto_resume_deferred_storage_cleanup", job_id=job.id)
            return None, []
        for folder, reason in skipped:
            logger.warning(
                "checkpoint_skipped_not_resumable",
                job_id=job.id, folder=folder, reason=reason,
            )
        return best, skipped

    def _maybe_auto_resume(self, job: Job, error: str | None) -> bool:
        """If a FAILED job died on a transient GPU fault and has a resumable
        checkpoint (within budget), schedule an auto-resume and return True so
        the caller skips the normal queue advance."""
        if not self._auto_resume_enabled():
            return False
        if not self._is_gpu_fault_error(error):
            return False
        with self._lock:
            self._deferred_auto_resume.discard(job.id)
        ckpt, skipped = self._select_resumable_checkpoint(job)
        if not ckpt and job.id in self._deferred_auto_resume:
            return False  # a cleanup holds the folder: tried again when it ends
        if not ckpt:
            logger.warning("auto_resume_no_checkpoint", job_id=job.id)
            if skipped:
                # Checkpoints exist but none is intact: the job must END with
                # the named reason, not a bare device-fault message (LANE-133).
                from app.engine.components.checkpoints import CheckpointUnreadable

                detail = "; ".join(f"{n}: {r}" for n, r in skipped)
                named = CheckpointUnreadable(f"no resumable checkpoint (skipped {detail})")
                logger.error(
                    "auto_resume_refused_no_intact_checkpoint",
                    job_id=job.id, error=str(named),
                )
                with self._lock:
                    job.error = f"{job.error or error or 'Training failed'}; auto-resume refused: {named}"
                self._persist_status(job.id, "failed", error=job.error)
            return False
        name, step = ckpt

        state = self._auto_resume_state.setdefault(
            job.id, {"total": 0, "stall": 0, "from_step": None}
        )
        prev = state["from_step"]
        # No new checkpoint since the last resume → this attempt made no progress.
        state["stall"] = state["stall"] + 1 if (prev is not None and step <= prev) else 0
        if state["stall"] >= self._AUTO_RESUME_MAX_STALL or \
                state["total"] >= self._AUTO_RESUME_MAX_TOTAL:
            logger.warning(
                "auto_resume_budget_exhausted", job_id=job.id,
                stall=state["stall"], total=state["total"], step=step,
            )
            return False

        state["total"] += 1
        state["from_step"] = step
        job.status_label = f"GPU fault — auto-resuming from {name} (try {state['total']})"
        logger.warning(
            "auto_resume_scheduled", job_id=job.id, checkpoint=name, step=step,
            attempt=state["total"], cooldown_s=self._AUTO_RESUME_COOLDOWN_S,
            error=(error or "")[:200],
        )
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()), self._loop,
            )
        self._schedule_auto_resume(job.id, name)
        return True

    def _schedule_auto_resume(self, job_id: str, checkpoint_dir: str) -> None:
        """Relaunch ``job_id`` from ``checkpoint_dir`` after a cooldown, on a
        daemon timer so the GPU/driver can settle after the reset. Cancels
        itself if the user intervenes (stop/delete/manual relaunch) meanwhile."""
        def _fire() -> None:
            try:
                job = self.get_job(job_id)
                if not job:
                    return
                # User (or another path) acted during the cooldown → stand down.
                if job.status in (
                    JobStatus.RUNNING, JobStatus.PENDING,
                    JobStatus.PAUSED, JobStatus.STOPPED,
                ):
                    logger.info(
                        "auto_resume_cancelled", job_id=job_id, status=str(job.status),
                    )
                    return
                logger.warning("auto_resume_firing", job_id=job_id, checkpoint=checkpoint_dir)
                self.resume_from_checkpoint(job_id, checkpoint_dir)
            except Exception as e:
                logger.error("auto_resume_failed", job_id=job_id, error=str(e))
                # Don't strand the queue if the resume itself blew up.
                try:
                    self.schedule_advance_queue()
                except Exception:
                    pass

        timer = threading.Timer(self._AUTO_RESUME_COOLDOWN_S, _fire)
        timer.daemon = True
        timer.start()

    # ── PID Watchdog ─────────────────────────────────────────────────

    def _start_pid_watchdog(self, job_id: str, pid: int) -> None:
        """Poll a PID periodically; finalize the job if the process dies.

        This is a safety net for cases where the trainer exits without
        writing an ``exit`` message to the log file (e.g. OOM kill, segfault).
        """

        def _watch() -> None:
            # ``pid`` is the launcher; the real worker is a child on Windows
            # (venv redirector). Track it so a hard-killed worker is detected
            # even when the launcher lingers — otherwise the queue card stuck on
            # "running" forever (the stale-UI report).
            worker_pid: int | None = None
            while True:
                time.sleep(5)
                if worker_pid is None or worker_pid == pid:
                    worker_pid = self._resolve_worker_pid(pid, job_id)
                # LANE-157: poll the kept handle FIRST, every cycle. On POSIX
                # psutil.pid_exists() counts an unreaped zombie as alive, so a
                # dead worker would never look dead; poll() reaps it and
                # yields the exit code. The lingering-launcher branch of
                # _trainer_tree_dead stays the second detector.
                kept = self._processes.get(job_id)
                handle_exited = kept is not None and kept.poll() is not None
                if not handle_exited and not self._trainer_tree_dead(
                    pid, worker_pid
                ):
                    continue
                job = self.get_job(job_id)
                if not job:
                    break
                if job.status in (JobStatus.RUNNING, JobStatus.PAUSED):
                    # Give the tailer a moment to process any final lines
                    time.sleep(2)
                    # Re-check: the exit message handler may have already updated
                    job = self.get_job(job_id)
                    if job and job.status in (JobStatus.RUNNING, JobStatus.PAUSED):
                        # LANE-157: the kept handle is the one producer of the
                        # exit code (RULE-21). It may be the redirector
                        # launcher's; a lingering launcher polls None.
                        proc = self._processes.pop(job_id, None)
                        rc = proc.poll() if proc is not None else None
                        logger.warning(
                            "pid_watchdog_process_died",
                            job_id=job_id,
                            launcher_pid=pid,
                            worker_pid=worker_pid,
                            returncode=rc,
                        )
                        # Reap any lingering launcher/worker remnant so VRAM frees.
                        self._terminate_process_tree(pid)
                        # A death with no exit line never reaches
                        # _handle_exit_message, so this is the only place that
                        # can retire a rebuild handoff the dead trainer had
                        # already announced. Left behind, it hijacks the next
                        # clean exit of this job (see _pending_rebuilds).
                        self._pending_rebuilds.pop(job_id, None)
                        with self._lock:
                            job.status = JobStatus.STOPPED
                            job.finished_at = time.time()
                            job.pid = None
                            job.error = (
                                "Process exited unexpectedly (exit code "
                                f"0x{rc & 0xFFFFFFFF:08X}, detected by watchdog)"
                                if rc is not None
                                else "Process exited unexpectedly (detected by watchdog)"
                            )
                        self._persist_status(
                            job_id, "stopped",
                            finished_at=job.finished_at,
                            error=job.error,
                        )
                        self._stop_tailer(job_id)
                        if self._loop:
                            asyncio.run_coroutine_threadsafe(
                                event_manager.broadcast("job_update", job.model_dump()),
                                self._loop,
                            )
                        # An unexpected death still frees the GPU — don't
                        # let one crashed run stall the whole overnight
                        # queue.
                        self.schedule_advance_queue()
                break

        thread = threading.Thread(
            target=_watch,
            daemon=True,
            name=f"pid_watchdog_{job_id[:8]}",
        )
        thread.start()

    # ── Tailer Management ────────────────────────────────────────────

    def _stop_tailer(self, job_id: str) -> None:
        """Stop and remove the LogTailer for a job (if active)."""
        tailer = self._tailers.pop(job_id, None)
        if tailer:
            tailer.stop()

    # ── Job Control ──────────────────────────────────────────────────

    def _preflight_download(self, job: Job) -> None:
        """Download the job's base model in-process before launching the trainer.

        Best-effort progress UX only — runs the model resolve through the
        WS-emitting ``_resolve_hf`` path so the top-bar download indicator
        updates (the detached trainer subprocess can't emit those events). The
        subprocess then loads from the warm HF cache. Called from ``start_job``
        on a worker thread (off the event loop), so the blocking download is
        safe and the WS emits schedule onto the captured loop.

        ``_resolve_hf`` routes online downloads through the HF stall guard
        (``hf_download_guard``), which retries a bounded number of times and
        then raises loudly on a genuine stall/failure — so an exception here
        is no longer necessarily transient. Failures are still swallowed for
        the LAUNCH decision: the pre-fetch must never block or fail a launch
        that the trainer could otherwise complete (the trainer re-resolves the
        model — through the same guard — and surfaces any real error through
        the job log). But we DO update the job's live status_label + broadcast
        on failure, so the UI never lingers on "Downloading base model…"
        after a preflight that actually failed — mirrors the broadcast
        pattern used for every other live status_label transition (e.g. the
        GPU-fault auto-resume label in ``_schedule_auto_resume``).
        """
        try:
            from app.engine.models.registry import registry
            from app.engine.utils.model_utils import ModelPathResolver

            definition_id = job.config.get("definition_id") or job.plugin_id
            definition = registry.get_definition(definition_id)
            if definition is None:
                return
            ModelPathResolver.ensure_definition_cached(definition)
        except Exception as e:
            logger.warning(
                "preflight_download_failed", job_id=job.id, error=str(e),
            )
            job.status_label = "Base model download failed — trainer will retry"
            if self._loop:
                asyncio.run_coroutine_threadsafe(
                    event_manager.broadcast("job_update", job.model_dump()),
                    self._loop,
                )

    def start_job(
        self, job_id: str, clear_stale_signal: bool = True, preflight: bool = True,
    ) -> None:
        """Launch the training subprocess for a job.

        Args:
            job_id: The job to launch.
            clear_stale_signal: When true (the default), remove any leftover
                ``signal.json`` from the job's output directory before
                launching. Output dirs are keyed by ``lora_name`` +
                ``definition_id``, so a new job can reuse a directory whose
                previous occupant left an unconsumed pause/soft_stop signal —
                the fresh trainer would then read it on its first check and
                block in the pause loop (status "Training", no GPU load, no
                steps). The crash-recovery ``relaunch_paused`` path passes
                ``False`` because it *intentionally* writes a pause signal
                immediately before calling start_job.
            preflight: When true (the default), download the base model in this
                (API) process before launching, so its progress reaches the
                top-bar download indicator — the trainer subprocess can't emit
                those WS events. The crash-recovery ``relaunch_paused`` path
                passes ``False``: a resumed run is already cached, and recovery
                may run on the event loop where a blocking download is unsafe.

        Every launch path funnels through here, so this is where a storage
        cleanup's hold on the run folder is honoured: the folder is checked
        and the launch admitted in one critical section, before any status
        change, and the admission lasts until the launch has finished.

        It is also where the GPU is checked: with this job's launch held,
        another job holding the GPU (``_gpu_occupant``) refuses the start
        with ``GpuOccupied``. Each launch holds its claim before it checks,
        so of two launches racing, the later check sees the earlier claim.
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        with self._claim_launch(job), self._admit_run_folder(job):
            with self._lock:
                occupant = self._gpu_occupant(job_id)
            if occupant is not None:
                raise GpuOccupied(f"Another job is using the GPU ({occupant})")
            self._start_job_admitted(job, clear_stale_signal, preflight)

    def _start_job_admitted(
        self, job: Job, clear_stale_signal: bool, preflight: bool,
    ) -> None:
        """``start_job`` once the run folder admitted the launch."""
        job_id = job.id

        # Before the RUNNING check and before any download: a job row created
        # while the definition was still ungated must not launch now.
        self._require_available_definition(
            job.config.get("definition_id") or job.plugin_id
        )

        if job.status == JobStatus.RUNNING:
            raise ValueError("Job already running")

        # The stored config passed the allowlist only as it stood when the row
        # was created/edited; a key gated since (LANE-168: min_snr_gamma is
        # SDXL-only) would reach the trainer and its metadata. Every launch
        # path (manual start, auto-queue, restart, crash-recovery relaunch)
        # funnels through here, so filter once, swap and persist the result.
        filtered = copy.deepcopy(job.config)
        if self._apply_capability_allowlist(
            filtered,
            filtered.get("definition_id") or job.plugin_id,
            stored_job_id=job_id,
        ):
            with self._lock:
                job.config = filtered
            self._persist_config(job_id, filtered)

        plugin = plugin_manager.get_plugin(job.plugin_id)
        if not plugin:
            raise ValueError(f"Plugin {job.plugin_id} not found")

        process = None
        try:
            if preflight:
                # Reflect the prerequisite base-model download in the job's LIVE
                # status so the queue card + top bar show real work in progress
                # instead of an idle "pending" while a large model fetches. This is
                # an in-memory transition, broadcast immediately. We deliberately do
                # NOT persist "running" here: the download has no trainer/PID yet, so
                # leaving the DB row "pending" means a restart mid-download cleanly
                # resumes from pending — vs. a stranded "running" row that recovery
                # would mark stopped. ``_preflight_download`` then emits the HF
                # download progress onto the top-bar indicator.
                #
                # This status flip + broadcast is INSIDE the guarded try (not
                # before it): a RuntimeError from a closed/stopped event loop,
                # or a job.model_dump() serialization error, would otherwise
                # escape uncaught here — leaving the job phantom-RUNNING with
                # pid=None. _reconcile_active_jobs deliberately skips pid-less
                # jobs ("possibly mid-launch"), so that phantom wedges the
                # single-GPU queue until a backend restart, same as any other
                # launch-failure exception this try/except resets.
                job.status = JobStatus.RUNNING
                job.status_label = _PREFLIGHT_DOWNLOAD_LABEL
                if job.started_at is None:
                    job.started_at = time.time()
                if self._loop:
                    asyncio.run_coroutine_threadsafe(
                        event_manager.broadcast("job_update", job.model_dump()),
                        self._loop,
                    )
                self._preflight_download(job)

                # A concurrent delete_job(force=True) can complete while the
                # (possibly multi-minute) download above was in flight — the
                # UI shows the card RUNNING for that whole window, so the
                # delete needs no special timing to race here. If the job is
                # no longer the one this registry entry points at, a real
                # trainer must NOT be spawned for it: launching now would
                # create a live VRAM-holding process invisible to
                # _claim_next_pending (the job is gone from _jobs), letting
                # auto-queue launch a second trainer on top of it. Return
                # cleanly — no exception, no persist, no watchdog — since the
                # delete already removed the DB row and broadcast the
                # deletion.
                if self.get_job(job_id) is not job:
                    logger.warning(
                        "start_job_aborted_deleted_during_preflight",
                        job_id=job_id,
                    )
                    return

            if clear_stale_signal:
                from app.engine.components.signal_manager import TrainingSignalManager

                TrainingSignalManager(self._get_job_output_dir(job)).clear_signal()

            process = plugin.start_training(job.config)

            # Same race, later window: the job may have been deleted while
            # start_training() itself was spawning the subprocess (the
            # Windows base-interpreter redirect launcher takes real time).
            # Kill what we just spawned immediately instead of persisting a
            # "running" status / starting a watchdog for a job the registry
            # no longer knows about — otherwise this is a live GPU-holding
            # orphan, exactly like the preflight-window case above.
            if self.get_job(job_id) is not job:
                pid = getattr(process, "pid", None)
                killed = self._terminate_process_tree(pid)
                logger.warning(
                    "start_job_aborted_deleted_after_spawn",
                    job_id=job_id,
                    pid=pid,
                    killed_pids=killed,
                )
                return

            job.status = JobStatus.RUNNING
            if job.started_at is None:
                job.started_at = time.time()
            job.finished_at = None  # an earlier attempt's finish is not this one's
            # Base model is cached now; hand the status line back to the trainer
            # (it emits its own "Loading"/"Training"/… labels). Clearing avoids a
            # stale download label lingering until the first trainer status
            # message arrives. A preflight FAILURE label (set + broadcast by
            # _preflight_download) is deliberately left in place here instead
            # of being silently wiped — it stays visible until the trainer's own
            # first status line naturally supersedes it.
            if job.status_label == _PREFLIGHT_DOWNLOAD_LABEL:
                job.status_label = None
            self._persist_status(job_id, "running", started_at=job.started_at, finished_at=None)

            # Broadcast start
            if self._loop:
                asyncio.run_coroutine_threadsafe(
                    event_manager.broadcast("job_update", job.model_dump()),
                    self._loop
                )

            if hasattr(process, 'pid'):
                job.pid = process.pid
                self._processes[job_id] = process
                self._persist_status(job_id, "running", pid=process.pid)

                # Start file-based log tailing
                output_dir = self._get_job_output_dir(job)
                log_path = os.path.join(output_dir, LOG_FILENAME)

                tailer = LogTailer(job_id, log_path, self._dispatch_log_entry)
                tailer.start()
                self._tailers[job_id] = tailer

                # Start PID watchdog as safety net
                self._start_pid_watchdog(job_id, process.pid)

        except Exception as e:
            # Broadened from (OSError, ValueError, RuntimeError): ANY launch
            # failure (a KeyError/TypeError from a bad config, an OSError from
            # clear_stale_signal, ...) must reset the job — otherwise it's
            # stranded RUNNING with pid=None. _reconcile_active_jobs
            # deliberately skips pid-less jobs ("possibly mid-launch"), so an
            # uncaught exception type here phantom-blocks the single-GPU
            # queue until a backend restart.
            job.status = JobStatus.FAILED
            job.error = str(e)
            # A failure after the spawn (the tailer or the watchdog refusing
            # to start) leaves a trainer this launch owns: it is killed, and
            # its handle kept, the GPU held, until the tree is confirmed gone.
            if process is not None:
                self._stop_tailer(job_id)
            if process is not None and not self._reap_failed_spawn(job_id, process):
                with self._lock:
                    self._processes[job_id] = process
            else:
                with self._lock:
                    job.pid = None
                    self._processes.pop(job_id, None)
            self._persist_status(job_id, "failed", error=job.error)
            raise

    # ── Auto-Queue (backend-owned queue advancement) ─────────────────

    @staticmethod
    def _auto_queue_enabled() -> bool:
        """Read the persisted ``jobs.auto_queue`` preference (default off).

        Server-side so the queue advances unattended — independent of whether
        any browser/Jobs tab is open. Cheap: settings are cached in-memory by
        the settings manager.
        """
        try:
            from app.core.settings_manager import get_settings_manager
            mod = get_settings_manager().get_module_settings("jobs")
            return bool(mod.get("auto_queue", False))
        except Exception as e:
            logger.warning("auto_queue_setting_read_failed", error=str(e))
            return False

    def _claim_next_pending(self, skip: Collection[str] = ()) -> str | None:
        """Atomically pick the next pending job to launch, or None.

        Returns None (taking no action) when any job holds the GPU
        (``_gpu_occupant``: a launch in flight, a RUNNING/PAUSED job, a
        trainer not confirmed gone) or there are no pending jobs. On success
        the pick's launch is claimed for this thread in the same critical
        section, so every other launch sees the GPU taken from here; the
        caller releases it with ``_release_launch``.
        """
        with self._lock:
            if self._gpu_occupant(None) is not None:
                # A launch in flight's end runs the queue again.
                self._queue_deferred = self._queue_deferred or bool(self._launch_owners)
                return None
            # A job whose run folder a storage cleanup holds is passed over:
            # start_job would refuse it, and the queue must not spin on it.
            pending = sorted(
                (
                    j for j in self._jobs.values()
                    if j.status == JobStatus.PENDING
                    and j.id not in skip
                    and not (
                        self._cleanup_holds
                        and self._folder_keys(j.config) & self._cleanup_holds
                    )
                ),
                key=lambda j: (j.priority, j.created_at),
            )
            if not pending:
                return None
            self._launch_owners[pending[0].id] = (threading.get_ident(), 1)
            return pending[0].id

    def _reconcile_active_jobs(self) -> list[str]:
        """Demote any RUNNING/PAUSED job whose trainer process is gone to FAILED.

        The single-GPU guard treats every RUNNING/PAUSED job as "GPU busy" and
        refuses to launch the next one. If a trainer dies without the exit
        handler or PID watchdog catching it — e.g. an orphaned subprocess left
        alive after a server restart, or a PID that was reused — the job is
        stuck "active" forever and blocks every start until a *container*
        restart clears the in-memory state. Re-checking real liveness here lets
        the queue self-heal: a phantom is marked FAILED and stops blocking.

        Only PID-bearing phantoms are reconciled. A RUNNING job with no PID may
        be mid-launch (``start_job`` sets status before PID), so we leave it
        alone to avoid racing that window. Only a death confirmed counts: a
        kept handle still running, or a trainer psutil can't inspect, keeps
        the job (and the GPU). Returns the reconciled job ids.
        """
        with self._lock:
            active = [
                (j, self._processes.get(j.id)) for j in self._jobs.values()
                if j.status in (JobStatus.RUNNING, JobStatus.PAUSED)
            ]
        reconciled: list[str] = []
        for job, handle in active:
            if job.pid is None:
                continue  # possibly mid-launch — trust the status
            if self._handle_running(handle):
                continue  # its launcher still runs
            if self._is_trainer_process(job.pid, job.id) is not False:
                continue  # our live trainer, or one we can't tell is dead
            stale_pid = job.pid
            with self._lock:
                job.status = JobStatus.FAILED
                job.finished_at = time.time()
                job.pid = None
                self._processes.pop(job.id, None)
                job.error = job.error or (
                    "Training process is no longer running (recovered)."
                )
            self._persist_status(
                job.id, "failed", finished_at=job.finished_at, error=job.error,
            )
            # Another death with no exit line — same retirement as the watchdog
            # finalize: a rebuild handoff this phantom announced must not wait
            # around for the next run's clean exit (see _pending_rebuilds).
            self._pending_rebuilds.pop(job.id, None)
            self._stop_tailer(job.id)
            reconciled.append(job.id)
            logger.warning(
                "reconciled_stale_active_job", job_id=job.id, stale_pid=stale_pid,
            )
            if self._loop:
                asyncio.run_coroutine_threadsafe(
                    event_manager.broadcast("job_update", job.model_dump()),
                    self._loop,
                )
        return reconciled

    def advance_queue(self) -> None:
        """Start the next pending job if auto-queue is on and the GPU is idle.

        The single source of truth for queue advancement. Called on every
        terminal transition (job exit, watchdog death), at startup after
        recovery, and when the auto-queue toggle is switched on. Safe to call
        from any thread. A no-op when auto-queue is disabled, a job is already
        RUNNING/PAUSED, a launch is in flight, or no pending jobs remain.

        If launching a job fails, the queue does not stall: the failed job is
        skipped (``start_job`` marks it FAILED) and the next pending job is
        tried.
        """
        if not self._auto_queue_enabled():
            return
        # Self-heal first: drop any phantom "active" job (dead/orphaned trainer)
        # so it stops blocking the single-GPU guard before we pick what to run.
        self._reconcile_active_jobs()
        # A launch can fail before it changes the job's status (its admission,
        # a bad config): such a job stays PENDING, so each is tried once per
        # pass, never claimed again in a loop.
        tried: set[str] = set()
        while True:
            next_id = self._claim_next_pending(skip=tried)
            if next_id is None:
                return
            tried.add(next_id)
            occupied = False
            try:
                logger.info("auto_queue_advancing", job_id=next_id)
                self.start_job(next_id)
                return  # one job is now launching/running — done
            except GpuOccupied:
                # Another job took the GPU after the pick: never a reason to
                # start the next job. The queue runs again once it is free.
                occupied = True
            except Exception as e:
                # Release the pick and try the next pending job on the loop's
                # next pass.
                logger.error("auto_queue_start_failed", job_id=next_id, error=str(e))
            finally:
                with self._lock:
                    if occupied:
                        self._queue_deferred = True
                    due = self._release_launch(next_id)
                if due:
                    self.schedule_advance_queue()
            if occupied:
                return

    def schedule_advance_queue(self) -> None:
        """Run ``advance_queue`` on a short-lived daemon thread.

        Terminal-transition callers run on the log-tailer or watchdog threads;
        launching the next job there would block them on a multi-second model
        load. Offloading keeps those threads responsive. The in-flight guard +
        single-GPU check make concurrent invocations safe.
        """
        threading.Thread(
            target=self.advance_queue,
            daemon=True,
            name="advance_queue",
        ).start()

    def stop_job(self, job_id: str) -> None:
        """Force-stop a job: kill its whole process tree, then mark it stopped.

        Kills the launcher AND its worker/children (see
        :meth:`_terminate_process_tree`) so the GPU is actually freed — the old
        ``os.kill(job.pid)`` left the real worker orphaned (the zombie). Marks
        STOPPED unconditionally (even if the process was already gone), so the
        user can clear a stale "running" card with one click instead of it
        sticking as a failure.
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")

        if job.status not in (JobStatus.RUNNING, JobStatus.PAUSED):
            return

        killed = self._terminate_process_tree(job.pid)
        logger.info(
            "stop_job_tree_killed", job_id=job_id, root_pid=job.pid, killed_pids=killed
        )
        # This run is over. A rebuild handoff it announced but never got to act
        # on dies with it — see _pending_rebuilds: an entry that outlives its
        # own run relaunches whichever run of this job exits cleanly next.
        self._pending_rebuilds.pop(job_id, None)
        self._record_stopped(job)

    def _record_stopped(self, job: Job) -> None:
        """End ``job`` STOPPED: its finish recorded, persisted and broadcast,
        its tailer retired, and the queue advanced."""
        with self._lock:
            job.status = JobStatus.STOPPED
            job.finished_at = time.time()
            job.pid = None
            self._processes.pop(job.id, None)
        self._persist_status(job.id, "stopped", finished_at=job.finished_at)
        self._stop_tailer(job.id)
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

        # The GPU is now free. Advance the queue so the next pending job
        # auto-starts — matching the natural-exit and watchdog-death paths.
        # Without this a manual Stop strands every queued job in "pending"
        # until a manual Start, even with auto-queue enabled. (No-op when
        # auto-queue is off, a job is still active, or nothing is pending.)
        self.schedule_advance_queue()

    def read_persisted_logs(self, job: Job, limit: int = 1000) -> list[str]:
        """Read a job's log tail from its persisted ``job_log.jsonl`` on disk.

        The source of truth for a finished job's logs: survives the in-memory
        buffer being cleared and backend restarts.
        """
        log_path = os.path.join(self._get_job_output_dir(job), LOG_FILENAME)
        return _parse_persisted_log_lines(log_path, limit=limit)

    @staticmethod
    def output_root_of_config(config: dict) -> str:
        """The config's output root, as the trainer sees it.

        The trainer runs with the backend root as its working directory
        (``StandardPlugin.start_training``), so a relative ``output_dir`` such
        as the default ``"outputs"`` lives there, never under this process's
        CWD (ARCHITECTURE D10.9).
        """
        # A stored null is read as left out, any other value as its text, so
        # a row stored before the field was checked never breaks a listing.
        value = config.get("output_dir")
        output_dir = "outputs" if value is None else str(value)
        return output_dir if os.path.isabs(output_dir) else anchored(output_dir)

    @staticmethod
    def run_dir_of_config(config: dict) -> str:
        """The run folder a training config writes into: the one resolver.

        Must match the path logic in the trainers:
        All families: {output_root}/{lora_name}_{definition_id}
        """
        lora_name = config.get("lora_name", "untitled")
        model_part = model_part_from_definition_id(_definition_id_of(config))
        run_name = f"{lora_name}_{model_part}"
        return os.path.join(JobManager.output_root_of_config(config), run_name)

    @staticmethod
    def run_dirs_of_config(config: dict) -> list[str]:
        """Every run folder a job of this config may write, ``run_dir_of_config``'s first.

        A config may leave ``lora_name`` or ``definition_id`` out, and each
        writer fills it with its own default: this resolver and the trainer's
        log ``"untitled"``, the trainer's checkpoints and samples ``"lora"``;
        the launch passes ``"sdxl_base_1.0"`` where this resolver uses ``""``.
        None is renamed (folders on disk carry them), so a cleanup treats the
        job as using each of them. A stored null ``lora_name`` counts as left
        out, beside the ``None`` folder its text names.
        """
        lora = config.get("lora_name")
        names = (lora,) if lora is not None else _LORA_NAME_DEFAULTS
        ids = (_definition_id_of(config),) if config.get("definition_id") else ("", _LAUNCH_DEFINITION_DEFAULT)
        root = JobManager.output_root_of_config(config)
        dirs = [JobManager.run_dir_of_config(config)]
        dirs += [os.path.join(root, f"{n}_{model_part_from_definition_id(d)}") for n in names for d in ids]
        return list(dict.fromkeys(dirs))

    def _get_job_output_dir(self, job: Job) -> str:
        """Resolve the output directory for a job from its config."""
        return self.run_dir_of_config(job.config)

    @staticmethod
    def contained_run_dir(run_dir: str, root: str) -> tuple[Path | None, str | None]:
        """``run_dir`` as one real child folder of ``root``, or a refusal.

        The root is resolved (it may be reached through a link); the run folder
        must not itself be a link or junction, its name must be one plain path
        segment, and its resolved path must equal ``root / name``. The returned
        path is the one to use: never the unresolved input.
        """
        try:
            resolved_root = Path(root).resolve()
            target = Path(run_dir)
            name = target.name
            if name in ("", ".", "..") or target.is_symlink() or target.is_junction():
                return None, "refused: the run folder is a link or not a plain name"
            resolved = target.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            return None, f"refused: the run folder cannot be resolved ({exc})"
        if resolved != resolved_root / name or resolved.parent != resolved_root:
            return None, "refused: that path is not a run folder inside the output root"
        return resolved, None

    # ── Storage cleanup: run folders, their block and their hold ─────────

    def storage_job_refs(self) -> list[JobRef]:
        """Every job, from its row and, where it is loaded, from memory (memory wins)."""
        from app.core.db.repositories.job_repo import JobHistoryRepository

        rows: dict[str, dict] = {r["id"]: r for r in JobHistoryRepository().list_for_storage()}
        with self._lock:
            live = {j.id: j for j in self._jobs.values()}
        refs: list[JobRef] = []
        for job_id in rows.keys() | live.keys():
            row, job = rows.get(job_id) or {}, live.get(job_id)
            stored_status = str(row["status"]) if row.get("status") else None
            # A row whose stored config can't be read stays unreadable even
            # where hydration gave the loaded job an empty one.
            row_unreadable = bool(row) and not isinstance(row.get("config"), dict)
            config = copy.deepcopy(job.config) if job and not row_unreadable else row.get("config")
            pids = tuple(dict.fromkeys(p for p in (job.pid if job else None, row.get("pid")) if p))
            refs.append(JobRef(
                job_id,
                job.status.value if job else (stored_status or ""),
                config if isinstance(config, dict) else {},
                float((job.created_at if job else row.get("created_at")) or 0.0),
                pids=pids,
                stored_status=stored_status,
                stored_output_dir=row.get("output_dir") or None,
                lora_files=tuple(row.get("lora_files") or ()),
                dataset_names=tuple(row.get("dataset_names") or ()),
                config_error=None if isinstance(config, dict) else f"the stored config of job {job_id} cannot be read",
                finished_at=attempt_finish(
                    (job.finished_at if job else row.get("finished_at")) or None,
                    (job.started_at if job else None, row.get("started_at")),
                ),
                # Read once here, not once per run checked against.
                folder_keys=frozenset(self._folder_keys(config)) if isinstance(config, dict) else frozenset(),
            ))
        return refs

    def _run_dirs_of_ref(self, ref: JobRef) -> list[tuple[str, str, bool]]:
        """The folders a job belongs to, as ``(dir, root, from_config)``: its
        config's, and the one its row persisted.

        The row's ``output_dir`` is written by the trainer and never changed by
        a config edit, so a job whose config moved still holds its old folder;
        that folder's root is its parent. A writer's folder for a naming
        field the config leaves out (``run_dirs_of_config``) counts where it
        exists: a run nothing wrote is not listed.
        """
        dirs = []
        if ref.config_error is None:  # an unreadable config names no folder
            root = self.output_root_of_config(ref.config)
            first, *others = self.run_dirs_of_config(ref.config)
            dirs.append((first, root, True))
            dirs += [(d, root, True) for d in others if os.path.lexists(d)]
        if ref.stored_output_dir:
            stored = ref.stored_output_dir
            if not os.path.isabs(stored):
                stored = anchored(stored)
            dirs.append((stored, parent_of(stored), False))
        return dirs

    def storage_runs(self, refs: list[JobRef] | None = None) -> list[RunFolder]:
        """Every run folder a job resolves to, with the jobs sharing it."""
        return group_runs(self.storage_job_refs() if refs is None else refs, self._run_dirs_of_ref)

    @staticmethod
    def _active_reason(job_id: str, status: str | None) -> str | None:
        if status in _ACTIVE_STATUSES:
            return f"job {job_id} is {status}"
        return None

    @classmethod
    def _ref_active(cls, ref: JobRef) -> str | None:
        """Why the ref's job is active, by its in-memory status or its row's."""
        return cls._active_reason(ref.id, ref.status) or cls._active_reason(ref.id, ref.stored_status)

    def unreadable_active_reason(self, refs: list[JobRef]) -> str | None:
        """Why no run may be cleaned now: an active job whose config can't be
        read could write to any folder."""
        for ref in refs:
            active = self._ref_active(ref)
            if ref.config_error and active:
                return f"{active} and {ref.config_error}"
        return None

    def acting_job_reason(self, run: RunFolder, refs: list[JobRef]) -> str | None:
        """Why the run may not be cleaned: an active job of any run, known from
        memory or only from its row, acts on this folder (``_folder_keys``:
        it writes here or resumes from a checkpoint here)."""
        key = run_key(run.run_dir)
        for ref in refs:
            active = self._ref_active(ref)
            if active and ref.config_error is None and key in self._ref_keys(ref):
                return active
        return None

    @classmethod
    def _ref_keys(cls, ref: JobRef) -> frozenset[str]:
        """``_folder_keys`` of the ref's config, as ``storage_job_refs`` read them."""
        return ref.folder_keys if ref.folder_keys is not None else frozenset(cls._folder_keys(ref.config))

    @classmethod
    def _folder_keys(cls, config: dict) -> set[str]:
        """The run-folder keys a config acts on: every folder it may write
        (``run_dirs_of_config``), and the real parent of the checkpoint it
        resumes from."""
        keys = {run_key(d) for d in cls.run_dirs_of_config(config)}
        target = config.get("resume_from_checkpoint")
        if isinstance(target, str) and target:
            keys.add(os.path.dirname(run_key(anchored(target))))
        return keys

    def _refuse_held(self, config: dict) -> None:
        """Raise ``ValueError`` when a cleanup holds a folder the config acts on.

        Called under ``self._lock``, in one decision with ``hold_run_folder``.
        """
        if self._cleanup_holds and self._folder_keys(config) & self._cleanup_holds:
            raise ValueError("storage cleanup is running on this run folder")

    def _acting_refs(self, run: RunFolder, refs: list[JobRef] | None) -> list[JobRef]:
        """The run's jobs, plus every job of any run that may act on its
        folder (``_folder_keys``: e.g. one resuming from a checkpoint here),
        and every job whose config can't be read (it names no folder, so it
        may act on any)."""
        key = run_key(run.run_dir)
        own = {r.id for r in run.jobs}
        others = [
            r for r in (self.storage_job_refs() if refs is None else refs)
            if r.id not in own and (r.config_error is not None or key in self._ref_keys(r))
        ]
        return [*run.jobs, *others]

    def _surviving_trainer_reason(self, job_id: str) -> str | None:
        """Why the job's config may not change now: a trainer of it may live on.

        That trainer runs the config it was launched with, and the storage
        guards read the folders it acts on (``_folder_keys``) from the job's
        config: an edit would hide them. Only the job's recorded pids are
        looked at (a launch records its pid). Failing to look is never "gone".
        """
        from app.core.db.repositories.job_repo import JobHistoryRepository
        from app.core.run_storage import guards

        job, row = self.get_job(job_id), JobHistoryRepository().get_by_id(job_id) or {}
        pids = tuple(dict.fromkeys(p for p in (job.pid if job else None, row.get("pid")) if p))
        lifetime = (
            float((job.created_at if job else row.get("created_at")) or 0.0) or None,
            attempt_finish(
                (job.finished_at if job else row.get("finished_at")) or None,
                (job.started_at if job else None, row.get("started_at")),
            ),
        )
        return live_trainer_reason(guards.trainers_of(pids), [job_id], pids, dict.fromkeys(pids, lifetime))

    def run_folder_block(self, run: RunFolder, trainers: Trainers, refs: list[JobRef] | None = None) -> str | None:
        """Why the run folder must not be cleaned now, or None.

        A job counts as active by its in-memory status or by its row's; a
        trainer counts until the process table shows it gone. A recorded
        pid whose command line can't be read counts too (a backend restart
        can mark a job stopped while its trainer lives on), until its start
        time falls outside the job's lifetime: then the OS reused the pid.
        Trainers of jobs on other runs that act on this folder count too
        (``refs``: every job record; None reads them).
        """
        jobs = self._acting_refs(run, refs)
        for ref in jobs:
            reason = self._ref_active(ref)
            if reason:
                return reason
        lifetimes: dict[int, tuple[float | None, float | None]] = {}
        for ref in jobs:
            for pid in ref.pids:
                # A pid recorded for two jobs: the widest lifetime of the two.
                created, finished = lifetimes.get(pid, (ref.created_at or None, ref.finished_at))
                lifetimes[pid] = (
                    None if created is None or not ref.created_at else min(created, ref.created_at),
                    None if finished is None or ref.finished_at is None else max(finished, ref.finished_at),
                )
        return live_trainer_reason(trainers, [r.id for r in jobs], list(lifetimes), lifetimes)

    @contextmanager
    def _admit_run_folder(self, job: Job, config: dict | None = None) -> Iterator[None]:
        """Admit a launch on the job's run folder for the body, or refuse it.

        Under the lock, in one decision with ``hold_run_folder``: a held folder
        raises ``ValueError``; otherwise the folder counts as launching until
        the body ends. Nesting (``restart_job`` calling ``start_job``) counts
        again. ``config``: a new config for the job, admitted on its own
        folders and installed in the same decision; refused, nothing changes.
        """
        with self._lock:
            # Keys are read here, from the config as it is now: an edit
            # between a read outside and this decision would slip past.
            keys = Counter(self._folder_keys(job.config if config is None else config))
            if keys.keys() & self._cleanup_holds:
                raise ValueError("storage cleanup is running on this run folder")
            if config is not None:
                job.config = config
            self._launching += keys
            self._admitted_jobs[job.id] += 1
        try:
            yield
        finally:
            with self._lock:
                self._launching -= keys
                self._admitted_jobs -= Counter([job.id])

    @contextmanager
    def _claim_launch(self, job: Job, wait: bool = False) -> Iterator[None]:
        """Hold the job's one launch for the body, or raise ``LaunchClaimed``.

        Under the lock: a claim another thread holds refuses this one, or with
        ``wait`` is waited out (every holder releases in its ``finally``); the
        owner's own nested calls (``resume_from_checkpoint`` → ``restart_job``
        → ``start_job``) count again. So two launch paths of one job never
        both pass their status checks and start two trainers. The last
        release runs a queue pass a held launch deferred.
        """
        me = threading.get_ident()
        with self._lock:
            while (owner := self._launch_owners.get(job.id, (me, 0)))[0] != me:
                if not wait:
                    raise LaunchClaimed("the job is already being launched")
                self._launch_released.wait()
            self._launch_owners[job.id] = (me, owner[1] + 1)
        try:
            yield
        finally:
            with self._lock:
                due = self._release_launch(job.id)
            if due:
                self.schedule_advance_queue()

    def _release_launch(self, job_id: str) -> bool:
        """Drop one level of this thread's hold on ``job_id``'s launch.

        Caller holds ``self._lock``. The last level wakes the launches
        waiting their turn. True when this was the last launch held and a
        queue pass was deferred to it: the caller schedules that pass.
        """
        me, depth = self._launch_owners[job_id]
        if depth > 1:
            self._launch_owners[job_id] = (me, depth - 1)
        else:
            del self._launch_owners[job_id]
            self._launch_released.notify_all()
        due = self._queue_deferred and not self._launch_owners
        if due:
            self._queue_deferred = False
        return due

    @contextmanager
    def hold_run_folder(self, run: RunFolder, trainers: Trainers) -> Iterator[None]:
        """Keep every launch off ``run``'s folder for the body; refuse if it is in use.

        The slow part (the block from rows and the process list, the folder
        keys) runs first, outside the lock, which is not reentrant. Under it,
        in one critical section: no other hold, no launch being admitted, no
        active job in memory on the folder (one created after the refs were
        read included), then the hold. Raises ``JobConflictError``.
        """
        reason = self.run_folder_block(run, trainers)
        if reason:
            raise JobConflictError(reason)
        key = run_key(run.run_dir)
        with self._lock:
            if key in self._cleanup_holds:
                raise JobConflictError("another cleanup is running on this run folder")
            if self._launching.get(key):
                raise JobConflictError("a job is starting on this run folder")
            # Each job's keys are read here, under the lock every config edit
            # takes: a job moved onto the folder before this point is seen, one
            # moved after it is refused by ``_refuse_held``.
            for job in self._jobs.values():
                active = self._active_reason(job.id, job.status.value)
                if active and key in self._folder_keys(job.config):
                    raise JobConflictError(active)
            self._cleanup_holds.add(key)
        try:
            yield
        finally:
            with self._lock:
                self._cleanup_holds.discard(key)
                deferred, self._deferred_auto_resume = self._deferred_auto_resume, set()
            self._retry_deferred_auto_resume(deferred)
            self.schedule_advance_queue()

    def _retry_deferred_auto_resume(self, job_ids: set[str]) -> None:
        """Try once more the auto-resume of each FAILED job a hold deferred.

        One try per deferral: a job whose folder another hold still keeps is
        deferred again, to the end of that hold.
        """
        for job_id in job_ids:
            job = self.get_job(job_id)
            if job is None or job.status != JobStatus.FAILED:
                continue
            logger.info("auto_resume_retry_after_storage_cleanup", job_id=job_id)
            try:
                self._maybe_auto_resume(job, job.error)
            except Exception as exc:
                logger.error("auto_resume_retry_failed", job_id=job_id, error=str(exc))

    def _delete_job_output_dir(self, job: Job) -> tuple[bool, str | None]:
        """Delete a run's output folder. Returns ``(removed, error)``.

        ``removed`` is decided by LOOKING at the filesystem afterwards, never by
        the call returning. That distinction is the whole point of DECISION-29:
        this used to be ``rmtree(ignore_errors=True)``, which reports nothing at
        all, and the api-layer ``safe_rmtree`` returns True even when its retry
        handler gave up. Either would let a caller tell a user "your files are
        deleted" while a Windows file lock left them on disk — the same shape as
        the dialog that promised a deletion the backend never performed.

        A missing folder is not a failure: there is nothing to remove and the
        post-condition the caller cares about already holds.
        """
        from app.core.run_storage.cleanup import look, remove_tree_verified

        output_dir = self._get_job_output_dir(job)
        if not output_dir:
            return False, None
        # A failed look is no proof of absence: it is "not verified", never "gone".
        gone, look_error = look(Path(output_dir))
        if gone or look_error:
            return False, look_error

        # Never delete the output ROOT, only a run folder inside it, and never
        # through a link: a run folder that is a symlink or junction would take
        # its target's files with it. This call is reachable from a user
        # clicking Delete, not just from a restart.
        target, refusal = self.contained_run_dir(output_dir, self.output_root_of_config(job.config))
        if target is None:
            logger.error(
                "refusing_to_delete_job_output_dir",
                job_id=job.id, path=output_dir, error=refusal,
            )
            return False, refusal
        if not target.is_dir():
            return False, None

        removed, detail = remove_tree_verified(target)
        if not removed:
            logger.warning(
                "job_output_dir_not_fully_deleted",
                job_id=job.id, path=str(target), error=detail,
            )
            return False, detail

        logger.info("deleted_job_output_dir", job_id=job.id, output_dir=str(target))
        return True, None

    def pause_job(self, job_id: str) -> None:
        """Send pause signal to a running training job."""
        from app.engine.components.signal_manager import TrainingSignalManager

        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        if job.status != JobStatus.RUNNING:
            raise ValueError(f"Cannot pause job in state {job.status}")

        output_dir = self._get_job_output_dir(job)
        TrainingSignalManager.send_signal(output_dir, "pause")
        job.status = JobStatus.PAUSED
        job.paused_at = time.time()
        self._persist_status(job_id, "paused")

        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

    def resume_job(self, job_id: str) -> None:
        """Send resume signal to a paused training job."""
        from app.engine.components.signal_manager import TrainingSignalManager

        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        if job.status != JobStatus.PAUSED:
            raise ValueError(f"Cannot resume job in state {job.status}")

        output_dir = self._get_job_output_dir(job)
        TrainingSignalManager.send_signal(output_dir, "resume")
        job.status = JobStatus.RUNNING
        job.paused_at = None
        self._persist_status(job_id, "running")

        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

    def soft_stop_job(self, job_id: str) -> None:
        """Send soft stop signal — trainer saves checkpoint then exits."""
        from app.engine.components.signal_manager import TrainingSignalManager

        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        if job.status not in (JobStatus.RUNNING, JobStatus.PAUSED):
            raise ValueError(f"Cannot soft stop job in state {job.status}")

        output_dir = self._get_job_output_dir(job)
        TrainingSignalManager.send_signal(output_dir, "soft_stop")
        # Don't change status yet — the process will exit and the exit handler will update

    def restart_job(self, job_id: str, fresh: bool = False) -> None:
        """Reset a finished/failed job and re-launch it.

        When ``fresh`` is true, the run's output folder is deleted first so the
        restart starts from a clean slate (no prior checkpoints/samples/logs);
        otherwise the existing output is reused. The whole restart, the wipe
        included, runs admitted on the run folder (see ``_admit_run_folder``).
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        with self._claim_launch(job), self._admit_run_folder(job):
            self._restart_job_admitted(job, fresh)

    def _restart_job_admitted(self, job: Job, fresh: bool) -> None:
        job_id = job.id
        if job.status in [JobStatus.RUNNING, JobStatus.PENDING]:
            raise ValueError(f"Cannot restart job in state {job.status}")

        logger.info("restarting_job", job_id=job_id, fresh=fresh)

        # Whatever the previous run announced belongs to the previous run. A
        # rebuild handoff that was never consumed (its trainer died without an
        # exit line) would otherwise be waiting for THIS run's clean exit and
        # relaunch it from a stale checkpoint. The rebuild path itself pops the
        # entry in _handle_exit_message before it ever gets here.
        self._pending_rebuilds.pop(job_id, None)

        if fresh:
            # A restart still proceeds if the wipe was partial — but it no
            # longer does so SILENTLY. "Restart fresh" that quietly reused a
            # folder it failed to clear is the same untruth as a Delete that
            # promises files are gone (DECISION-29); at least say it in the log.
            _wiped, wipe_error = self._delete_job_output_dir(job)
            if wipe_error:
                logger.warning(
                    "restart_fresh_output_not_fully_wiped",
                    job_id=job_id, error=wipe_error,
                )
            self._auto_resume_state.pop(job_id, None)  # clean slate → reset budget
            self._rebuild_restarts.pop(job_id, None)   # …including the rebuild budget
            # A from-zero restart must NOT resume. If this job was previously
            # continued from a checkpoint, its config still carries
            # resume_from_checkpoint pointing into the output dir we just
            # deleted — the trainer would then crash in _resume_if_needed with
            # FileNotFoundError. Strip it (and persist) so fresh means fresh.
            # An adaptive rebuild ALSO leaves derived state on the record: it
            # overwrote targeted_layers with its keep-set. Fresh means fresh
            # for that too, or the previous run's narrowing silently constrains
            # every later full run of this job.
            needs_reset = (
                job.config.get("resume_from_checkpoint") is not None
                or PRE_ADAPTIVE_TARGETED_LAYERS in job.config
            )
            if needs_reset:
                new_config = copy.deepcopy(job.config)
                new_config.pop("resume_from_checkpoint", None)
                new_config = restore_user_targeted_layers(new_config)
                with self._lock:
                    job.config = new_config
                self._persist_config(job_id, new_config)

        self._stop_tailer(job_id)
        self._reset_job_log_state(job)

        # Self-heal any phantom "active" job (dead/orphaned trainer) so a stale
        # RUNNING/PAUSED entry can't make this restart queue behind a process
        # that no longer exists.
        self._reconcile_active_jobs()

        with self._lock:
            job.status = JobStatus.PENDING
            job.error = None
            job.pid = None
            self._processes.pop(job.id, None)
            job.started_at = None
            job.finished_at = None
            job.logs = []
            job.warnings = []
            job.status_label = None
            job.paused_at = None
            # Append behind any jobs already pending — the restart shouldn't
            # jump the queue just because its created_at is from the original
            # run (priority sorts ahead of created_at).
            max_priority = max(
                (j.priority for j in self._jobs.values()
                 if j.status == JobStatus.PENDING and j.id != job_id),
                default=-1,
            )
            job.priority = max_priority + 1
            # The GPU runs one job at a time: another job holding it leaves
            # this restart queued (start_job checks again, the same rule).
            gpu_busy = self._gpu_occupant(job_id) is not None
        # Persist the new pending status AND the recomputed priority so a
        # restart-queued run keeps its place behind existing pending jobs even
        # across a backend restart.
        self._persist_status(
            job_id, "pending", error=None, priority=job.priority, started_at=None, finished_at=None,
        )

        if not gpu_busy:
            try:
                self.start_job(job_id)
                return
            except GpuOccupied:
                pass   # taken since the check above: queued all the same
        # Stay queued; auto-queue (or a manual Start) launches it when the GPU
        # frees up. Broadcast so the UI moves it from Archive into the pending
        # queue rather than (wrongly) starting it concurrently.
        logger.info("restart_queued_behind_active_job", job_id=job_id)
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

    def resume_from_checkpoint(
        self, job_id: str, checkpoint_dir: str | None = None
    ) -> None:
        """Continue a stopped/terminal job from one of its checkpoints.

        Reuses the SAME job record (no new queue item): sets
        ``resume_from_checkpoint`` (+ cache reuse) on its config, persists, and
        re-launches via ``restart_job(fresh=False)`` so the run picks up the
        optimizer/scheduler/EMA state via the pipeline's resume path.

        ``checkpoint_dir`` omitted selects the newest INTACT folder. An
        explicit one is used only if it validates; a damaged one raises
        ``CheckpointUnreadable`` naming the file and the newest resumable
        folder (never a silent substitution). LANE-133.

        The whole resume runs admitted on the run folder: the selection below
        renames backups in it (see ``_admit_run_folder``).
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        with self._claim_launch(job), self._admit_run_folder(job):
            self._resume_admitted(job, checkpoint_dir)

    def _resume_admitted(self, job: Job, checkpoint_dir: str | None) -> None:
        job_id = job.id
        if job.status in [JobStatus.RUNNING, JobStatus.PENDING]:
            raise ValueError(f"Cannot resume job in state {job.status}")
        if checkpoint_dir is not None and not _RESUMABLE_DIR_RE.match(checkpoint_dir):
            raise ValueError(f"Invalid checkpoint directory: {checkpoint_dir}")

        from app.engine.components.checkpoints import (
            CheckpointUnreadable,
            checkpoint_resumable,
            select_resumable_checkpoint,
        )

        run_dir = self._get_job_output_dir(job)
        best, skipped = select_resumable_checkpoint(run_dir)
        for folder, reason in skipped:
            logger.warning(
                "checkpoint_skipped_not_resumable",
                job_id=job_id, folder=folder, reason=reason,
            )
        if checkpoint_dir is None:
            if best is None:
                detail = "; ".join(f"{n}: {r}" for n, r in skipped)
                raise CheckpointUnreadable(
                    "no resumable checkpoint"
                    + (f" (skipped {detail})" if detail else " found in the run folder")
                )
            checkpoint_dir = best[0]
        else:
            ok, reason = checkpoint_resumable(os.path.join(run_dir, checkpoint_dir))
            if not ok:
                raise CheckpointUnreadable(
                    f"{checkpoint_dir} is not resumable: {reason}; "
                    f"newest resumable: {best[0] if best else 'none'}"
                )
        # The path validated above, as the OS reads it: never a lexical
        # ``..`` collapse that names another folder on POSIX (``anchored``).
        ckpt_path = anchored(os.path.join(run_dir, checkpoint_dir))

        logger.info("resuming_job_from_checkpoint", job_id=job_id, checkpoint=ckpt_path)

        new_config = copy.deepcopy(job.config)
        new_config["resume_from_checkpoint"] = ckpt_path
        # Same dataset on a resume — reuse the existing latent/embedding caches.
        new_config["use_cached_latents"] = True
        new_config["use_cached_embeddings"] = True
        # The picked checkpoint may be a link into another run's folder: its
        # real parent is admitted (or refused) before the config is installed.
        with self._admit_run_folder(job, new_config):
            self._persist_config(job_id, new_config)
            # Record which checkpoint this run picked up from (audit trail).
            # Writes the unchanged current status alongside resumed_from;
            # restart_job immediately persists the pending transition next.
            self._persist_status(job_id, job.status.value, resumed_from=ckpt_path)

            # Re-launch the same record (or queue it behind an active job).
            self.restart_job(job_id, fresh=False)

    def _restart_for_rebuild(self, job_id: str, data: dict[str, Any]) -> None:
        """Relaunch the SAME job from an adaptive rebuild checkpoint (spec §5).

        The trainer-initiated sibling of :meth:`resume_from_checkpoint`: same
        record, same resume mechanics, plus ``targeted_layers`` narrowed to the
        modules the controller kept — the fresh optimizer over only those
        params is what actually reclaims the optimizer-state VRAM.

        Every field here arrives in a LOG FILE, so none of it is trusted.
        ``checkpoint_dir`` must match the anchored name regex and pass the
        containment guard (``real_child``: one real, non-link folder directly
        in the run dir's real path); the path the guard RETURNS is the only
        one read and persisted after it. This guard is strict; the user-facing
        :meth:`resume_from_checkpoint` still uses its own, looser check (a
        known gap, tracked separately). An empty keep list is rejected
        because an empty ``targeted_layers`` means "train everything"
        downstream — the inverse of a narrowing rebuild. A rejected handoff
        FAILS the job with the reason surfaced: the trainer has already exited
        without a final LoRA, so silently completing it would advertise a
        finished run that never finished.
        """
        job = self.get_job(job_id)
        if not job:
            return

        checkpoint_dir = str(data.get("checkpoint_dir") or "")
        raw_patterns = data.get("keep_patterns")
        keep_patterns = [p for p in raw_patterns if isinstance(p, str) and p] \
            if isinstance(raw_patterns, list) else []

        run_dir = anchored(self._get_job_output_dir(job))
        candidate = anchored(os.path.join(run_dir, checkpoint_dir))
        try:
            if not _RESUMABLE_DIR_RE.match(checkpoint_dir):
                raise ValueError(f"invalid checkpoint dir {checkpoint_dir!r}")
            # Containment by the real paths (strict resolve of both sides),
            # never text: on POSIX ``candidate`` keeps its ``..``, and a
            # sibling run named "<run>2" passes a prefix check. Everything
            # below reads and stores only the path the guard returned.
            # A folder that is not there is not resumable, never an escape;
            # any other failure to read it is refused by containment, named.
            try:
                os.lstat(candidate)
            except FileNotFoundError:
                raise ValueError(
                    f"checkpoint {checkpoint_dir!r} is not resumable: it does not exist"
                ) from None
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "checkpoint escapes the run dir: it cannot be resolved "
                    f"({type(exc).__name__}: {exc})"
                ) from None
            checkpoint, refusal = real_child(candidate, run_dir)
            if checkpoint is None:
                raise ValueError(f"checkpoint escapes the run dir: {refusal}")
            ckpt_path = str(checkpoint)
            if not os.path.isfile(os.path.join(ckpt_path, "training_state.json")):
                raise ValueError(f"checkpoint {checkpoint_dir!r} is not resumable")
            if not keep_patterns:
                raise ValueError("no keep patterns — refusing to relaunch untargeted")
            # Backend-side budget. The controller's own cap rides in the
            # trainer and is NOT consulted when the backend is replaying its
            # own stale log lines, which is exactly the runaway this bounds.
            if self._rebuild_restarts.get(job_id, 0) >= self._MAX_REBUILD_RESTARTS:
                raise ValueError(
                    "rebuild relaunch cap reached "
                    f"({self._MAX_REBUILD_RESTARTS} this session)"
                )
        except ValueError as exc:
            logger.error("rebuild_restart_rejected", job_id=job_id, error=str(exc))
            # Route the rejection through the normal terminal-failure path so
            # the bookkeeping (persist, tailer, broadcast, queue advance) can't
            # drift from it. The pending entry is already popped, so this
            # cannot re-enter the rebuild branch.
            self._handle_exit_message(
                job_id, {"code": 1, "error": f"Adaptive rebuild restart rejected: {exc}"},
            )
            return

        # Counted at the DECISION, not at a successful launch: a relaunch that
        # dies on the way up must still consume budget, or a crash-loop would
        # never reach the cap.
        self._rebuild_restarts[job_id] = self._rebuild_restarts.get(job_id, 0) + 1
        logger.info(
            "rebuild_restart", job_id=job_id, checkpoint=ckpt_path,
            kept=len(keep_patterns), rebuild_count=data.get("rebuild_count"),
            session_restarts=self._rebuild_restarts[job_id],
        )

        new_config = copy.deepcopy(job.config)
        # Replaces (not extends) any manual targeted_layers: the controller's
        # universe was already the post-targeted_layers trainable set, so the
        # kept patterns are a subset of what the user asked to train. The
        # user's own value is stashed on the FIRST narrowing only — from the
        # second rebuild on, the field already holds this feature's output, and
        # re-stashing it would bury the original just as thoroughly.
        # restart_job(fresh=True) and the rerun-config route hand it back.
        if PRE_ADAPTIVE_TARGETED_LAYERS not in new_config:
            new_config[PRE_ADAPTIVE_TARGETED_LAYERS] = job.config.get("targeted_layers")
        new_config["targeted_layers"] = keep_patterns
        new_config["resume_from_checkpoint"] = ckpt_path
        # Same dataset across a rebuild — reuse the existing caches.
        new_config["use_cached_latents"] = True
        new_config["use_cached_embeddings"] = True
        with self._lock:
            job.config = new_config
            # restart_job refuses a RUNNING/PENDING job, and the trainer that
            # just exited leaves this one RUNNING.
            job.status = JobStatus.STOPPED
            job.pid = None
            self._processes.pop(job.id, None)
        # The relaunched process reads its config from the DB, so this write
        # is what actually narrows the next run.
        self._persist_config(job_id, new_config)
        self._persist_status(job_id, "stopped", resumed_from=ckpt_path)

        # The relaunch must NOT run on the caller's thread: that is the
        # tailer's dispatch thread, and it holds job_log.jsonl OPEN for the
        # whole polling loop. ``restart_job`` rotates that file, a rename
        # Windows refuses while it is open — and ``_reset_job_log_state``
        # swallows the failure, so the next tailer would replay the previous
        # run's rebuild_request + exit(0) and relaunch the job forever.
        # A worker thread also lets ``restart_job``'s own ``_stop_tailer``
        # actually JOIN the tailer (``stop()`` cannot join itself), so the
        # file is closed and the offset reset before the rotation.
        threading.Thread(
            target=self._run_rebuild_restart,
            args=(job_id, new_config),
            daemon=True,
            name=f"rebuild_restart_{job_id[:8]}",
        ).start()

    def _run_rebuild_restart(self, job_id: str, config: dict[str, Any]) -> None:
        """Relaunch body for :meth:`_restart_for_rebuild`, off the tailer thread.

        ``config`` is the config :meth:`_restart_for_rebuild` validated and
        installed: only that one is relaunched.
        """
        job = self.get_job(job_id)
        if not job:
            return
        try:
            # Claimed and admitted first: from here another launch of the job
            # is refused ("already being launched") and so is a config edit
            # ("the job is starting"), so the job checked below is the one
            # launched, and launched once. A launch that holds the job already
            # (a manual resume) is waited out, never taken as the end of this
            # run: it may yet fail and leave the run parked.
            with self._claim_launch(job, wait=True), self._admit_run_folder(job):
                # Someone acted between the handoff and this thread (stop,
                # delete, a manual relaunch that started, or a config edit,
                # which may point the resume at another run's checkpoint) →
                # stand down, like ``_schedule_auto_resume``'s ``_fire``.
                with self._lock:
                    parked = job.status == JobStatus.STOPPED and job.finished_at is None
                    owned = parked and job.config is config
                if not owned:
                    logger.info(
                        "rebuild_restart_cancelled", job_id=job_id, status=str(job.status),
                        config_changed=job.config is not config,
                    )
                    if parked:
                        # Still the run that exited for the rebuild, its config
                        # edited: it ends here, as a stop does. Under the claim,
                        # so no newer launch's tailer or state is touched.
                        self._record_stopped(job)
                    return
                self.restart_job(job_id, fresh=False)
        except Exception as e:
            logger.error("rebuild_restart_failed", job_id=job_id, error=str(e))
            self._fail_stranded_rebuild(job_id, f"Adaptive rebuild relaunch failed: {e}")
            # Never strand the queue on a relaunch that blew up (mirrors
            # ``_schedule_auto_resume``).
            try:
                self.schedule_advance_queue()
            except Exception:
                pass

    def _fail_stranded_rebuild(self, job_id: str, error: str) -> None:
        """Mark a job FAILED when its rebuild relaunch never got off the ground.

        Only touches a job STILL parked in the STOPPED state
        :meth:`_restart_for_rebuild` left it in — past that point
        ``restart_job``/``start_job`` own the record and ``start_job``'s own
        failure path already marks it FAILED with the reason.

        Written out rather than routed through ``_handle_exit_message`` because
        that handler deliberately refuses to overwrite a STOPPED job (it
        protects user stops), which is precisely the state to be corrected
        here. Without this the run sat STOPPED with no error and no broadcast:
        a run that vanished from the UI for no stated reason.
        """
        job = self.get_job(job_id)
        if not job or job.status != JobStatus.STOPPED:
            return
        with self._lock:
            job.status = JobStatus.FAILED
            job.error = error
            job.finished_at = time.time()
            job.pid = None
            self._processes.pop(job.id, None)
        self._persist_status(
            job_id, "failed", error=error, finished_at=job.finished_at,
        )
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                event_manager.broadcast("job_update", job.model_dump()),
                self._loop,
            )

    def _reset_job_log_state(self, job: Job) -> None:
        """Rotate the job's log file + drop its tailer offset.

        The trainer writes ``job_log.jsonl`` in append mode, and the
        tailer persists its byte offset in ``job_log.jsonl.offset``.
        On restart of a finished/failed job, those files contain the
        previous run's terminal ``exit`` message — if the next tailer
        starts from a stale or pre-exit offset (which happens across a
        backend restart, where the in-memory tailer state is gone but
        the on-disk offset survives) it re-dispatches that exit and
        immediately marks the restarted job FAILED with the prior
        run's error. Rotate the log (so the previous run's logs stay
        available for forensics) and delete the offset so the new
        tailer starts at byte 0 of an empty file.
        """
        output_dir = self._get_job_output_dir(job)
        log_path = os.path.join(output_dir, LOG_FILENAME)
        offset_path = log_path + ".offset"

        if os.path.exists(log_path):
            ts = time.strftime("%Y%m%d-%H%M%S")
            rotated = os.path.join(output_dir, f"job_log.{ts}.jsonl")
            try:
                os.replace(log_path, rotated)
                logger.info(
                    "job_log_rotated_for_restart",
                    job_id=job.id, rotated_to=rotated,
                )
            except OSError as e:
                logger.warning(
                    "job_log_rotate_failed",
                    job_id=job.id, error=str(e),
                )

        if os.path.exists(offset_path):
            try:
                os.remove(offset_path)
            except OSError as e:
                logger.warning(
                    "job_log_offset_remove_failed",
                    job_id=job.id, error=str(e),
                )

    # ── Sampling Pause ──────────────────────────────────────────────────

    SAMPLING_PAUSED_FILENAME = "sampling_paused"

    def _sampling_flag_path(self, job: Job) -> str:
        """Return the path to the sampling_paused flag file for a job."""
        output_dir = self._get_job_output_dir(job)
        return os.path.join(output_dir, self.SAMPLING_PAUSED_FILENAME)

    def pause_sampling(self, job_id: str) -> None:
        """Create a flag file that tells the trainer to skip sampling."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")

        flag_path = self._sampling_flag_path(job)
        os.makedirs(os.path.dirname(flag_path), exist_ok=True)
        with open(flag_path, "w") as f:
            f.write("")
        logger.info("sampling_paused", job_id=job_id, flag_path=flag_path)

    def resume_sampling(self, job_id: str) -> None:
        """Remove the sampling_paused flag file to re-enable sampling."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")

        flag_path = self._sampling_flag_path(job)
        try:
            if os.path.exists(flag_path):
                os.remove(flag_path)
        except OSError:
            pass
        logger.info("sampling_resumed", job_id=job_id)

    def is_sampling_paused(self, job_id: str) -> bool:
        """Check if sampling is paused for a job."""
        job = self.get_job(job_id)
        if not job:
            return False
        return os.path.exists(self._sampling_flag_path(job))

    # ── Sampling Cadence Override ────────────────────────────────────────

    SAMPLING_CADENCE_FILENAME = "sampling_cadence"

    def _sampling_cadence_path(self, job: Job) -> str:
        """Return the path to the sampling_cadence override file for a job."""
        output_dir = self._get_job_output_dir(job)
        return os.path.join(output_dir, self.SAMPLING_CADENCE_FILENAME)

    def set_sampling_cadence(self, job_id: str, interval: int) -> None:
        """Write a cadence override file so the trainer changes its sampling interval at runtime."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")

        cadence_path = self._sampling_cadence_path(job)
        os.makedirs(os.path.dirname(cadence_path), exist_ok=True)
        with open(cadence_path, "w") as f:
            f.write(str(interval))
        logger.info("sampling_cadence_set", job_id=job_id, interval=interval)

    def get_sampling_cadence(self, job_id: str) -> int | None:
        """Read the cadence override file. Returns None if no override is active."""
        job = self.get_job(job_id)
        if not job:
            return None

        cadence_path = self._sampling_cadence_path(job)
        if not os.path.exists(cadence_path):
            return None
        try:
            with open(cadence_path) as f:
                return int(f.read().strip())
        except (ValueError, OSError):
            return None


# Global instance
job_manager = JobManager()
