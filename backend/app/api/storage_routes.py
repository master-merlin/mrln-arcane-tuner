"""Storage routes: training run folders, their checkpoints, and preset cleanup.

Scans and deletes walk folders of many gigabytes, so they run on this
module's own small executor, never on the shared default executor every
``asyncio.to_thread`` call in the app draws from: a slow disk here must not
starve unrelated requests (ARCHITECTURE D10.7). At most four requests are in
flight (more answer 503 at once instead of queueing), and one apply at a time
(a second answers 409).
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.schemas.storage_schemas import (
    CleanupRequest,
    CleanupResult,
    StorageRunDetail,
    StorageRunList,
)
from app.core.job_manager import JobConflictError
from app.core.run_storage import service
from app.core.run_storage.planner import PresetUnavailable

router = APIRouter()

_storage_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="run-storage")
_in_flight = threading.BoundedSemaphore(4)
_apply_lock = threading.Lock()


class StorageBusy(HTTPException):
    """Every slot is taken: refused before any work, so the client may ask again."""

    error_code = "STORAGE_BUSY"

    def __init__(self) -> None:
        super().__init__(status_code=503, detail="Storage is busy; try again shortly")


class CleanupRunning(HTTPException):
    """A second apply: refused before it starts, so the client may ask again."""

    error_code = "STORAGE_CLEANUP_RUNNING"

    def __init__(self) -> None:
        super().__init__(status_code=409, detail="another storage cleanup is running; try again when it ends")


def get_job_manager():
    """The job manager the routes act on (a seam for tests)."""
    from app.core.job_manager import job_manager

    return job_manager


async def _run(fn, *args, **kwargs) -> Any:  # noqa: ANN001
    """Run ``fn`` on the storage executor in one in-flight slot.

    The slot belongs to the executor's future: it is freed when that future
    is done (the work ended, or it was cancelled while still queued), never
    when the awaiting request is: a cancelled request leaves started work
    running.
    """
    if not _in_flight.acquire(blocking=False):
        raise StorageBusy
    try:
        work = _storage_executor.submit(partial(fn, *args, **kwargs))
    except BaseException:
        _in_flight.release()  # never submitted: nothing else frees the slot
        raise
    work.add_done_callback(lambda _done: _in_flight.release())
    return await asyncio.wrap_future(work)


@router.get("/storage/runs", response_model=StorageRunList)
async def list_runs(dataset: str | None = None, sizes: bool = False):
    """Every run folder a job resolves to; ``dataset`` keeps runs trained on it,
    ``sizes`` measures each run's checkpoints."""
    return await _run(service.list_runs, dataset, manager=get_job_manager(), sizes=sizes)


@router.get("/storage/runs/{run_id}", response_model=StorageRunDetail)
async def run_detail(run_id: str):
    """A run's checkpoint folders and step weights, with sizes and presets."""
    try:
        return await _run(service.run_detail, run_id, manager=get_job_manager())
    except KeyError:
        raise HTTPException(status_code=404, detail="Run not found")
    except service.InventoryError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


def _locked_apply(**kwargs) -> dict:
    if not _apply_lock.acquire(blocking=False):
        raise CleanupRunning
    try:
        return service.cleanup_run(**kwargs)
    finally:
        _apply_lock.release()


@router.post("/storage/runs/{run_id}/cleanup", response_model=CleanupResult)
async def cleanup_run(run_id: str, request: CleanupRequest):
    """Preview (``dry_run``) or apply a retention preset, or a named selection, to a run folder."""
    fn = service.cleanup_run if request.dry_run else _locked_apply
    try:
        return await _run(
            fn,
            run_id=run_id,
            preset=request.preset,
            manager=get_job_manager(),
            every_n=request.every_n,
            dry_run=request.dry_run,
            confirm_delete=request.confirm_delete,
            plan_token=request.plan_token,
            names=request.names,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Run not found")
    except PresetUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except (service.PlanChanged, service.InventoryError, JobConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
