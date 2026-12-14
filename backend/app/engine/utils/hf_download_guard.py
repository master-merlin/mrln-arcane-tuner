"""Killable, stall-detected, retried HuggingFace Hub downloads.

WHY: ``snapshot_download``/``hf_hub_download`` run in-process with no stall
detection. A wedged socket/SSL/proxy read blocks indefinitely, and Python
threads cannot be killed — a hung in-process download is un-abortable
regardless of ``HF_HUB_DOWNLOAD_TIMEOUT`` edge cases. This module instead
runs the actual transfer in a CHILD PROCESS (``hf_fetch_worker``), so a
stalled attempt CAN be killed outright, watches on-disk cache growth as the
stall signal, and retries a bounded number of times before raising loudly.

TWO CALLERS, ONE PRIMARY PATH: this guard is reached from
``ModelPathResolver._resolve_hf`` in two different processes —
  1. The API process, via ``job_manager._preflight_download`` (best-effort;
     failures there are swallowed, but the job's status_label is updated so
     the UI doesn't linger — see ``job_manager._preflight_download``).
  2. The DETACHED TRAINER subprocess. THIS is the primary path: the
     originally reported stall lived here — the trainer survives backend
     restarts (crash recovery re-attaches to its PID), so a hang inside it is
     invisible and permanent without this guard. The trainer has NO event
     loop and NO WS bridge (``download_progress.schedule_emit_from_thread``
     is a no-op there). This module must not assume either exists — and it
     doesn't: it never calls any WS-emit helper, only the pure
     filesystem-probing helpers (``_repo_cache_dir`` / ``_on_disk_bytes``,
     plain ``os.scandir`` — no asyncio, no loop lookup). The progress-UX
     wrapper (``with_progress`` / ``snapshot_byte_progress``) lives in the
     PARENT (``_resolve_hf``), one layer further out, and is a no-op-safe
     best-effort layer independent of this module.

KNOWN, ACCEPTED REGRESSION: with the transfer happening in a child process,
the parent's ``_capture_per_file`` hook (per-file byte breakdown for the
top-bar's file list) can't observe the child's tqdm — the ``files`` list in
progress payloads is empty for a guarded download. Aggregate bytes/percent
still work correctly because those come from polling the filesystem
(``_on_disk_bytes``), not from tqdm state.

XET FINDING (checked against ``huggingface_hub`` 1.33.0 + ``hf_xet`` 1.8.0;
an earlier note checked against hub 0.36 no longer holds): the final file
still lands in the repo's ``blobs/`` dir — ``_download_to_tmp_and_move``
hands both ``xet_get`` and ``http_get`` a per-process
``<blob>.<random8hex>.incomplete`` path there — but hf_xet first fetches and
caches chunks and shards under its own cache dir
(``huggingface_hub.constants.HF_XET_CACHE``: ``$HF_XET_CACHE``, else
``$HF_HOME/xet``), and for minutes at a time nothing reaches ``blobs/``. A
probe that scans only ``blobs/`` killed healthy MOSS-Image-Base downloads
3/3. The default probe therefore also takes a recursive signature of the xet
cache (``_tree_signature``) — no need to force ``HF_HUB_DISABLE_XET=1``. The
repo part keeps the newest blob mtime (``_newest_mtime`` /
``_dir_signature``) so same-size positional writes still count as activity.

PARTIALS (hub 1.x): the random suffix means a new attempt never resumes an
earlier attempt's ``.incomplete`` file, and hub deletes it only in a
``finally`` that a killed child never runs. After a stall kill the guard
removes the ``.incomplete`` files that attempt created
(``_remove_new_partials``); a pre-existing one (from before the attempt
started) is left alone. A partial another process created DURING the attempt
is indistinguishable by name and is removed too; that is accepted because a
stall kill only fires after nothing in ``blobs/`` changed for the whole stall
window, so such a writer has been idle that long as well. What survives a kill is the
completed blobs and the xet chunk cache, which the next attempt reuses.

Design: ``spawn_fn`` / ``probe_bytes_fn`` / ``poll_interval_s`` / ``clock``
are all injectable with production defaults, so tests exercise the
retry/stall state machine against real (but tiny) child processes instead of
mocking ``subprocess`` — see ``app/engine/tests/test_hf_download_guard.py``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import structlog

from app.core.proc_utils import drain_pipes, kill_process

logger = structlog.get_logger(__name__)

# ── Config knobs ────────────────────────────────────────────────────────
# Env-overridable, read at CALL time (not import time) so tests can tweak
# them per-test via monkeypatch.setenv without import-order games.

DEFAULT_STALL_TIMEOUT_S = 180.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_S: tuple[float, ...] = (5.0, 15.0)
DEFAULT_POLL_INTERVAL_S = 1.0

_ENV_STALL_TIMEOUT_S = "MRLN_HF_STALL_TIMEOUT_S"
_ENV_MAX_ATTEMPTS = "MRLN_HF_DOWNLOAD_ATTEMPTS"


def _env_stall_timeout_s() -> float:
    try:
        return float(os.environ.get(_ENV_STALL_TIMEOUT_S, DEFAULT_STALL_TIMEOUT_S))
    except (TypeError, ValueError):
        return DEFAULT_STALL_TIMEOUT_S


def _env_max_attempts() -> int:
    try:
        return int(os.environ.get(_ENV_MAX_ATTEMPTS, DEFAULT_MAX_ATTEMPTS))
    except (TypeError, ValueError):
        return DEFAULT_MAX_ATTEMPTS


@dataclass
class _AttemptOutcome:
    ok: bool
    path: Optional[str] = None
    reason: str = ""  # "stalled" | "error" — meaningful only when not ok
    detail: str = ""


def _backend_root() -> str:
    """Backend root dir, derived from ``__file__`` so the worker command
    resolves whether the guard runs in the API process or a detached trainer
    subprocess launched with a different cwd (mirrors
    ``StandardPlugin.start_training``'s own ``backend_root`` derivation)."""
    current_file = os.path.abspath(__file__)
    # up 4: utils -> engine -> app -> backend
    return os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
    )


def _default_child_env() -> dict:
    """Child env for the worker subprocess.

    The ``os.environ.setdefault(...)`` calls at the top of ``model_utils.py``
    (and ``hf_fetch_worker.py``) only take effect IN the process that runs
    them — a fresh child does not inherit a parent module's import-time side
    effects, only the environment dict we hand it. So we set the same
    Windows-symlink workaround here too (defense-in-depth: the worker module
    also sets these itself before importing ``huggingface_hub``), plus a
    defensive default download timeout and a quiet stdout (only the resolved
    path should appear there — see ``hf_fetch_worker``'s stdout contract).
    """
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return env


def _make_default_spawn(
    repo_id: str, filename: Optional[str], revision: Optional[str],
) -> Callable[[], "subprocess.Popen[str]"]:
    """Build the production ``spawn_fn``: a fresh ``hf_fetch_worker`` child
    per call, so a retried attempt gets a brand-new process."""
    payload = json.dumps({
        "repo_id": repo_id, "filename": filename, "revision": revision,
    })
    backend_root = _backend_root()

    def _spawn() -> "subprocess.Popen[str]":
        cmd = [sys.executable, "-u", "-m", "app.engine.utils.hf_fetch_worker"]
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            cmd,
            cwd=backend_root,
            env=_default_child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=creationflags,
        )
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
        except Exception:
            # A failed stdin write shouldn't crash the guard — the worker
            # will fail fast on empty/partial stdin and the normal
            # error-and-retry path below handles it.
            pass
        finally:
            # The payload is one-shot: close our end so the worker's
            # ``sys.stdin.read()`` sees EOF, then DROP the closed pipe
            # object. A closed file left on ``proc.stdin`` is a POSIX trap:
            # CPython's ``Popen.communicate()`` flushes ``self.stdin``
            # whenever it is truthy (subprocess.py, POSIX ``_communicate``:
            # ``if self.stdin and not self._communication_started:
            # self.stdin.flush()``) and a closed TextIOWrapper raises
            # ``ValueError: I/O operation on closed file``. Windows'
            # threaded ``_communicate`` only closes it again (a no-op), so
            # the trap was invisible on the dev box and live in Docker
            # (CI run 33687356291). ``None`` is what Popen itself holds
            # when stdin is not a pipe, so every consumer — communicate,
            # wait, kill, ``__exit__`` — skips it.
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            proc.stdin = None
        return proc

    return _spawn


def _newest_mtime(repo_cache_dir: Optional[str]) -> float:
    """Newest mtime of any file in the repo's ``blobs/`` dir, or 0.0.

    Companion signal to ``_on_disk_bytes`` for the stall watchdog: a
    PREALLOCATING writer (e.g. a downloader that reserves the full file size
    up front, then fills it with positional writes — a plausible hf_xet
    pattern that on-disk *size* alone would misread as frozen) keeps bumping
    the file's mtime on every write even though the directory's byte total
    stopped moving. Treating a newer mtime as activity prevents a false
    stall-kill on such writers."""
    if not repo_cache_dir:
        return 0.0
    blobs = os.path.join(repo_cache_dir, "blobs")
    newest = 0.0
    try:
        with os.scandir(blobs) as it:
            for entry in it:
                try:
                    if entry.is_file(follow_symlinks=False):
                        newest = max(newest, entry.stat().st_mtime)
                except OSError:
                    continue
    except OSError:
        return 0.0
    return newest


def _dir_signature(repo_cache_dir: Optional[str]) -> tuple[int, float]:
    """Progress signature for a repo cache dir: ``(bytes, newest_mtime)``.

    The watchdog treats ANY signature change as activity, so this covers
    append writers (bytes grow), etag restarts (bytes shrink), and
    preallocating/high-offset writers (bytes frozen, mtime moves)."""
    from app.api.events.download_progress import _on_disk_bytes

    return (_on_disk_bytes(repo_cache_dir), _newest_mtime(repo_cache_dir))


def _xet_cache_dir() -> Optional[str]:
    """hf_xet's own cache dir (``huggingface_hub.constants.HF_XET_CACHE``:
    ``$HF_XET_CACHE``, else ``$HF_HOME/xet``), read at call time, or None."""
    try:
        from huggingface_hub import constants

        return constants.HF_XET_CACHE
    except Exception:
        return None


def _tree_signature(root: Optional[str]) -> tuple[int, int, float]:
    """``(file count, bytes, newest mtime)`` of every file under *root*,
    recursively; ``(0, 0, 0.0)`` when it is missing. hf_xet nests its chunk
    and shard caches in subdirectories, so a flat scan would miss them."""
    count, total, newest = 0, 0, 0.0
    if not root:
        return count, total, newest
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                st = os.stat(os.path.join(dirpath, name))
            except OSError:
                continue
            count += 1
            total += st.st_size
            newest = max(newest, st.st_mtime)
    return count, total, newest


def _make_default_probe(repo_id: str) -> Callable[[], object]:
    """Build the production 'cache-dir prober' for *repo_id*.

    Returns the repo's ``_dir_signature`` (on-disk bytes reused from the
    download-progress poller + newest blob mtime) together with the xet
    cache's ``_tree_signature``; the watchdog only ever compares consecutive
    probe values for equality, so any equatable return type works — tests
    inject plain byte-count probes. The xet cache is shared by every repo,
    so another process's xet download also reads as activity here: a missed
    stall costs one more timeout, a false one kills a healthy download."""
    from app.api.events.download_progress import _repo_cache_dir

    cache_dir = _repo_cache_dir(repo_id)
    xet_dir = _xet_cache_dir()

    def _probe() -> tuple[tuple[int, float], tuple[int, int, float]]:
        return _dir_signature(cache_dir), _tree_signature(xet_dir)

    return _probe


def _partials(repo_cache_dir: Optional[str]) -> set[str]:
    """Names of the ``*.incomplete`` files in the repo's ``blobs/`` dir."""
    if not repo_cache_dir:
        return set()
    try:
        with os.scandir(os.path.join(repo_cache_dir, "blobs")) as it:
            return {e.name for e in it if e.name.endswith(".incomplete")}
    except OSError:
        return set()


def _remove_new_partials(repo_cache_dir: Optional[str], before: set[str]) -> None:
    """Remove the ``*.incomplete`` files a killed attempt left behind: those
    in ``blobs/`` now that were not there before it started. Complete blobs
    and partials that predate the attempt are never touched. A partial another
    process opened during the attempt is removed as well (names can't tell
    them apart); it has been as idle as the killed child for the whole stall
    window, or the kill would not have fired. A file that cannot be removed
    (still open elsewhere) is logged and left."""
    for name in sorted(_partials(repo_cache_dir) - before):
        path = os.path.join(repo_cache_dir or "", "blobs", name)
        try:
            os.remove(path)
        except OSError as exc:
            logger.warning("hf_guarded_download_partial_kept", path=path, error=str(exc))


# Pipe draining and child killing are shared with the ffmpeg runner, which has
# the identical deadlock exposure — see app/core/proc_utils.py for why an
# undrained pipe wedges the parent. WHY IT MATTERS HERE SPECIFICALLY: a chatty
# child (tqdm bars when the user env sets HF_HUB_DISABLE_PROGRESS_BARS=0 — our
# setdefault respects an explicit value — or urllib3 retry warnings on exactly
# the flaky networks this guard targets) that blocks on a full pipe stops
# growing the on-disk cache, and the stall watchdog would kill a perfectly
# healthy download.
_drain_pipes = drain_pipes
_kill = kill_process


def _run_one_attempt(
    *,
    spawn: Callable[[], "subprocess.Popen[str]"],
    probe: Callable[[], object],
    stall_timeout_s: float,
    poll_interval_s: float,
    clock: Callable[[], float],
) -> _AttemptOutcome:
    """Spawn one child, watch it to completion or stall-kill it.

    Activity = the probe value CHANGED since the last sample (any change,
    not just growth: an etag change deletes a large partial blob and
    restarts the transfer, so a shrink is full-speed progress — a
    high-water-mark check would starve the restarted transfer of timer
    resets until it re-earned the old byte count and falsely kill it), or
    the child exited (a natural exit is handled below, not treated as a
    stall). Metadata/etag phases that touch nothing on disk are covered
    simply by ``stall_timeout_s`` being generous (default 180s).

    The child's stdout/stderr pipes are actively drained the whole time
    (see ``_PipeTail``) so a chatty child can never wedge itself on pipe
    backpressure and get misread as stalled.
    """
    proc = spawn()
    tail_out, tail_err = _drain_pipes(proc)
    try:
        last_sig = probe()
    except Exception:
        last_sig = None
    last_activity_t = clock()

    try:
        while True:
            if proc.poll() is not None:
                break
            now = clock()
            try:
                cur_sig = probe()
            except Exception:
                cur_sig = last_sig
            if cur_sig != last_sig:
                last_sig = cur_sig
                last_activity_t = now
            elif now - last_activity_t >= stall_timeout_s:
                _kill(proc)
                # Surface the child's own last words. The natural-exit path
                # below reads the tails; the stall path used to discard them
                # and report a bare "no on-disk activity", hiding the actual
                # cause (401, proxy refusal, DNS) behind a generic stall.
                err = (tail_err.text() if tail_err else "").strip()
                detail = "no on-disk activity"
                if err:
                    detail = f"{detail}; last stderr: {err[-500:]}"
                return _AttemptOutcome(ok=False, reason="stalled", detail=detail)
            time.sleep(poll_interval_s)

        stdout = tail_out.text() if tail_out else ""
        stderr = tail_err.text() if tail_err else ""

        if proc.returncode == 0:
            lines = [ln for ln in (stdout or "").splitlines() if ln.strip()]
            if not lines:
                return _AttemptOutcome(
                    ok=False, reason="error",
                    detail="worker exited 0 but printed no path",
                )
            return _AttemptOutcome(ok=True, path=lines[-1].strip())

        detail = (stderr or stdout or "").strip() or f"exit code {proc.returncode}"
        return _AttemptOutcome(ok=False, reason="error", detail=detail)
    finally:
        # Belt-and-braces: never leak a child if something above raised.
        if proc.poll() is None:
            _kill(proc)


def download_with_stall_guard(
    *,
    repo_id: str,
    filename: Optional[str] = None,
    revision: Optional[str] = None,
    stall_timeout_s: Optional[float] = None,
    max_attempts: Optional[int] = None,
    backoff_s: Sequence[float] = DEFAULT_BACKOFF_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    clock: Callable[[], float] = time.monotonic,
    spawn_fn: Optional[Callable[[], "subprocess.Popen[str]"]] = None,
    probe_bytes_fn: Optional[Callable[[], object]] = None,
) -> str:
    """Download *repo_id* (a full snapshot, or a single *filename*) killably.

    Runs the actual ``snapshot_download``/``hf_hub_download`` call in a child
    process (``hf_fetch_worker``) so a wedged transfer CAN be aborted —
    Python threads cannot be killed, so an in-process call is un-abortable.
    Polls an on-disk progress signature (``probe_bytes_fn`` — by default
    the repo's ``(bytes, newest blob mtime)`` plus a signature of the xet
    cache; ANY change counts as activity, covering growth, etag-restart
    shrinks, and same-size preallocated writes); a child with no on-disk
    activity for ``stall_timeout_s`` is killed and the attempt retried (up
    to ``max_attempts``, with a short backoff between attempts). A killed
    attempt's in-flight ``.incomplete`` files are not resumable in hub 1.x;
    completed blobs and the xet chunk cache are kept and reused by the
    next attempt.

    ``stall_timeout_s`` / ``max_attempts`` default from the
    ``MRLN_HF_STALL_TIMEOUT_S`` / ``MRLN_HF_DOWNLOAD_ATTEMPTS`` env vars (read
    at CALL time, not import time) when omitted.

    ``spawn_fn`` / ``probe_bytes_fn`` / ``poll_interval_s`` / ``clock`` are
    injectable (production defaults: a real ``hf_fetch_worker`` child +
    on-disk cache-dir probing + 1s polling + ``time.monotonic``) — tests
    supply tiny stub child processes and fake probes to exercise the retry
    and stall-detection state machine quickly and without network.

    Raises ``RuntimeError`` naming the repo, attempts, and (for a stall) the
    timeout once every attempt is exhausted.
    """
    timeout = stall_timeout_s if stall_timeout_s is not None else _env_stall_timeout_s()
    attempts_total = max_attempts if max_attempts is not None else _env_max_attempts()
    if attempts_total < 1:
        attempts_total = 1

    spawn = spawn_fn or _make_default_spawn(repo_id, filename, revision)
    probe = probe_bytes_fn or _make_default_probe(repo_id)
    from app.api.events.download_progress import _repo_cache_dir

    repo_dir = _repo_cache_dir(repo_id)

    last_reason = "error"
    last_detail = ""
    for attempt in range(1, attempts_total + 1):
        logger.info(
            "hf_guarded_download_attempt", repo=repo_id, filename=filename,
            attempt=attempt, max_attempts=attempts_total,
        )
        partials_before = _partials(repo_dir)
        outcome = _run_one_attempt(
            spawn=spawn, probe=probe, stall_timeout_s=timeout,
            poll_interval_s=poll_interval_s, clock=clock,
        )
        if outcome.ok:
            return outcome.path  # type: ignore[return-value]
        if outcome.reason == "stalled":
            _remove_new_partials(repo_dir, partials_before)

        last_reason, last_detail = outcome.reason, outcome.detail
        logger.warning(
            "hf_guarded_download_attempt_failed", repo=repo_id, filename=filename,
            attempt=attempt, max_attempts=attempts_total,
            reason=last_reason, detail=last_detail[:300],
        )
        if attempt < attempts_total and backoff_s:
            wait_s = backoff_s[min(attempt - 1, len(backoff_s) - 1)]
            if wait_s:
                time.sleep(wait_s)

    if last_reason == "stalled":
        raise RuntimeError(
            f"HF download stalled: no progress for {timeout:.0f}s on attempt "
            f"{attempts_total}/{attempts_total} for '{repo_id}' — check "
            "network/proxy; completed files and the xet chunk cache are kept "
            "for the next try"
        )
    raise RuntimeError(
        f"HF download failed for '{repo_id}' after {attempts_total} attempts: "
        f"{last_detail}"
    )
