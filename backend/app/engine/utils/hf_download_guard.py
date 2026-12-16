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
     filesystem-probing helpers (plain ``os.listdir`` / ``os.stat`` — no
     asyncio, no loop lookup). The progress-UX
     wrapper (``with_progress`` / ``snapshot_byte_progress``) lives in the
     PARENT (``_resolve_hf``), one layer further out, and is a no-op-safe
     best-effort layer independent of this module.

KNOWN, ACCEPTED REGRESSION: with the transfer happening in a child process,
the parent's ``_capture_per_file`` hook (per-file byte breakdown for the
top-bar's file list) can't observe the child's tqdm — the ``files`` list in
progress payloads is empty for a guarded download. Aggregate bytes/percent
come from the parent's own filesystem poll (``download_progress``), not
from tqdm state; that poll is not this module's.

XET FINDING (checked against ``huggingface_hub`` 1.33.0 + ``hf_xet`` 1.8.0):
``_download_to_tmp_and_move`` hands both ``xet_get`` and ``http_get`` a
per-process ``<blob>.<random8hex>.incomplete`` path in the repo's ``blobs/``
dir, and hf_xet writes straight into it; in the downloads checked, its own
cache dir (``huggingface_hub.constants.HF_XET_CACHE``: ``$HF_XET_CACHE``,
else ``$HF_HOME/xet``) moved only by the log lines it appends there. Healthy
downloads used to be stall-killed because the probe read ``blobs/`` through
``os.scandir``'s cached directory-entry stat, which on Windows (NTFS) keeps
the size and mtime a file had when it was opened for as long as the writer
holds it open: a growing partial looked frozen. POSIX ``scandir`` stats are
real, so Linux never saw it. The default probe therefore takes a fresh
``os.stat`` of every partial, together with the set of blob names, so a
partial completing into a blob also counts (``_blobs_signature``), and, as a
second signal, the newest log file in the xet cache's ``logs/`` dir
(``_xet_log_signature``), which covers a writer that buffers before it
writes — no need to force ``HF_HUB_DISABLE_XET=1``.

PARTIALS (hub 1.x): the random suffix means a new attempt never resumes an
earlier attempt's ``.incomplete`` file, and hub deletes it only in a
``finally`` that a killed child never runs, so dead partials piled up in
``blobs/``. Hub holds ``<hub cache>/.locks/<repo folder>/<blob>.lock`` for a
blob's whole download, so the lock, not the file's age or a failed remove
(which succeeds on Linux even while the file is open), tells a live partial
from a dead one. Before the first attempt and after each failed attempt
(stalled or error) the guard removes every partial whose lock file exists
and no process holds it, this run's and earlier runs' alike
(``_sweep_partials``); no lock file (a killed child leaves its own behind),
a held lock, a lock that cannot be judged, or a failed remove keeps the
partial. What survives a kill is the completed blobs, which the next
attempt reuses.

Design: ``spawn_fn`` / ``probe_bytes_fn`` / ``poll_interval_s`` / ``clock``
are all injectable with production defaults, so tests exercise the
retry/stall state machine against real (but tiny) child processes instead of
mocking ``subprocess`` — see ``app/engine/tests/test_hf_download_guard.py``.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence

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
# How long the sweep after a stall kill waits, once, for held blob locks: on Windows a
# venv's python.exe is a launcher, and the killed interpreter behind it drops
# its locks only shortly after the launcher is reaped.
KILLED_LOCK_WAIT_S = 2.0
# How long after the last data change (a blob name, or a partial's size or
# mtime) xet log lines alone still count as activity. The xet logs are shared
# by every process, so another download's logging must not keep a stalled
# child alive forever: past this span only data changes reset the stall timer.
XET_LOG_ONLY_GRACE_S = 300.0
# How often that sweep retries the locks still held during its one wait.
_LOCK_RETRY_S = 0.05
# Any name with this suffix counts toward the watchdog's activity, while the
# sweep removes only hub 1.x's own partial name, ``<etag>.<8hex>.incomplete``
# (``uuid4().hex[:8]`` per attempt, file_download.py). Hub names a blob by its
# etag, the X-Linked-Etag (an LFS file's sha256, 64 hex) or the git blob's
# sha1 (40 hex): a completed blob's name never has the partial's form.
_PARTIAL_SUFFIX = ".incomplete"
_PARTIAL_NAME = re.compile(r"([0-9a-f]{40}|[0-9a-f]{64})\.[0-9a-f]{8}\.incomplete")
# The watchdog's last probe value before any probe succeeded.
_NOT_SEEN = object()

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

    The cache settings (``HF_HOME``, ``HF_HUB_CACHE``, ``HF_XET_CACHE``) are
    the parent's own, never rewritten: run from the parent's cwd
    (``_make_default_spawn``), hub in the worker reads them exactly as hub in
    the parent did, and the guard only watches and cleans what that reading
    names.
    """
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return env


# Runs ``hf_fetch_worker`` as ``-m`` would from the backend root (that root as
# ``sys.path[0]``) while the child keeps the parent's cwd, against which hub
# resolves a relative cache setting: the backend root comes in as argv[1].
_WORKER_BOOTSTRAP = (
    "import sys\n"
    "sys.path[0] = sys.argv.pop(1)\n"
    "import runpy\n"
    "runpy.run_module('app.engine.utils.hf_fetch_worker', run_name='__main__', alter_sys=True)\n"
)


def _make_default_spawn(
    repo_id: str, filename: Optional[str], revision: Optional[str],
) -> Callable[[], "subprocess.Popen[str]"]:
    """Build the production ``spawn_fn``: a fresh ``hf_fetch_worker`` child
    per call, so a retried attempt gets a brand-new process, with the
    parent's cwd and cache settings (``_default_child_env``)."""
    payload = json.dumps({
        "repo_id": repo_id, "filename": filename, "revision": revision,
    })
    backend_root = _backend_root()

    def _spawn() -> "subprocess.Popen[str]":
        cmd = [sys.executable, "-u", "-c", _WORKER_BOOTSTRAP, backend_root]
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            cmd,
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


def _absolute(path: object, strict: bool = False) -> Optional[str]:
    # The deliberate exception to resolving nothing against the cwd: a cache
    # setting is resolved exactly as hub resolves its cache dir
    # (``Path(cache_dir).expanduser().resolve()``, file_download.py), against
    # the cwd (the worker's too: it keeps the parent's) and through links
    # before any ``..``, because the probe and the sweep must see the very
    # cache the worker uses. Never ``abspath``: it collapses ``..`` lexically,
    # which differs from hub after a symlink. ``strict`` raises on any lookup
    # that fails: hub's non-strict form keeps the unresolved rest of the path
    # and may then read a ``..`` lexically.
    if not isinstance(path, str):
        return None
    return str(Path(path).expanduser().resolve(strict=strict))


def _hf_cache_dir(name: str, strict: bool = False) -> Optional[str]:
    """``huggingface_hub.constants.<name>`` (``HF_HUB_CACHE`` or
    ``HF_XET_CACHE``, which hold hub's own override precedence), resolved as
    hub resolves it against this process's cwd, read at call time, or None
    when that lookup fails (with ``strict``, any lookup on the way). Only
    watched and cleaned: the worker gets the setting itself, never this."""
    try:
        from huggingface_hub import constants

        return _absolute(getattr(constants, name), strict=strict)
    except Exception:
        return None


class _Caches(NamedTuple):
    """One lookup of hub's cache roots: what one attempt's probe and sweeps
    watch. None for a root whose lookup failed: nothing of it is watched."""

    hub: Optional[str]
    xet: Optional[str]


def _resolve_caches() -> _Caches:
    """The hub and xet cache roots, one lookup each: made once per attempt."""
    return _Caches(_hf_cache_dir("HF_HUB_CACHE"), _hf_cache_dir("HF_XET_CACHE"))


def _guard_repo_dir(repo_id: str, root: Optional[str] = None) -> Optional[str]:
    """``<root>/models--<org>--<name>`` for a valid *repo_id*, or None
    (logged) when the id is invalid: it names the dir the sweep deletes in, so
    it is never built from an id hub itself would refuse. *root* is the hub
    cache of the attempt's lookup; omitted, a fresh lookup's."""
    root = root or _resolve_caches().hub
    if not root:
        return None
    try:
        from huggingface_hub.file_download import repo_folder_name

        return os.path.join(root, repo_folder_name(repo_id=repo_id, repo_type="model"))
    except Exception as exc:
        logger.warning("hf_guarded_download_repo_id_invalid", repo=repo_id, error=str(exc))
        return None


_EXTENDED = "\\\\?\\"
_EXTENDED_UNC = "\\\\?\\UNC\\"
_DIR_MAX = 247  # hub's limit for a dir: MAX_PATH less room for an 8.3 name


def _long_path(path: str, max_length: int = 255) -> str:
    """*path* in the form hub reaches it by (hub's ``as_extended_path``): on
    Windows, past *max_length* characters, its ``\\\\?\\`` extended form
    (``\\\\?\\UNC\\`` for a share), since hub writes a long cache path only
    under it and a host without long-path support finds no plain one;
    unchanged otherwise. *max_length* is 255 for a file, ``_DIR_MAX`` for a
    dir."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if len(absolute) <= max_length or absolute.startswith(_EXTENDED):
        return path
    if absolute.startswith("\\\\"):
        return _EXTENDED_UNC + absolute[2:]
    return _EXTENDED + absolute


def _short_path(path: str) -> str:
    """*path* without the extended prefix ``_long_path`` adds: what two forms
    of one path are compared by."""
    if path[:len(_EXTENDED_UNC)].upper() == _EXTENDED_UNC.upper():
        return "\\\\" + path[len(_EXTENDED_UNC):]
    if path.startswith(_EXTENDED):
        return path[len(_EXTENDED):]
    return path


def _blobs_signature(
    blobs_dir: Optional[str], seen: Optional[dict] = None,
) -> tuple[frozenset, tuple]:
    """The names in *blobs_dir* together with ``(name, size, mtime)`` of each
    ``*.incomplete`` there, from a fresh ``os.stat``: a directory listing's
    cached stat goes stale on Windows while a writer holds the file open. Any
    change counts as activity: growth, an etag restart's shrink, a same-size
    write's newer mtime, or a partial completing into a blob. A dir or file
    confirmed absent is part of the signature. A partial whose stat fails
    otherwise is no observation of it: its last reading in *seen* stands (none
    yet: it is left out), and the others still count. Only a failed listing
    raises ``OSError``: a failed read is no observation, never a change."""
    seen = {} if seen is None else seen
    try:
        names = frozenset(os.listdir(_long_path(blobs_dir, _DIR_MAX))) if blobs_dir else frozenset()
    except FileNotFoundError:
        names = frozenset()
    for gone in set(seen) - names:
        del seen[gone]
    partials = []
    for name in sorted(n for n in names if n.endswith(_PARTIAL_SUFFIX)):
        try:
            st = os.stat(_long_path(os.path.join(blobs_dir, name)))
        except FileNotFoundError:
            seen.pop(name, None)
            continue  # gone since the listing: completed or removed
        except OSError:
            if name in seen:
                partials.append(seen[name])
            continue
        seen[name] = (name, st.st_size, st.st_mtime)
        partials.append(seen[name])
    return names, tuple(partials)


def _xet_log_signature(logs_dir: Optional[str]) -> Optional[tuple[float, str, int]]:
    """``(mtime, name, size)`` of the newest file in hf_xet's ``logs/`` dir,
    from a fresh ``os.stat``, or None when there is none: only its log lines
    were seen to move in the xet cache while a download ran, and the rest of
    it is large. A read failure other than absence raises ``OSError``."""
    try:
        names = os.listdir(_long_path(logs_dir, _DIR_MAX)) if logs_dir else []
    except FileNotFoundError:
        return None
    newest = None
    for name in names:
        try:
            st = os.stat(_long_path(os.path.join(logs_dir, name)))
        except FileNotFoundError:
            continue
        sig = (st.st_mtime, name, st.st_size)
        if newest is None or sig > newest:
            newest = sig
    return newest


class ProbeSignature(NamedTuple):
    """The default probe's value: ``data`` is the repo's ``_blobs_signature``,
    ``log`` the xet cache's ``_xet_log_signature``."""

    data: tuple[frozenset, tuple]
    log: Optional[tuple[float, str, int]]


def _log_only_change(last: object, cur: object) -> bool:
    """True when two probe values differ only in their xet log signature."""
    return (isinstance(last, ProbeSignature) and isinstance(cur, ProbeSignature)
            and last.data == cur.data)


def _make_default_probe(
    repo_cache_dir: Optional[str], xet_dir: Optional[str],
) -> Callable[[], object]:
    """Build the production 'cache-dir prober' for a repo's cache dir and the
    xet cache *xet_dir*, both from the attempt's one lookup (``_Caches``).

    Returns a ``ProbeSignature``: the ``_blobs_signature`` of the repo's
    ``blobs/`` dir and the ``_xet_log_signature`` of the xet cache. The
    watchdog compares consecutive probe values for equality, so any
    equatable return type works — tests inject plain byte-count probes. The
    xet cache is shared by every repo, so another process's xet download
    also reads as activity here; that is why a change in the log signature
    alone counts only for ``XET_LOG_ONLY_GRACE_S`` after the last data
    change (``_run_one_attempt``).

    A failed read is no observation: a failed blobs listing raises, which the
    watchdog takes as an unchanged poll, so read failures count toward the
    stall; a partial that cannot be read keeps its last reading while the
    others still count; a failed log read keeps the last log signature read,
    so it neither fakes activity nor hides the data part."""
    blobs_dir = os.path.join(repo_cache_dir, "blobs") if repo_cache_dir else None
    logs_dir = os.path.join(xet_dir, "logs") if xet_dir else None
    last_log: list = [None]
    seen: dict = {}

    def _probe() -> ProbeSignature:
        data = _blobs_signature(blobs_dir, seen)
        try:
            last_log[0] = _xet_log_signature(logs_dir)
        except OSError:
            pass
        return ProbeSignature(data, last_log[0])

    return _probe


def _partials(repo_cache_dir: str) -> set[str]:
    """Names in the repo's ``blobs/`` dir that have hub 1.x's exact partial
    form (``_PARTIAL_NAME``): none when the dir does not exist yet; none,
    logged, when it cannot be read."""
    blobs = os.path.join(repo_cache_dir, "blobs")
    try:
        with os.scandir(_long_path(blobs, _DIR_MAX)) as it:
            return {e.name for e in it if _PARTIAL_NAME.fullmatch(e.name)}
    except FileNotFoundError:
        return set()
    except OSError as exc:
        logger.warning("hf_guarded_download_partials_unreadable", path=blobs, error=str(exc))
        return set()


def _sweep_target_contained(repo_cache_dir: str) -> bool:
    """True when the repo's ``blobs/`` and ``.locks/`` dirs resolve to exactly
    where they belong under the hub cache: a symlinked or junctioned repo dir
    would point the sweep at files outside the cache, so it is skipped (logged).
    Each dir is resolved strictly: only a dir confirmed absent passes unresolved
    (no ``blobs/``: nothing to sweep; no ``.locks/``: no lock held); a lookup
    that fails otherwise cannot establish containment and skips the sweep."""
    parent = os.path.dirname(repo_cache_dir)
    folder = os.path.basename(repo_cache_dir)

    def resolve(path: str) -> str:
        return _short_path(os.path.realpath(_long_path(path, _DIR_MAX), strict=True))

    try:
        root = resolve(parent)
        blobs = resolve(os.path.join(repo_cache_dir, "blobs"))
    except FileNotFoundError:
        return False  # no blobs dir yet: nothing to sweep
    except OSError as exc:
        return _sweep_skipped(repo_cache_dir, "blobs dir lookup failed", exc)
    try:
        locks = resolve(os.path.join(parent, ".locks", folder))
    except FileNotFoundError:
        locks = None
    except OSError as exc:
        return _sweep_skipped(repo_cache_dir, "locks dir lookup failed", exc)
    norm = os.path.normcase
    if norm(blobs) != norm(os.path.join(root, folder, "blobs")) or (
        locks is not None and norm(locks) != norm(os.path.join(root, ".locks", folder))
    ):
        return _sweep_skipped(repo_cache_dir, "blobs or locks dir resolves outside the hub cache")
    return True


def _sweep_skipped(repo_cache_dir: str, reason: str, exc: Optional[BaseException] = None) -> bool:
    logger.warning("hf_guarded_download_sweep_skipped", repo_dir=repo_cache_dir, reason=reason,
                   error=repr(exc) if exc else None)
    return False


def _sweep_repo_dir(repo_id: str, root: Optional[str]) -> Optional[str]:
    """The repo dir the sweep may act on, under *root*, the hub cache an
    attempt used: looked up again each time, so a root an attempt created is
    swept after it. No root dir yet: nothing to sweep. A root whose lookup
    failed, one that cannot be inspected, or one that a strict lookup made now
    does not confirm (a failed lookup, a changed setting) skips this sweep
    (logged); the download still runs."""
    if not root:
        _sweep_skipped(repo_id, "hub cache root cannot be resolved")
        return None
    try:
        if not stat.S_ISDIR(os.stat(_long_path(root, _DIR_MAX)).st_mode):
            _sweep_skipped(root, "hub cache root is not a dir")
            return None
    except FileNotFoundError:
        return None  # no root dir yet: nothing to sweep
    except OSError as exc:
        _sweep_skipped(root, "hub cache root cannot be inspected", exc)
        return None
    confirmed = _hf_cache_dir("HF_HUB_CACHE", strict=True)
    if not confirmed or os.path.normcase(confirmed) != os.path.normcase(root):
        _sweep_skipped(root, "hub cache root cannot be resolved strictly")
        return None
    return _guard_repo_dir(repo_id, root)


def _blob_etag(partial_name: str) -> str:
    """The etag of a partial's blob, the part hub locks it by. *partial_name*
    has hub 1.x's form (``_PARTIAL_NAME``); any other name raises."""
    match = _PARTIAL_NAME.fullmatch(partial_name)
    if not match:
        raise ValueError(f"not a partial's name: {partial_name!r}")
    return match.group(1)


def _blob_lock_path(repo_cache_dir: str, blob_etag: str) -> str:
    """The lock hub holds for a blob for its whole download:
    ``<hub cache>/.locks/<repo folder>/<etag>.lock``."""
    return os.path.join(
        os.path.dirname(repo_cache_dir), ".locks", os.path.basename(repo_cache_dir),
        blob_etag + ".lock",
    )


def _remove_partial(path: str) -> int:
    try:
        os.remove(_long_path(path))
    except FileNotFoundError:
        return 0  # already gone: nothing kept
    except OSError as exc:
        logger.warning("hf_guarded_download_partial_kept", path=path, error=str(exc))
        return 0
    return 1


def _sweep_one(repo_cache_dir: str, blob_etag: str, names: Sequence[str]) -> Optional[int]:
    """Remove the partials *names* of one blob if its lock file exists and no
    process holds it, trying it once: how many went, or None while the lock is
    held. The lock is taken once, and held while every partial of the blob
    goes: Windows' release unlinks the lock file, so a lock taken per partial
    would leave the later ones without it. A partial with no lock file stays:
    nothing then proves the name a dead partial (a completed blob whose
    server-given etag has the partial's form is locked under its whole name),
    so a leftover whose lock file was removed stays too, logged."""
    import filelock

    paths = [os.path.join(repo_cache_dir, "blobs", name) for name in names]
    lock_path = _long_path(_blob_lock_path(repo_cache_dir, blob_etag))

    def kept(log: Callable[..., None], **why) -> int:
        for path in paths:
            log("hf_guarded_download_partial_kept", path=path, **why)
        return 0

    try:
        os.stat(lock_path)
    except FileNotFoundError:
        return kept(logger.info, reason="no lock file")
    except OSError as exc:
        return kept(logger.warning, reason="lock unreadable", error=str(exc))
    lock = filelock.FileLock(lock_path, timeout=0)
    try:
        lock.acquire()
    except filelock.Timeout:
        return None
    except (NotImplementedError, OSError) as exc:
        return kept(logger.warning, reason="lock cannot be judged", error=repr(exc))
    try:
        return sum(_remove_partial(path) for path in paths)
    finally:
        try:
            lock.release()
        except Exception as exc:
            logger.warning("hf_guarded_download_lock_release_failed",
                           path=lock.lock_file, error=repr(exc))


def _sweep_partials(
    repo_cache_dir: Optional[str],
    lock_wait_s: float = 0.0,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Remove every partial (``_partials``) in the repo's ``blobs/`` whose blob
    lock file exists and no process holds; return how many went. Only that
    lock taken, once per blob and held while all its partials go
    (``_sweep_one``), lets a partial go; no lock file,
    a held lock, one that cannot be judged, or a failed remove keeps it,
    logged. Every lock is tried once, then the
    still-held ones are retried until ``lock_wait_s`` has passed, one wait for
    the whole sweep. A ``blobs/`` or ``.locks/`` dir that resolves outside the
    hub cache skips the sweep. Never raises."""
    if not repo_cache_dir:
        return 0
    try:
        if not _sweep_target_contained(repo_cache_dir):
            return 0
        held: dict[str, list[str]] = {}
        for name in sorted(_partials(repo_cache_dir)):
            held.setdefault(_blob_etag(name), []).append(name)
        removed, deadline = 0, clock() + lock_wait_s
        while held:
            results = {e: _sweep_one(repo_cache_dir, e, names) for e, names in held.items()}
            removed += sum(r for r in results.values() if r)
            held = {e: held[e] for e, r in results.items() if r is None}
            if not held or clock() >= deadline:
                break
            sleep(min(_LOCK_RETRY_S, max(0.0, deadline - clock())))
        for name in itertools.chain.from_iterable(held.values()):
            logger.info("hf_guarded_download_partial_kept",
                        path=os.path.join(repo_cache_dir, "blobs", name), reason="lock held")
    except Exception as exc:
        logger.warning("hf_guarded_download_sweep_failed", repo_dir=repo_cache_dir, error=repr(exc))
        return 0
    if removed:
        logger.info(
            "hf_guarded_download_partials_removed", repo_dir=repo_cache_dir, count=removed,
        )
    return removed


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
    simply by ``stall_timeout_s`` being generous (default 180s). A change of
    a ``ProbeSignature`` in its xet log part alone counts as activity only
    within ``XET_LOG_ONLY_GRACE_S`` of the last data change (or the
    attempt's start): the shared logs cannot keep a stalled child alive. A
    probe that raises is no observation: the poll counts as unchanged, so
    read failures run toward the stall, never reset it.

    The child's stdout/stderr pipes are actively drained the whole time
    (see ``_PipeTail``) so a chatty child can never wedge itself on pipe
    backpressure and get misread as stalled.
    """
    proc = spawn()
    tail_out, tail_err = _drain_pipes(proc)
    try:
        last_sig = probe()
    except Exception:
        last_sig = _NOT_SEEN
    last_activity_t = last_data_t = clock()

    try:
        while True:
            if proc.poll() is not None:
                break
            now = clock()
            try:
                cur_sig = probe()
            except Exception:
                cur_sig = last_sig  # a failed probe is no observation: an unchanged poll
            if last_sig is _NOT_SEEN:
                last_sig = cur_sig  # the first value read is the baseline, not a change
            elif cur_sig != last_sig:
                log_only = _log_only_change(last_sig, cur_sig)
                last_sig = cur_sig
                if not log_only:
                    last_data_t = now
                if not log_only or now - last_data_t < XET_LOG_ONLY_GRACE_S:
                    last_activity_t = now
            if now - last_activity_t >= stall_timeout_s:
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
    Polls an on-disk progress signature (``probe_bytes_fn`` — by default the
    repo's blob names and partials' sizes and mtimes, and the xet cache's
    newest log file; ANY change counts as activity, covering growth,
    etag-restart shrinks, and same-size preallocated writes, but log lines
    alone only within ``XET_LOG_ONLY_GRACE_S`` of the last data change); a
    child with no on-disk activity for ``stall_timeout_s`` is killed and the
    attempt retried (up to ``max_attempts``, with a short backoff between
    attempts). A failed attempt's ``.incomplete`` files are not resumable in
    hub 1.x: before the first attempt and after each failed attempt (stalled
    or error), every partial whose blob lock no process holds is removed
    (``_sweep_partials``); completed blobs are kept and reused by the next
    attempt.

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

    last_reason = "error"
    last_detail = ""
    for attempt in range(1, attempts_total + 1):
        # One cache lookup per attempt, shared by its watchdog and sweeps; the
        # worker gets the settings themselves (``_default_child_env``).
        caches = _resolve_caches()
        if attempt == 1:
            _sweep_partials(_sweep_repo_dir(repo_id, caches.hub))
        spawn = spawn_fn or _make_default_spawn(repo_id, filename, revision)
        probe = probe_bytes_fn or _make_default_probe(
            _guard_repo_dir(repo_id, caches.hub) if caches.hub else None, caches.xet,
        )
        logger.info(
            "hf_guarded_download_attempt", repo=repo_id, filename=filename,
            attempt=attempt, max_attempts=attempts_total,
        )
        outcome = _run_one_attempt(
            spawn=spawn, probe=probe, stall_timeout_s=timeout,
            poll_interval_s=poll_interval_s, clock=clock,
        )
        if outcome.ok:
            return outcome.path  # type: ignore[return-value]
        # Only a killed child's locks can outlive it for a moment; an exited
        # one has dropped them, so its sweep does not wait on held locks.
        _sweep_partials(
            _sweep_repo_dir(repo_id, caches.hub),
            lock_wait_s=KILLED_LOCK_WAIT_S if outcome.reason == "stalled" else 0.0,
        )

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
            "network/proxy; completed files are kept for the next try"
        )
    raise RuntimeError(
        f"HF download failed for '{repo_id}' after {attempts_total} attempts: "
        f"{last_detail}"
    )
