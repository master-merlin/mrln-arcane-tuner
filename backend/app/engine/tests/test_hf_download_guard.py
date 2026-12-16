"""Tests for the HF download stall guard.

``download_with_stall_guard`` runs the actual HF Hub transfer in a CHILD
PROCESS so it can be killed on a stall (Python threads/in-process socket
reads cannot be aborted). These tests exercise the retry/stall state machine
against REAL (but tiny) child processes spawned via injected ``spawn_fn`` /
``probe_bytes_fn`` callables — no mocking of ``subprocess`` itself, no
network, CPU-only, fast (test knobs keep every stall/backoff interval in the
tens-of-milliseconds range).

``TestHfFetchWorkerProtocol`` covers the worker module's own contract
in-process (no subprocess spawn needed there — it's pure function testing of
``run_download`` / ``main``).
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import os
import queue
import subprocess
import sys
import threading
import time

import filelock
import pytest

from app.core.proc_utils import kill_process
from app.engine.utils.hf_download_guard import download_with_stall_guard

# A child that waits for the test gives up after this much wall time, so a frozen clock or a
# guard that never detects a stall ends the test with a failure instead of a hang.
CHILD_WALL_DEADLINE_S = 30
WATCHDOG_EXIT = 3  # only a child's own give-up exits with it: the guard's kill never gives 3


class StepClock:
    """Virtual time for the guard: it moves only when the test's probe moves it.

    A test that races a real child against a sub-second stall timeout on the wall clock flakes
    whenever the scheduler delays the child (LANE-188). On this clock, whether the timer resets
    depends only on the sequence of probe values.
    """

    def __init__(self) -> None:
        self.t = 0.0
        self.frozen = False

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        if not self.frozen:
            self.t += dt


_END = object()


def scripted_probe(clock: StepClock, steps, measure, done, dt: float):
    """Each call runs the next step in-process (a filesystem change, or ``None`` to only
    measure), advances ``clock`` by ``dt`` and returns ``measure()``.

    The guard's first call takes its baseline, so a script starts with ``None``. After the last
    step the clock is frozen and ``done`` is created: the waiting child then exits.
    """
    it = iter(steps)

    def probe():
        step = next(it, _END)
        if step is _END:
            clock.frozen = True
            done.touch()
        else:
            if step is not None:
                step()
            clock.advance(dt)
        return measure()

    return probe


def waiting_child(done, path: str, before: str = "") -> str:
    """A child that runs ``before``, waits for ``done``, prints ``path`` and exits 0, or gives
    up after ``CHILD_WALL_DEADLINE_S`` with exit ``WATCHDOG_EXIT``."""
    return (
        "import os, sys, time\n"
        f"{before}"
        f"deadline = time.monotonic() + {CHILD_WALL_DEADLINE_S}\n"
        f"while not os.path.exists(r'{done}'):\n"
        "    if time.monotonic() > deadline:\n"
        f"        sys.stderr.write('WATCHDOG: no done after {CHILD_WALL_DEADLINE_S}s')\n"
        f"        sys.exit({WATCHDOG_EXIT})\n"
        "    time.sleep(0.01)\n"
        # safety-net print: stub child's stdout-path protocol (fixture)
        f"print('{path}')\n"
    )


class Children:
    """The guard's ``spawn_fn``: attempt n runs ``code_for(n)``; keeps every child it started."""

    def __init__(self, code_for) -> None:
        self.code_for = code_for
        self.procs: list[subprocess.Popen] = []

    def __call__(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, "-c", self.code_for(len(self.procs) + 1)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.procs.append(proc)
        return proc

    def kill_all(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def append_byte(path):
    def step():
        with open(path, "ab") as f:
            f.write(b"x")

    return step


def size_of(path):
    return lambda: path.stat().st_size if path.exists() else 0


@pytest.fixture(autouse=True)
def caches(tmp_path, monkeypatch):
    """Every test sees only fresh hub and xet caches under ``tmp_path``, returned as
    ``(hub, xet)``: the guard sweeps partials in the hub cache it resolves, so no test may
    ever resolve the operator's real one."""
    from huggingface_hub import constants

    hub_cache, xet_cache = tmp_path / "hub", tmp_path / "xet"
    hub_cache.mkdir()
    xet_cache.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub_cache))
    monkeypatch.setattr(constants, "HF_XET_CACHE", str(xet_cache))
    return hub_cache, xet_cache


def etag(tag: str, size: int = 40) -> str:
    """A blob name of hub's own form for ``tag``: 40 hex (a git sha1) or 64 (an LFS sha256)."""
    return hashlib.sha256(tag.encode()).hexdigest()[:size]


def part(tag: str, token: str, size: int = 40) -> str:
    """hub 1.x's partial name for ``tag``'s blob: ``<etag>.<8 hex>.incomplete``."""
    return f"{etag(tag, size)}.{token}.incomplete"


def repo_with_partial(
    tmp_path, name: str, content: bytes, repo: str = "sweep", locked: bool = True,
):
    """``(repo dir, file)``: ``name`` written with ``content`` in ``org/<repo>``'s ``blobs/``;
    with ``locked``, beside it the free lock file a killed hub download leaves for its blob
    (``<etag>.lock``, the name's part before its first dot)."""
    repo_dir = tmp_path / "hub" / f"models--org--{repo}"
    (repo_dir / "blobs").mkdir(parents=True, exist_ok=True)
    partial = repo_dir / "blobs" / name
    partial.write_bytes(content)
    if locked:
        lock_for(tmp_path, name.split(".")[0], repo).touch()
    return repo_dir, partial


def lock_for(tmp_path, blob: str, repo: str = "sweep"):
    """The path of hub's lock for ``blob`` of ``org/<repo>``; its dir is created."""
    locks = tmp_path / "hub" / ".locks" / f"models--org--{repo}"
    locks.mkdir(parents=True, exist_ok=True)
    return locks / f"{blob}.lock"


def default_probe(repo_id: str):
    from app.engine.utils.hf_download_guard import (
        _guard_repo_dir, _make_default_probe, _resolve_caches,
    )

    caches = _resolve_caches()
    return _make_default_probe(_guard_repo_dir(repo_id, caches.hub), caches.xet)


class StdinChild:
    """A child run from ``code`` and driven over stdin. Every wait for one of its lines and its
    teardown are bounded by ``CHILD_WALL_DEADLINE_S``; teardown escalates to a kill."""

    def __init__(self, code: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def expect(self, marker: str) -> None:
        try:
            got = self.lines.get(timeout=CHILD_WALL_DEADLINE_S)
        except queue.Empty:
            got = f"nothing within {CHILD_WALL_DEADLINE_S}s"
        assert got == marker, f"child said {got!r}, expected {marker!r}"

    def send(self) -> None:
        self.proc.stdin.write("go\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=CHILD_WALL_DEADLINE_S)
        except subprocess.TimeoutExpired:
            kill_process(self.proc)


@contextlib.contextmanager
def stdin_child(code: str):
    child = StdinChild(code)
    try:
        yield child
    finally:
        child.close()


@contextlib.contextmanager
def held_lock(lock_path):
    """A child holding ``filelock.FileLock(lock_path)``, as hub holds a blob's lock for a whole
    download, from entry until the block exits."""
    with stdin_child(
        "import os, sys, filelock\n"
        f"os.makedirs(os.path.dirname(r'{lock_path}'), exist_ok=True)\n"
        f"lock = filelock.FileLock(r'{lock_path}')\n"
        "lock.acquire()\n"
        # safety-net print: stub child's handshake on stdout (fixture)
        "print('held', flush=True)\n"
        "sys.stdin.read()\n"
        "lock.release()\n"
    ) as child:
        child.expect("held")
        yield child


class TestDefaultProbeSignature:
    def test_xet_log_new_file_changes_signature(self, caches):
        logs = caches[1] / "logs"
        logs.mkdir()
        probe = default_probe("org/sig-repo")
        before = probe()
        (logs / "xet_0001.log").write_bytes(b"started\n")
        assert probe() != before

    def test_xet_log_same_size_touch_changes_signature(self, caches):
        logs = caches[1] / "logs"
        logs.mkdir()
        log = logs / "xet_0001.log"
        log.write_bytes(b"\0" * 256)
        probe = default_probe("org/sig-repo")
        before = probe()
        t = os.stat(log).st_mtime
        os.utime(log, (t + 5, t + 5))
        assert probe() != before

    def test_unchanged_caches_keep_signature(self, caches):
        (caches[1] / "logs").mkdir()
        (caches[1] / "logs" / "xet_0001.log").write_bytes(b"c" * 128)
        probe = default_probe("org/sig-repo")
        assert probe() == probe()

    def test_xet_cache_outside_logs_is_not_walked(self, caches):
        """Only the xet cache's ``logs/`` dir is watched: its chunk cache can hold many files."""
        probe = default_probe("org/sig-repo")
        before = probe()
        chunks = caches[1] / "chunk-cache" / "0f"
        chunks.mkdir(parents=True)
        (chunks / "chunk0").write_bytes(b"c" * 128)
        assert probe() == before

    def test_partial_completing_into_blob_changes_signature(self, tmp_path):
        """hub renames a finished partial to its blob name, same size and mtime: that is
        progress, as is a blob that appears with no partial seen."""
        _, partial = repo_with_partial(tmp_path, part("nnnn", "0000abcd"), b"x" * 64, "sig-repo")
        probe = default_probe("org/sig-repo")
        before = probe()
        partial.rename(partial.parent / "nnnn")
        after_rename = probe()
        assert after_rename != before
        (partial.parent / "oooo").write_bytes(b"y")
        assert probe() != after_rename

    def test_open_writer_growth_changes_signature(self, tmp_path):
        """A partial another process holds open and appends to must read as growing.

        On Windows a directory listing's cached stat does not refresh while the writer keeps
        the file open, so a probe built on it saw a live download as frozen."""
        _, partial = repo_with_partial(tmp_path, part("dddd", "0000abcd"), b"", "sig-repo")
        with stdin_child(
            "import sys\n"
            f"f = open(r'{partial}', 'wb')\n"
            # safety-net print: stub child's handshake on stdout (fixture)
            "print('open', flush=True)\n"
            "sys.stdin.readline()\n"
            "f.write(b'x' * 1048576)\n"
            "f.flush()\n"
            # safety-net print: stub child's handshake on stdout (fixture)
            "print('wrote', flush=True)\n"
            "sys.stdin.readline()\n"
        ) as writer:
            writer.expect("open")
            probe = default_probe("org/sig-repo")
            before = probe()
            writer.send()
            writer.expect("wrote")
            after = probe()

        assert [p[:2] for p in before[0][1]] == [(partial.name, 0)]
        assert [p[:2] for p in after[0][1]] == [(partial.name, 1048576)]


class TestDownloadWithStallGuard:
    def test_stalled_child_killed_and_retried_then_raises(self):
        """A child that sleeps forever and writes nothing is killed after
        ``stall_timeout_s``, retried up to ``max_attempts`` times, and the
        final failure raises a RuntimeError naming the repo + attempts."""
        calls = {"n": 0}

        def spawn():
            calls["n"] += 1
            return subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(999)"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

        start = time.monotonic()
        with pytest.raises(RuntimeError) as exc_info:
            download_with_stall_guard(
                repo_id="org/stalled-repo",
                stall_timeout_s=0.15,
                max_attempts=3,
                backoff_s=(0.01, 0.01),
                poll_interval_s=0.03,
                spawn_fn=spawn,
                probe_bytes_fn=lambda: 0,
            )
        elapsed = time.monotonic() - start

        assert calls["n"] == 3, "must retry up to max_attempts, no more"
        assert elapsed < 5.0, "wall time must be bounded by the test knobs"
        msg = str(exc_info.value)
        assert "org/stalled-repo" in msg
        assert "3" in msg
        assert "stall" in msg.lower()

    def test_healthy_child_returns_path_no_retries(self, tmp_path):
        """A child that grows a file and exits 0 printing a path is never
        killed and the guard returns that path on the first attempt."""
        blob = tmp_path / "blob.bin"
        calls = {"n": 0}

        def spawn():
            calls["n"] += 1
            code = (
                "import pathlib\n"
                f"pathlib.Path(r'{blob}').write_bytes(b'x' * 1024)\n"
                # safety-net print: stub child's stdout-path protocol (fixture)
                "print('/resolved/healthy-path')\n"
            )
            return subprocess.Popen(
                [sys.executable, "-c", code],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

        def probe():
            return blob.stat().st_size if blob.exists() else 0

        result = download_with_stall_guard(
            repo_id="org/healthy-repo",
            stall_timeout_s=5.0,
            max_attempts=3,
            poll_interval_s=0.02,
            spawn_fn=spawn,
            probe_bytes_fn=probe,
        )

        assert result == "/resolved/healthy-path"
        assert calls["n"] == 1

    def test_stall_then_success_recovers(self, tmp_path):
        """Attempt 1 stalls (killed); attempt 2 succeeds — the guard
        recovers and returns the second attempt's path.

        On virtual time: attempt 1's probes never change and each moves the
        clock, so it is killed after a fixed number of polls; on attempt 2
        the clock is frozen and its child exits once told to."""
        done = tmp_path / "done"
        clock = StepClock()

        def code_for(attempt):
            if attempt == 1:  # silent: the guard must kill it long before it gives up
                return (
                    "import sys, time\n"
                    f"time.sleep({CHILD_WALL_DEADLINE_S})\n"
                    "sys.stderr.write('WATCHDOG: attempt 1 was never killed')\n"
                    f"sys.exit({WATCHDOG_EXIT})\n"
                )
            return waiting_child(done, "/resolved/after-retry")

        children = Children(code_for)

        def probe():
            if len(children.procs) >= 2:
                clock.frozen = True
                done.touch()
            else:
                clock.advance(0.05)
            return 0

        try:
            result = download_with_stall_guard(
                repo_id="org/flaky-repo",
                stall_timeout_s=0.15,
                max_attempts=3,
                backoff_s=(0.01,),
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=probe,
            )
        finally:
            children.kill_all()

        assert result == "/resolved/after-retry"
        assert len(children.procs) == 2
        assert children.procs[0].returncode != WATCHDOG_EXIT, "attempt 1 must end as a stall kill"

    def test_slow_but_progressing_child_not_killed(self, tmp_path):
        """A download that grows a byte every second poll is NOT killed even
        though its total run time exceeds stall_timeout_s — the stall timer
        resets on every byte of growth.

        On virtual time: each poll is 0.1s, so the gaps (0.2s) stay below the
        timeout (0.3s) and the total (2.1s) is far past it; no scheduling
        delay can stretch a gap."""
        blob, done, clock = tmp_path / "blob.bin", tmp_path / "done", StepClock()
        steps = [None] + [append_byte(blob), None] * 10
        children = Children(lambda attempt: waiting_child(done, "/resolved/slow-path"))
        try:
            result = download_with_stall_guard(
                repo_id="org/slow-repo",
                stall_timeout_s=0.3,
                max_attempts=2,
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=scripted_probe(clock, steps, size_of(blob), done, dt=0.1),
            )
        finally:
            children.kill_all()

        assert result == "/resolved/slow-path"
        assert len(children.procs) == 1, "must not have been killed/retried"

    def test_chatty_child_not_wedged_by_pipe_backpressure(self, tmp_path):
        """REGRESSION (review finding): a child that spews >1MB to stdout
        while healthily growing the cache must NOT be stall-killed.

        Without the guard actively draining the child's pipes, the OS pipe
        buffer (~4-64KB) fills, the child BLOCKS on its next write, disk
        growth stops, and the watchdog kills a perfectly healthy download —
        a chatty child is realistic (tqdm bars if the user env sets
        HF_HUB_DISABLE_PROGRESS_BARS=0, urllib3 retry warnings on exactly the
        flaky networks this guard targets). The resolved path must still
        parse as the last meaningful stdout line after ~1MB of junk.

        The activity stays the child's own: the probe reports progress until
        the child has got past its 1MB of output (``spewed``), or until
        ``CHILD_WALL_DEADLINE_S`` of wall time, after which it reports none
        and the virtual timeout kills the wedged child. A drained child gets
        there in well under a second, so the margin is about 30x."""
        spewed, done, clock = tmp_path / "spewed", tmp_path / "done", StepClock()
        before = (
            "junk = 'x' * 1023\n"
            "for _ in range(1024):\n"  # ~1MB of stdout noise
            # safety-net print: stub child's stdout noise (fixture)
            "    print(junk)\n"
            f"open(r'{spewed}', 'w').close()\n"
        )
        children = Children(lambda attempt: waiting_child(done, "/resolved/chatty-path", before))
        progress = itertools.count()
        deadline = time.monotonic() + CHILD_WALL_DEADLINE_S

        def probe():
            if spewed.exists():
                clock.frozen = True
                done.touch()
                return "spewed"
            clock.advance(0.1)
            # A healthy download grows while it prints; a wedged one stops.
            return next(progress) if time.monotonic() < deadline else "wedged"

        try:
            result = download_with_stall_guard(
                repo_id="org/chatty-repo",
                stall_timeout_s=0.5,
                max_attempts=2,
                backoff_s=(0.01,),
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=probe,
            )
        finally:
            children.kill_all()

        assert result == "/resolved/chatty-path"
        assert len(children.procs) == 1, "healthy chatty child must not be killed/retried"

    def test_shrinking_cache_is_activity_not_stall(self, tmp_path):
        """REGRESSION (review finding): a SHRINK is activity, not a stall.

        An etag change makes huggingface_hub delete a large partial
        ``*.incomplete`` blob and restart the transfer. With a
        high-water-mark growth check (``cur > last``), the restarted
        transfer would have to re-earn the old high-water byte count before
        the first timer reset — killed at stall_timeout despite full-speed
        progress, potentially eating every attempt. ANY change must reset
        the timer."""
        blob, done, clock = tmp_path / "blob.bin", tmp_path / "done", StepClock()
        blob.write_bytes(b"P" * 10240)  # pre-existing large partial
        # The baseline measures the partial (10240); then the etag change
        # discards it, and the restarted transfer grows slow but steady:
        # bytes go 10240 -> 0 -> 1..8, never re-earning the old high-water
        # mark. With change-is-activity semantics the timer resets on every
        # change; with `cur > last` it would be killed at stall_timeout.
        steps = [None, blob.unlink, None] + [append_byte(blob), None] * 8
        children = Children(lambda attempt: waiting_child(done, "/resolved/restarted-path"))
        try:
            result = download_with_stall_guard(
                repo_id="org/etag-restart-repo",
                stall_timeout_s=0.3,
                max_attempts=2,
                backoff_s=(0.01,),
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=scripted_probe(clock, steps, size_of(blob), done, dt=0.1),
            )
        finally:
            children.kill_all()

        assert result == "/resolved/restarted-path"
        assert len(children.procs) == 1, "shrink-then-grow child must not be killed"

    def test_mtime_touch_resets_stall_timer(self, tmp_path):
        """REGRESSION (review finding, xet mitigation): a same-size mtime
        touch counts as activity. A preallocating writer (potential hf_xet
        pattern) can freeze the directory's apparent byte total early while
        still writing into the file — the default probe therefore includes
        the newest blob mtime in its signature, so those writes still reset
        the stall timer. Measured through the production probe; the partial's
        lock is held, as hub holds it, so the guard's sweep leaves it."""
        # preallocated, size never changes
        _, blob = repo_with_partial(
            tmp_path, part("shard", "0000beef"), b"\0" * 4096, "prealloc-repo",
        )
        done, clock = tmp_path / "done", StepClock()
        t = os.stat(blob).st_mtime

        def touch(i):
            return lambda: os.utime(blob, (t + i, t + i))  # same size, newer mtime

        steps = [None] + [step for i in range(1, 9) for step in (touch(i), None)]
        children = Children(lambda attempt: waiting_child(done, "/resolved/prealloc-path"))
        with held_lock(lock_for(tmp_path, etag("shard"), "prealloc-repo")):
            try:
                result = download_with_stall_guard(
                    repo_id="org/prealloc-repo",
                    stall_timeout_s=0.3,
                    max_attempts=2,
                    backoff_s=(0.01,),
                    poll_interval_s=0.01,
                    clock=clock,
                    spawn_fn=children,
                    probe_bytes_fn=scripted_probe(
                        clock, steps, default_probe("org/prealloc-repo"), done, dt=0.1,
                    ),
                )
            finally:
                children.kill_all()

        assert result == "/resolved/prealloc-path"
        assert len(children.procs) == 1, "same-size mtime touches must reset the timer"

    def test_xet_log_only_writer_not_killed(self, tmp_path, caches):
        """hf_xet may write only its log lines under its own cache dir
        (``constants.HF_XET_CACHE``) while nothing new shows in the repo's
        ``blobs/``. The default probe counts that activity: a download logging
        only there, for far longer than the stall timeout, must not be killed."""
        hub_cache, xet_cache = caches
        logs = xet_cache / "logs"
        logs.mkdir()
        done, clock = tmp_path / "done", StepClock()

        def log_line(i):
            def step():
                with open(logs / "xet_0001.log", "ab") as f:
                    f.write(b"chunk %d\n" % i)

            return step

        steps = [None] + [step for i in range(10) for step in (log_line(i), None)]
        children = Children(lambda attempt: waiting_child(done, "/resolved/xet-path"))
        try:
            result = download_with_stall_guard(
                repo_id="org/xet-repo",
                stall_timeout_s=0.3,
                max_attempts=2,
                backoff_s=(0.01,),
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=scripted_probe(
                    clock, steps, default_probe("org/xet-repo"), done, dt=0.1,
                ),
            )
        finally:
            children.kill_all()

        assert result == "/resolved/xet-path"
        assert len(children.procs) == 1, "xet log writes must reset the stall timer"
        assert not (hub_cache / "models--org--xet-repo").exists()

    def test_xet_log_only_activity_is_bounded(self, tmp_path, caches, monkeypatch):
        """The xet logs are shared by every process: log lines alone count as
        activity only for ``XET_LOG_ONLY_GRACE_S`` after the last data change.
        A child whose only sign of life is log lines is killed once the grace
        and then the stall window have passed."""
        from app.engine.utils import hf_download_guard

        _, xet_cache = caches
        logs = xet_cache / "logs"
        logs.mkdir()
        monkeypatch.setattr(hf_download_guard, "XET_LOG_ONLY_GRACE_S", 0.5)
        done, clock = tmp_path / "done", StepClock()

        def log_line():
            with open(logs / "xet_0001.log", "ab") as f:
                f.write(b"chunk\n")

        steps = [None] + [log_line] * 200
        children = Children(lambda attempt: waiting_child(done, "/resolved/never"))
        try:
            with pytest.raises(RuntimeError, match="stalled"):
                download_with_stall_guard(
                    repo_id="org/xet-chatter",
                    stall_timeout_s=0.3,
                    max_attempts=1,
                    poll_interval_s=0.01,
                    clock=clock,
                    spawn_fn=children,
                    probe_bytes_fn=scripted_probe(
                        clock, steps, default_probe("org/xet-chatter"), done, dt=0.1,
                    ),
                )
        finally:
            children.kill_all()

        assert 0.5 + 0.3 <= clock.t <= 0.5 + 0.3 + 0.3, clock.t

    def test_growing_partial_keeps_log_activity_counted(self, tmp_path, caches, monkeypatch):
        """A data change renews the log-only grace: after the first grace has run out, one byte
        of growth of a partial already in the baseline lets log lines alone keep resetting the
        timer for longer than the stall window. Without the renewal the child is killed during
        those log lines; a renewal on a changed name alone would miss this growth.

        Each probe sees the step at virtual time 0.1 * n; the baseline, which already holds the
        empty partial, is at 0.1. Logs at 0.1-0.4 fall in the first grace (until 0.6), the byte
        lands at 0.6, and the logs at 0.7-1.0 span 0.4 > the 0.3 stall window, all within the
        renewed grace (until 1.1)."""
        from app.engine.utils import hf_download_guard

        hub_cache, xet_cache = caches
        logs = xet_cache / "logs"
        logs.mkdir()
        partial = hub_cache / "models--org--xet-grow" / "blobs" / part("abcd", "12345678")
        partial.parent.mkdir(parents=True)
        monkeypatch.setattr(hf_download_guard, "XET_LOG_ONLY_GRACE_S", 0.5)
        done, clock = tmp_path / "done", StepClock()

        def log_line():
            with open(logs / "xet_0001.log", "ab") as f:
                f.write(b"chunk\n")

        def create_partial():  # after the guard's first sweep, in the baseline
            partial.write_bytes(b"")

        steps = [create_partial] + [log_line] * 4 + [None, append_byte(partial)] + [log_line] * 4
        children = Children(lambda attempt: waiting_child(done, "/resolved/xet-grow"))
        try:
            result = download_with_stall_guard(
                repo_id="org/xet-grow",
                stall_timeout_s=0.3,
                max_attempts=2,
                backoff_s=(0.01,),
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=scripted_probe(
                    clock, steps, default_probe("org/xet-grow"), done, dt=0.1,
                ),
            )
        finally:
            children.kill_all()

        assert result == "/resolved/xet-grow"
        assert len(children.procs) == 1, "growth must renew the log-only grace"

    @pytest.mark.parametrize("failing", ["partial-stat", "blobs-listing", "logs-listing"])
    def test_intermittent_probe_errors_do_not_hold_off_the_stall(
        self, tmp_path, caches, monkeypatch, failing,
    ):
        """A probe read that fails is no observation: every other read failing on an
        unchanged cache must not read as a change, so the stalled child is still killed once
        the stall window passes."""
        from app.engine.utils import hf_download_guard

        hub_cache, xet_cache = caches
        (xet_cache / "logs").mkdir()
        (xet_cache / "logs" / "xet_0001.log").write_bytes(b"started\n")
        partial = hub_cache / "models--org--flaky-probe" / "blobs" / part("qqqq", "12345678")
        partial.parent.mkdir(parents=True)

        def write_partial():  # after the guard's first sweep, as the child's own download
            partial.write_bytes(b"half")

        target = {"partial-stat": partial, "blobs-listing": partial.parent,
                  "logs-listing": xet_cache / "logs"}[failing]
        real = os.stat if failing == "partial-stat" else os.listdir
        calls = itertools.count()

        def flaky(path, *args, **kwargs):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(str(target)) \
                    and next(calls) % 2:
                raise PermissionError(path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(hf_download_guard.os, "stat" if failing == "partial-stat"
                            else "listdir", flaky)
        done, clock = tmp_path / "done", StepClock()
        probe = default_probe("org/flaky-probe")
        children = Children(lambda attempt: waiting_child(done, "/resolved/never"))
        try:
            with pytest.raises(RuntimeError, match="stalled"):
                download_with_stall_guard(
                    repo_id="org/flaky-probe",
                    stall_timeout_s=0.3,
                    max_attempts=1,
                    poll_interval_s=0.01,
                    clock=clock,
                    spawn_fn=children,
                    probe_bytes_fn=scripted_probe(
                        clock, [write_partial] + [None] * 200, probe, done, dt=0.1,
                    ),
                )
        finally:
            children.kill_all()

        assert clock.t <= 0.3 + 0.3, clock.t

    def test_unreadable_partial_does_not_hide_a_growing_one(self, tmp_path, caches, monkeypatch):
        """One partial whose stat always fails (another process's file, access denied) is no
        observation of the others: a partial growing beside it, for far longer than the stall
        window, keeps the child alive."""
        from app.engine.utils import hf_download_guard

        hub_cache, _ = caches
        blobs = hub_cache / "models--org--mixed-probe" / "blobs"
        blobs.mkdir(parents=True)
        denied, growing = blobs / part("dddd", "12345678"), blobs / part("gggg", "87654321")
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(str(denied)):
                raise PermissionError(path)
            return real_stat(path, *args, **kwargs)

        def start():  # after the guard's first sweep, as two downloads' partials
            denied.write_bytes(b"other")
            growing.write_bytes(b"")

        monkeypatch.setattr(hf_download_guard.os, "stat", stat)
        done, clock = tmp_path / "done", StepClock()
        children = Children(lambda attempt: waiting_child(done, "/resolved/mixed"))
        try:
            result = download_with_stall_guard(
                repo_id="org/mixed-probe",
                stall_timeout_s=0.3,
                max_attempts=1,
                poll_interval_s=0.01,
                clock=clock,
                spawn_fn=children,
                probe_bytes_fn=scripted_probe(
                    clock, [start] + [append_byte(growing)] * 10,
                    default_probe("org/mixed-probe"), done, dt=0.1,
                ),
            )
        finally:
            children.kill_all()

        assert result == "/resolved/mixed"
        assert len(children.procs) == 1

    def test_stall_kill_removes_unheld_partials_keeps_held_and_complete(
        self, tmp_path, monkeypatch,
    ):
        """hub 1.x names each attempt's partial ``<blob>.<random8hex>.incomplete``
        and never resumes it, and a killed child never runs hub's own
        cleanup. After each stall kill (not only the last) the guard removes
        every partial whose blob lock no process holds; complete blobs and a
        partial another process started DURING the attempt, holding its lock,
        stay. The old rule (remove what appeared during the attempt) would
        have removed that one."""
        from app.engine.utils import hf_download_guard

        _, complete = repo_with_partial(tmp_path, etag("aaaa"), b"done", "partials-repo")
        blobs = complete.parent
        foreign = blobs / part("bbbb", "11111111")
        foreign_lock = lock_for(tmp_path, etag("bbbb"), "partials-repo")
        locks = foreign_lock.parent
        own_lock = locks / f"{etag('cccc')}.lock"
        clock = StepClock()
        monkeypatch.setattr(hf_download_guard, "KILLED_LOCK_WAIT_S", 0.5)
        created, first_gone_at_retry = [], []
        # Each attempt's child holds its blob's lock until it is killed, as hub does.
        silent = Children(lambda attempt: (
            "import os, sys, time, filelock\n"
            # a named lock: a discarded one is finalized, and released, at once
            f"lock = filelock.FileLock(r'{own_lock}')\n"
            "lock.acquire()\n"
            f"open(r'{blobs / part('cccc', f'{attempt:08x}')}', 'wb').write(b'half')\n"
            f"open(r'{tmp_path / f'ready{attempt}'}', 'w').close()\n"
            f"time.sleep({CHILD_WALL_DEADLINE_S})\n"
            f"sys.exit({WATCHDOG_EXIT})\n"
        ))

        def spawn():
            if created:
                first_gone_at_retry.append(not created[0].exists())
            proc = silent()
            attempt = len(silent.procs)
            ready = tmp_path / f"ready{attempt}"
            deadline = time.monotonic() + CHILD_WALL_DEADLINE_S
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists(), "attempt child never wrote its partial"
            with pytest.raises(filelock.Timeout):  # the child still holds its blob's lock
                filelock.FileLock(str(own_lock), timeout=0).acquire()
            created.append(blobs / part("cccc", f"{attempt:08x}"))
            if len(created) == 1:  # another process starts a download mid-attempt
                holders.enter_context(held_lock(foreign_lock))
                foreign.write_bytes(b"other process")
            return proc

        def probe():
            clock.advance(0.05)
            return 0

        with contextlib.ExitStack() as holders:
            try:
                with pytest.raises(RuntimeError):
                    download_with_stall_guard(
                        repo_id="org/partials-repo",
                        stall_timeout_s=0.15,
                        max_attempts=2,
                        backoff_s=(0.01,),
                        poll_interval_s=0.01,
                        clock=clock,
                        spawn_fn=spawn,
                        probe_bytes_fn=probe,
                    )
            finally:
                silent.kill_all()

        assert len(created) == 2
        assert first_gone_at_retry == [True]
        assert [p for p in created if p.exists()] == []
        assert complete.read_bytes() == b"done"
        assert foreign.read_bytes() == b"other process"

    def test_leftover_partials_swept_before_first_attempt(self, tmp_path):
        """Partials an earlier, killed run of hub 1.x left behind are removed before the first
        attempt starts; complete blobs stay, and so does a legacy ``<etag>.incomplete``: it
        has no attempt token, so it is not hub 1.x's partial name."""
        kept = sorted([etag("aaaa"), f"{etag('ffff')}.incomplete"])
        for name, content in ((kept[0], b"done"), (part("eeee", "22222222"), b"old"),
                              (kept[1], b"legacy")):
            _, blob = repo_with_partial(tmp_path, name, content, "sweep-repo")
        blobs = blob.parent
        seen = []
        # safety-net print: stub child's stdout-path protocol (fixture)
        children = Children(lambda attempt: "print('/resolved/swept-path')\n")

        def spawn():
            seen.append(sorted(os.listdir(blobs)))
            return children()

        try:
            result = download_with_stall_guard(
                repo_id="org/sweep-repo",
                stall_timeout_s=30,
                max_attempts=1,
                poll_interval_s=0.01,
                spawn_fn=spawn,
                probe_bytes_fn=lambda: 0,
            )
        finally:
            children.kill_all()

        assert seen == [kept]
        assert result == "/resolved/swept-path"

    def test_nonzero_exit_error_propagated_and_retried(self):
        """A child that exits nonzero with a stderr message is retried up to
        max_attempts; the final RuntimeError includes the stderr detail."""
        calls = {"n": 0}

        def spawn():
            calls["n"] += 1
            code = (
                "import sys\n"
                "sys.stderr.write('boom: repo not found')\n"
                "sys.exit(1)\n"
            )
            return subprocess.Popen(
                [sys.executable, "-c", code],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

        with pytest.raises(RuntimeError) as exc_info:
            download_with_stall_guard(
                repo_id="org/broken-repo",
                stall_timeout_s=2.0,
                max_attempts=3,
                backoff_s=(0.01, 0.01),
                poll_interval_s=0.02,
                spawn_fn=spawn,
                probe_bytes_fn=lambda: 0,
            )

        assert calls["n"] == 3
        msg = str(exc_info.value)
        assert "boom" in msg
        assert "org/broken-repo" in msg

    def test_error_attempt_leaves_no_lock_free_partial(self, tmp_path):
        """An attempt that exits with an error is swept like a stalled one:
        the partial it left, its lock file left free, is gone once the guard gives up."""
        _, complete = repo_with_partial(
            tmp_path, etag("aaaa"), b"done", "error-repo", locked=False)
        partial = complete.parent / part("dddd", "55555555")
        lock_for(tmp_path, etag("dddd"), "error-repo").touch()
        children = Children(lambda attempt: (
            "import sys\n"
            f"open(r'{partial}', 'wb').write(b'half')\n"
            "sys.stderr.write('connection reset')\n"
            "sys.exit(1)\n"
        ))
        try:
            with pytest.raises(RuntimeError, match="connection reset"):
                download_with_stall_guard(
                    repo_id="org/error-repo",
                    stall_timeout_s=30,
                    max_attempts=1,
                    poll_interval_s=0.01,
                    spawn_fn=children,
                    probe_bytes_fn=lambda: 0,
                )
        finally:
            children.kill_all()

        assert not partial.exists()
        assert complete.read_bytes() == b"done"

    def test_env_knobs_used_when_not_passed_explicitly(self, tmp_path, monkeypatch):
        """MRLN_HF_STALL_TIMEOUT_S / MRLN_HF_DOWNLOAD_ATTEMPTS are read at
        CALL time (not import time) when the explicit kwargs are omitted."""
        monkeypatch.setenv("MRLN_HF_STALL_TIMEOUT_S", "0.15")
        monkeypatch.setenv("MRLN_HF_DOWNLOAD_ATTEMPTS", "2")
        calls = {"n": 0}

        def spawn():
            calls["n"] += 1
            return subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(999)"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

        with pytest.raises(RuntimeError):
            download_with_stall_guard(
                repo_id="org/env-knob-repo",
                backoff_s=(0.01,),
                poll_interval_s=0.03,
                spawn_fn=spawn,
                probe_bytes_fn=lambda: 0,
            )

        assert calls["n"] == 2, "MRLN_HF_DOWNLOAD_ATTEMPTS=2 must be honored"


def redirect_dir(link, target) -> None:
    """Make ``link`` a directory link to ``target`` (a junction on Windows: no privilege)."""
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def events(logs, name: str) -> list[dict]:
    return [entry for entry in logs if entry.get("event") == name]


CACHE_ENV = ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE")


class _Launched(Exception):
    pass


def worker_launch(monkeypatch, repo_id: str = "org/x") -> dict:
    """The ``Popen`` keyword arguments the default spawn starts the worker with (its ``cwd`` and
    ``env``), captured without starting it."""
    from app.engine.utils import hf_download_guard

    seen: dict = {}

    def popen(cmd, **kwargs):
        seen.update(kwargs)
        raise _Launched

    with monkeypatch.context() as patched:
        patched.setattr(hf_download_guard.subprocess, "Popen", popen)
        with pytest.raises(_Launched):
            hf_download_guard._make_default_spawn(repo_id, None, None)()
    return seen


def worker_hub_cache(launch: dict) -> str:
    """The hub cache a worker started with ``launch``'s cwd and env reads, resolved as hub
    resolves it (``Path(cache).expanduser().resolve()``)."""
    return subprocess.run(
        [sys.executable, "-c", (
            "from pathlib import Path\n"
            "from huggingface_hub import constants\n"
            # safety-net print: child reports its cache path on stdout (fixture)
            "print(Path(constants.HF_HUB_CACHE).expanduser().resolve())\n"
        )],
        cwd=launch.get("cwd"), env=launch["env"],
        capture_output=True, text=True, timeout=CHILD_WALL_DEADLINE_S, check=True,
    ).stdout.strip()


class TestSweepPartials:
    @pytest.mark.parametrize("error", [
        filelock.Timeout("x"),
        NotImplementedError("use SoftFileLock instead"),
        PermissionError(),
    ], ids=["timeout", "not-implemented", "permission"])
    def test_sweep_keeps_partial_when_lock_cannot_be_judged(self, tmp_path, monkeypatch, error):
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir, partial = repo_with_partial(tmp_path, part("gggg", "33333333"), b"live")
        lock_for(tmp_path, etag("gggg")).write_bytes(b"")

        def refuse(self, *args, **kwargs):
            raise error

        monkeypatch.setattr(filelock.FileLock, "acquire", refuse)
        with capture_logs() as logs:
            assert _sweep_partials(str(repo_dir)) == 0
        assert partial.read_bytes() == b"live"
        kept = events(logs, "hf_guarded_download_partial_kept")
        assert [entry["path"] for entry in kept] == [str(partial)]

    def test_sweep_keeps_partial_when_lock_lookup_fails(self, tmp_path, monkeypatch):
        """Only a lock file confirmed absent counts as free: a lookup that fails for another
        reason (here, access denied) keeps the partial and says so."""
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        repo_dir, partial = repo_with_partial(tmp_path, part("iiii", "55555555"), b"live")
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if str(path).endswith(f"{etag('iiii')}.lock"):
                raise PermissionError(path)
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(hf_download_guard.os, "stat", stat)
        with capture_logs() as logs:
            assert hf_download_guard._sweep_partials(str(repo_dir)) == 0
        assert partial.read_bytes() == b"live"
        kept = events(logs, "hf_guarded_download_partial_kept")
        assert [entry["reason"] for entry in kept] == ["lock unreadable"]

    @pytest.mark.parametrize("size", [40, 64], ids=["git-sha1", "lfs-sha256"])
    def test_sweep_keeps_partial_whose_blob_lock_is_held(self, tmp_path, size):
        """hub names a blob by its etag, 40 hex (git) or 64 (LFS), and holds ``<etag>.lock``
        for the blob's whole download: a held lock keeps the partial, a freed one lets it go."""
        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir, partial = repo_with_partial(tmp_path, part("vvvv", "12345678", size), b"live")
        lock = lock_for(tmp_path, etag("vvvv", size))
        with held_lock(lock):
            assert _sweep_partials(str(repo_dir)) == 0
            assert partial.read_bytes() == b"live"
        lock.touch()  # freed but left behind, as by a killed holder (Windows' release unlinks it)
        assert _sweep_partials(str(repo_dir)) == 1
        assert not partial.exists()

    def test_sweep_removes_only_hubs_exact_partial_name(self, tmp_path):
        """Only ``<etag>.<8 lowercase hex>.incomplete``, the etag 40 or 64 lowercase hex, is a
        partial. A completed blob (its bare etag, of either size) never has that name, and
        neither has an ``<etag>.incomplete`` without the attempt token, a token of another
        form, or a name whose etag is not of hub's form: all of them stay."""
        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir, partial = repo_with_partial(tmp_path, part("rrrr", "12345678"), b"dead")
        blobs = partial.parent
        e40, e64 = etag("done"), etag("done", 64)
        kept = [
            e40, e64, f"{e40}.incomplete", f"{e64}.incomplete",
            f"{e40}.1234567.incomplete", f"{e40}.ABCDEF12.incomplete",
            f"{e40[:39]}.12345678.incomplete", f"{e64}0.12345678.incomplete",
            f"{e40.upper()}.12345678.incomplete", f"{e40}.12345678.12345678.incomplete",
            "rev.2.12345678.incomplete", ".12345678.incomplete",
        ]
        for name in kept:
            (blobs / name).write_bytes(b"done")
        assert _sweep_partials(str(repo_dir)) == 1
        assert sorted(os.listdir(blobs)) == sorted(kept)
        assert all((blobs / name).read_bytes() == b"done" for name in kept)

    @pytest.mark.parametrize("failing", ["blobs", "locks"])
    def test_sweep_skips_when_containment_lookup_fails(self, tmp_path, monkeypatch, failing):
        """A containment check that cannot resolve the ``blobs/`` or ``.locks/`` dir (here, a
        lookup denied) refuses the sweep: non-strict resolution would hand back the
        unresolved path, which looks contained."""
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        repo_dir, partial = repo_with_partial(tmp_path, part("uuuu", "12345678"), b"live")
        locks = lock_for(tmp_path, etag("uuuu")).parent
        target = repo_dir / "blobs" if failing == "blobs" else locks
        real_realpath = os.path.realpath

        def realpath(path, *, strict=False):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(str(target)):
                if strict:
                    raise PermissionError(path)
                return os.path.abspath(path)  # what a non-strict lookup returns on an error
            return real_realpath(path, strict=strict)

        monkeypatch.setattr(hf_download_guard.os.path, "realpath", realpath)
        with capture_logs() as logs:
            assert hf_download_guard._sweep_partials(str(repo_dir)) == 0
        assert partial.read_bytes() == b"live"
        assert len(events(logs, "hf_guarded_download_sweep_skipped")) == 1

    def test_sweep_removes_partial_whose_existing_lock_is_free(self, tmp_path):
        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir, partial = repo_with_partial(tmp_path, part("jjjj", "66666666"), b"dead")
        lock = lock_for(tmp_path, etag("jjjj"))
        lock.write_bytes(b"")
        assert _sweep_partials(str(repo_dir)) == 1
        assert not partial.exists()
        free = filelock.FileLock(str(lock), timeout=0)
        free.acquire()
        free.release()

    def test_sweep_keeps_partial_without_its_lock_file(self, tmp_path):
        """Only a partial whose blob lock file exists, taken free, goes. With no lock file
        nothing proves the name is a dead partial: a completed blob whose server-supplied etag
        has the partial's form (hub then holds ``<that whole name>.lock``, not the etag-prefix
        lock) stays, and so does a leftover whose lock file was removed."""
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir, leftover = repo_with_partial(
            tmp_path, part("nolk", "12345678"), b"left", locked=False)
        odd_etag = part("odd", "12345678")
        _, blob = repo_with_partial(tmp_path, odd_etag, b"complete", locked=False)
        lock_for(tmp_path, odd_etag).touch()
        with capture_logs() as logs:
            assert _sweep_partials(str(repo_dir)) == 0
        assert leftover.read_bytes() == b"left"
        assert blob.read_bytes() == b"complete"
        kept = events(logs, "hf_guarded_download_partial_kept")
        assert sorted(entry["path"] for entry in kept) == sorted([str(leftover), str(blob)])
        assert {entry["reason"] for entry in kept} == {"no lock file"}

    def test_sweep_target_logged_when_root_cannot_be_inspected(self, tmp_path, monkeypatch):
        """A hub cache root whose inspection fails (here, access denied) is not taken for an
        absent one: the sweep is skipped with a warning, so kept partials are never silent."""
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        root = str(tmp_path / "hub")
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(root):
                raise PermissionError(path)
            return real_stat(path, *args, **kwargs)

        with monkeypatch.context() as patched, capture_logs() as logs:
            patched.setattr(hf_download_guard.os, "stat", stat)
            assert hf_download_guard._sweep_repo_dir("org/x", root) is None
        skipped = events(logs, "hf_guarded_download_sweep_skipped")
        assert [entry["log_level"] for entry in skipped] == ["warning"]
        assert "PermissionError" in skipped[0]["error"]

    def test_sweep_target_none_without_root_dir(self, tmp_path):
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _sweep_repo_dir

        with capture_logs() as logs:
            assert _sweep_repo_dir("org/x", str(tmp_path / "absent")) is None
        assert logs == []

    def test_sweep_removes_partial_whose_holder_was_killed(self, tmp_path):
        """A killed hub child leaves its lock file behind (POSIX never deletes it); the OS
        drops the lock itself, a moment later behind a Windows venv launcher, so the partial
        is dead and goes."""
        from app.engine.utils.hf_download_guard import KILLED_LOCK_WAIT_S, _sweep_partials

        repo_dir, partial = repo_with_partial(tmp_path, part("kkkk", "77777777"), b"dead")
        lock = lock_for(tmp_path, etag("kkkk"))
        with held_lock(lock) as holder:
            assert _sweep_partials(str(repo_dir)) == 0
            assert partial.exists()
            kill_process(holder.proc)
        assert lock.exists()
        assert _sweep_partials(str(repo_dir), lock_wait_s=KILLED_LOCK_WAIT_S) == 1
        assert not partial.exists()

    def test_sweep_waits_once_for_all_held_locks(self, tmp_path, monkeypatch):
        """Three held locks cost one ``lock_wait_s`` in all, not one each; a lock freed
        during that wait lets its partial go."""
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _sweep_partials

        for blob in ("p1", "p2", "p3"):
            repo_dir, _ = repo_with_partial(tmp_path, part(blob, "00000001"), b"x")
            lock_for(tmp_path, etag(blob)).write_bytes(b"")
        now = [0.0]
        freed_at = {etag("p1"): 0.5}  # p1's holder dies half a second in; p2, p3 stay held

        def acquire(self, *args, **kwargs):
            blob = os.path.basename(self.lock_file)[:-len(".lock")]
            if now[0] < freed_at.get(blob, float("inf")):
                raise filelock.Timeout(self.lock_file)

        monkeypatch.setattr(filelock.FileLock, "acquire", acquire)
        monkeypatch.setattr(filelock.FileLock, "release", lambda self, *a, **k: None)

        def sleep(dt):
            now[0] += dt

        with capture_logs() as logs:
            removed = _sweep_partials(str(repo_dir), lock_wait_s=2.0,
                                      clock=lambda: now[0], sleep=sleep)
        assert removed == 1
        assert 2.0 <= now[0] < 2.2
        kept = events(logs, "hf_guarded_download_partial_kept")
        assert sorted(os.path.basename(e["path"]) for e in kept) == sorted([
            part("p2", "00000001"), part("p3", "00000001"),
        ])

    def test_sweep_unreadable_blobs_dir_is_logged(self, tmp_path, monkeypatch):
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        repo_dir, partial = repo_with_partial(tmp_path, part("llll", "88888888"), b"x")
        real_scandir = os.scandir

        def scandir(path="."):
            if str(path).endswith("blobs"):
                raise PermissionError(path)
            return real_scandir(path)

        monkeypatch.setattr(hf_download_guard.os, "scandir", scandir)
        with capture_logs() as logs:
            assert hf_download_guard._sweep_partials(str(repo_dir)) == 0
        assert partial.exists()
        assert len(events(logs, "hf_guarded_download_partials_unreadable")) == 1

    @pytest.mark.parametrize("redirected", ["blobs", "locks"])
    def test_sweep_skips_target_redirected_outside_cache(self, tmp_path, redirected):
        """A repo whose ``blobs/`` or ``.locks/`` dir links outside the hub cache is not swept:
        the partial out there survives."""
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _sweep_partials

        repo_dir = tmp_path / "hub" / "models--org--sweep"
        outside = tmp_path / "outside"
        if redirected == "blobs":
            repo_dir.mkdir(parents=True)
            redirect_dir(repo_dir / "blobs", outside)
            partial = outside / part("mmmm", "99999999")
            partial.write_bytes(b"elsewhere")
            lock_for(tmp_path, etag("mmmm")).touch()
        else:
            _, partial = repo_with_partial(
                tmp_path, part("mmmm", "99999999"), b"elsewhere", locked=False)
            (tmp_path / "hub" / ".locks").mkdir()
            redirect_dir(tmp_path / "hub" / ".locks" / repo_dir.name, outside)
            (outside / f"{etag('mmmm')}.lock").touch()
        with capture_logs() as logs:
            assert _sweep_partials(str(repo_dir)) == 0
        assert partial.read_bytes() == b"elsewhere"
        assert len(events(logs, "hf_guarded_download_sweep_skipped")) == 1

    def test_invalid_repo_id_gives_no_sweep_target(self):
        from app.engine.utils.hf_download_guard import _guard_repo_dir

        assert _guard_repo_dir("org/../../escape") is None
        assert _guard_repo_dir("org/fine").endswith("models--org--fine")

    @pytest.mark.parametrize("setting", ["relative", "nested-vars"])
    def test_worker_reads_the_cache_setting_as_the_guard_does(
        self, tmp_path, monkeypatch, setting,
    ):
        """The worker gets the parent's own cache settings and cwd, never a rewritten path, so
        hub in the worker reads them exactly as hub read them in the guard's process: a relative
        override against the same cwd, and a value whose variables expand to another ``$NAME``
        expanded once, as hub expands it, never twice."""
        from huggingface_hub import constants

        from app.engine.utils.hf_download_guard import _backend_root, _resolve_caches

        cwd = (tmp_path / "a dir with spaces").resolve()
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        assert os.path.abspath(_backend_root()) != str(cwd)
        if setting == "relative":
            raw = "rel hub"
        else:
            monkeypatch.setenv("STAGE", "test")
            monkeypatch.setenv("CACHE_BASE", os.path.join(str(tmp_path), "$STAGE", "data"))
            raw = os.path.join("$CACHE_BASE", "hub")
        monkeypatch.setenv("HF_HUB_CACHE", raw)
        monkeypatch.setattr(constants, "HF_HUB_CACHE", os.path.expandvars(raw))  # hub's import

        guard_root = _resolve_caches().hub
        launch = worker_launch(monkeypatch)
        assert {k: launch["env"].get(k) for k in CACHE_ENV} == {
            k: os.environ.get(k) for k in CACHE_ENV}
        assert worker_hub_cache(launch) == guard_root
        if setting == "nested-vars":
            assert guard_root == os.path.join(str(tmp_path), "$STAGE", "data", "hub")

    def test_failed_cache_lookup_never_changes_where_the_worker_downloads(
        self, tmp_path, monkeypatch,
    ):
        """A cache setting hub itself cannot resolve (here, ``~`` with no home dir) leaves the
        worker's environment exactly the parent's, on every attempt: the worker meets the same
        setting hub would, never a path the guard made up. The sweep is skipped, logged; the
        probe watches what it can read."""
        from huggingface_hub import constants
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        monkeypatch.setenv("HF_HUB_CACHE", os.path.join("~", "hub"))
        monkeypatch.setattr(constants, "HF_HUB_CACHE", os.path.join("~", "hub"))
        real_absolute = hf_download_guard._absolute

        def absolute(path, strict=False):
            if path == constants.HF_HUB_CACHE:
                raise RuntimeError("Could not determine home directory.")
            return real_absolute(path, strict=strict)

        launches, probed = [], []
        real_popen = subprocess.Popen

        def popen(cmd, **kwargs):
            launches.append(kwargs)
            return real_popen([sys.executable, "-c", "import sys; sys.exit(1)"],
                              stdin=kwargs["stdin"], stdout=kwargs["stdout"],
                              stderr=kwargs["stderr"], text=True)

        def make_probe(repo_dir, *args):
            probed.append(repo_dir)
            return lambda: 0

        monkeypatch.setattr(hf_download_guard, "_absolute", absolute)
        monkeypatch.setattr(hf_download_guard, "_make_default_probe", make_probe)
        with monkeypatch.context() as patched, capture_logs() as logs:
            patched.setattr(hf_download_guard.subprocess, "Popen", popen)
            with pytest.raises(RuntimeError, match="after 2 attempts"):
                download_with_stall_guard(
                    repo_id="org/x", stall_timeout_s=30, max_attempts=2, backoff_s=(0.0,),
                    poll_interval_s=0.01,
                )
        assert len(launches) == 2
        for launch in launches:
            assert launch.get("cwd") is None
            assert {k: launch["env"].get(k) for k in CACHE_ENV} == {
                k: os.environ.get(k) for k in CACHE_ENV}
        assert probed == [None, None]
        assert len(events(logs, "hf_guarded_download_sweep_skipped")) == 3  # before, after each

    @pytest.mark.parametrize("override", ["link-root", "link-then-dotdot"])
    def test_cache_roots_resolve_as_hub_resolves_them(self, tmp_path, monkeypatch, override):
        """The guard sweeps exactly the cache hub itself uses, and the worker reads,
        ``Path(cache).expanduser().resolve()``: through a linked dir, and with a ``..`` after
        one, which the OS follows from the link's target, not lexically. The dir the lexical
        reading names keeps its partial."""
        from pathlib import Path

        from huggingface_hub import constants

        from app.engine.utils.hf_download_guard import _guard_repo_dir, _sweep_partials

        (tmp_path / "mnt").mkdir()
        redirect_dir(tmp_path / "mnt" / "link", tmp_path / "vol" / "data")
        given = {
            "link-root": tmp_path / "mnt" / "link" / "hub",
            "link-then-dotdot": tmp_path / "mnt" / "link" / ".." / "hub",
        }[override]
        monkeypatch.setenv("HF_HUB_CACHE", str(given))
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(given))
        hub_form = str(Path(given).expanduser().resolve())
        lexical = os.path.abspath(given)
        for root in (lexical, hub_form):  # one dir when both name it: hub's write is last
            blobs = Path(root) / "models--org--x" / "blobs"
            blobs.mkdir(parents=True, exist_ok=True)
            (blobs / part("rrrr", "12345678")).write_bytes(root.encode())
            locks = Path(root) / ".locks" / "models--org--x"
            locks.mkdir(parents=True, exist_ok=True)
            (locks / f"{etag('rrrr')}.lock").touch()
        separate = os.path.realpath(lexical) != hub_form

        assert _guard_repo_dir("org/x") == os.path.join(hub_form, "models--org--x")
        assert worker_hub_cache(worker_launch(monkeypatch)) == hub_form
        assert _sweep_partials(_guard_repo_dir("org/x")) == 1
        assert not (Path(hub_form) / "models--org--x" / "blobs" / part("rrrr", "12345678")).exists()
        if separate:
            kept = Path(lexical) / "models--org--x" / "blobs" / part("rrrr", "12345678")
            assert kept.read_bytes() == lexical.encode()

    def test_sweep_skipped_when_cache_root_lookup_fails(self, tmp_path, monkeypatch):
        """A cache root whose lookup fails part-way (here, a denied lookup of the link before
        a ``..``) is no root the sweep may act on: a non-strict resolution drops the link and
        reads the ``..`` lexically, naming a dir hub never uses. Its partial survives, while the
        download itself still runs."""
        from pathlib import Path

        from huggingface_hub import constants
        from structlog.testing import capture_logs

        from app.engine.utils import hf_download_guard

        (tmp_path / "mnt").mkdir()
        redirect_dir(tmp_path / "mnt" / "link", tmp_path / "vol" / "data")
        given = tmp_path / "mnt" / "link" / ".." / "hub"
        lexical = os.path.abspath(given)  # hub's own dir too on Windows, which reads ``..`` so
        partial = Path(lexical) / "models--org--x" / "blobs" / part("zzzz", "12345678")
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"wrong dir")
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(given))
        real_realpath = os.path.realpath

        def realpath(path, *, strict=False):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(str(given)):
                if strict:
                    raise PermissionError(path)
                return lexical  # what a non-strict lookup returns after the denied link
            return real_realpath(path, strict=strict)

        # safety-net print: stub child's stdout-path protocol (fixture)
        children = Children(lambda attempt: "print('/resolved/x')\n")
        with monkeypatch.context() as patched, capture_logs() as logs:
            patched.setattr(hf_download_guard.os.path, "realpath", realpath)
            try:
                assert download_with_stall_guard(
                    repo_id="org/x", stall_timeout_s=30, max_attempts=1,
                    poll_interval_s=0.01, spawn_fn=children, probe_bytes_fn=lambda: 0,
                ) == "/resolved/x"
            finally:
                children.kill_all()
        assert partial.read_bytes() == b"wrong dir"
        assert len(events(logs, "hf_guarded_download_sweep_skipped")) == 1

    def test_cache_root_created_by_an_attempt_is_swept_after_it(self, tmp_path, monkeypatch):
        """A hub cache that does not exist when the call starts is created by the first
        attempt. The root is looked up again after that attempt, so its lock-free partial is
        swept before the next attempt starts, and after the last one."""
        from huggingface_hub import constants

        fresh = tmp_path / "fresh" / "hub"
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(fresh))
        partial = fresh / "models--org--late" / "blobs" / part("late", "12345678")
        lock = fresh / ".locks" / "models--org--late" / f"{etag('late')}.lock"
        wrote = tmp_path / "wrote"
        children = Children(lambda attempt: (
            "import os, sys\n"
            f"for path in ({str(partial)!r}, {str(lock)!r}):\n"
            "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
            "    open(path, 'wb').write(b'half')\n"
            f"open({str(wrote)!r}, 'a').write('{attempt}')\n"
            "sys.exit(1)\n"
        ))
        seen = []

        def spawn():
            seen.append(partial.exists())
            return children()

        try:
            with pytest.raises(RuntimeError, match="after 2 attempts: exit code 1"):
                download_with_stall_guard(
                    repo_id="org/late", stall_timeout_s=30, max_attempts=2, backoff_s=(0.0,),
                    poll_interval_s=0.01, spawn_fn=spawn, probe_bytes_fn=lambda: 0,
                )
        finally:
            children.kill_all()
        assert wrote.read_text() == "12"  # both children wrote their partial
        assert seen == [False, False]
        assert not partial.exists()

    def test_sweep_keeps_partial_when_remove_fails(self, tmp_path, monkeypatch):
        from app.engine.utils import hf_download_guard

        repo_dir, partial = repo_with_partial(tmp_path, part("hhhh", "44444444"), b"open")
        with monkeypatch.context() as patched:
            def refuse(path):
                raise PermissionError(path)

            patched.setattr(hf_download_guard.os, "remove", refuse)
            assert hf_download_guard._sweep_partials(str(repo_dir)) == 0
            assert partial.read_bytes() == b"open"
        # The sweep's own release unlinks the lock file on Windows; a lock file there again
        # (POSIX keeps it) lets the next sweep remove the partial.
        lock_for(tmp_path, etag("hhhh")).touch()
        assert hf_download_guard._sweep_partials(str(repo_dir)) == 1
        assert not partial.exists()

    def test_partial_already_gone_is_not_reported_kept(self, tmp_path):
        """A partial removed by someone else between the listing and the remove
        is gone, which is what the sweep wants: no ``partial_kept`` warning."""
        from structlog.testing import capture_logs

        from app.engine.utils.hf_download_guard import _remove_partial

        with capture_logs() as logs:
            assert _remove_partial(str(tmp_path / part("iiii", "66666666"))) == 0
        assert events(logs, "hf_guarded_download_partial_kept") == []

    def test_sweep_missing_blobs_dir_is_zero(self, tmp_path):
        from app.engine.utils.hf_download_guard import _sweep_partials

        assert _sweep_partials(None) == 0
        assert _sweep_partials(str(tmp_path / "nope")) == 0

    def test_sweep_removes_every_dead_partial_of_one_blob(self, tmp_path):
        """Killed attempts at one blob leave several partials beside one lock file. The lock
        is taken once for them all: Windows' release unlinks the lock file, so a lock taken
        per partial would leave the later ones without the proof they are dead."""
        from app.engine.utils.hf_download_guard import _sweep_partials

        names = [part("same", token) for token in ("00000001", "00000002", "00000003")]
        for name in names:
            repo_dir, _ = repo_with_partial(tmp_path, name, b"dead")
        lock = lock_for(tmp_path, etag("same"))
        with held_lock(lock):
            assert _sweep_partials(str(repo_dir)) == 0
            assert sorted(os.listdir(repo_dir / "blobs")) == sorted(names)
        lock.touch()  # freed but left behind, as by a killed holder
        assert _sweep_partials(str(repo_dir)) == 3
        assert os.listdir(repo_dir / "blobs") == []


def test_long_path_is_hubs_own_extended_form():
    """The guard reaches a cache path by the same form hub writes it under: hub's
    ``as_extended_path`` (``\\\\?\\`` past 255 characters, ``\\\\?\\UNC\\`` for a share)."""
    from huggingface_hub.utils._paths import as_extended_path

    from app.engine.utils.hf_download_guard import _long_path, _short_path

    drive = "C:\\cache\\" + "d" * 300
    share = "\\\\server\\share\\" + "d" * 300
    for path in ("C:\\cache\\blob", drive, share, "\\\\?\\" + drive, "rel\\" + "d" * 300):
        for max_length in (255, 247):
            assert _long_path(path, max_length) == as_extended_path(path, max_length)
    if os.name == "nt":
        assert _long_path(drive) == "\\\\?\\" + drive
        assert _long_path(share) == "\\\\?\\UNC\\" + share[2:]
        assert _short_path(_long_path(drive)) == drive
        assert _short_path(_long_path(share)) == share
    assert _short_path("C:\\cache\\blob") == "C:\\cache\\blob"


@pytest.mark.skipif(os.name != "nt", reason="the extended form exists only on Windows")
def test_probe_and_sweep_reach_a_long_path_by_its_extended_form(tmp_path, monkeypatch):
    """On a Windows host without long-path support a plain path past MAX_PATH is not found;
    hub then writes the partial under its ``\\\\?\\`` form, and the probe and the sweep reach
    it by the same form."""
    from app.engine.utils import hf_download_guard

    base = tmp_path / ("d" * 200)  # the hub root, blobs dir, lock and partial all past 260
    name = part("long", "12345678")
    repo_dir, partial = repo_with_partial(base, name, b"dead")
    assert len(str(repo_dir / "blobs")) > 260
    real = {f: getattr(os, f) for f in ("stat", "listdir", "scandir", "remove", "open")}
    real_realpath = os.path.realpath

    def refuse_plain_long(path):
        text = os.fspath(path)
        if len(os.path.abspath(text)) >= 260 and not text.startswith("\\\\?\\"):
            raise FileNotFoundError(2, "path too long", text)

    def guarded(fn):
        def call(path=".", *args, **kwargs):
            refuse_plain_long(path)
            return fn(path, *args, **kwargs)
        return call

    for fn, impl in real.items():
        monkeypatch.setattr(hf_download_guard.os, fn, guarded(impl))

    def realpath(path, *, strict=False):
        refuse_plain_long(path)
        return real_realpath(path, strict=strict)

    monkeypatch.setattr(hf_download_guard.os.path, "realpath", realpath)
    probe = hf_download_guard._make_default_probe(str(repo_dir), None)
    assert [p[:2] for p in probe().data[1]] == [(name, 4)]
    assert hf_download_guard._sweep_partials(str(repo_dir)) == 1
    monkeypatch.undo()
    assert not partial.exists()


class TestDefaultSpawnWorker:
    """The guard's REAL default spawn path — ``-m`` module resolution from
    the ``__file__``-derived backend root, the stdin JSON handshake, and the
    child env — exercised offline by handing the real worker an invalid
    payload (``repo_id=None``), which huggingface_hub's argument validation
    rejects before any network I/O."""

    def test_default_spawn_invalid_repo_id_surfaces_error(self):
        from app.engine.utils.hf_download_guard import _make_default_spawn

        spawn = _make_default_spawn(None, None, None)
        proc = spawn()
        try:
            stdout, stderr = proc.communicate(timeout=90)
        finally:
            if proc.poll() is None:
                proc.kill()

        assert proc.returncode != 0, (
            f"worker must exit nonzero on invalid payload; stdout={stdout!r}"
        )
        assert "repo" in (stderr or "").lower(), (
            f"stderr must name the offending key; stderr={stderr!r}"
        )

    def test_default_spawn_leaves_no_closed_stdin_pipe(self):
        """Pin for CI run 33687356291 (ubuntu): ``_make_default_spawn`` writes
        the JSON handshake and closes its end of the pipe, but used to leave
        the CLOSED file object on ``proc.stdin``. POSIX ``communicate()``
        flushes a truthy ``stdin`` before draining and a closed TextIOWrapper
        raises ``ValueError: I/O operation on closed file``; Windows' threaded
        path only re-closes it, so the dev box never saw it. The platform-
        independent observable is that ``stdin`` is ``None`` after spawn —
        exactly what Popen holds when stdin is not a pipe, and the state every
        ``communicate``/``wait``/``__exit__`` consumer skips."""
        from app.engine.utils.hf_download_guard import _make_default_spawn

        proc = _make_default_spawn(None, None, None)()
        try:
            assert proc.stdin is None, (
                "spawn must not leave a closed PIPE object on proc.stdin; "
                f"got {proc.stdin!r} (closed={getattr(proc.stdin, 'closed', None)})"
            )
            # The handshake still reached the child: with stdin=None the
            # worker's ``sys.stdin.read()`` saw the payload + EOF and rejected
            # ``repo_id=None`` by name, rather than hanging on an open pipe.
            _stdout, stderr = proc.communicate(timeout=90)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode != 0
        assert "repo" in (stderr or "").lower(), stderr


class TestHfFetchWorkerProtocol:
    """The worker's own contract, tested in-process (no subprocess spawn) —
    fast, offline, deterministic. The real default-spawn plumbing (module
    resolution, cwd bootstrap, stdin handshake, child env) is covered by
    ``TestDefaultSpawnWorker`` above."""

    def test_run_download_snapshot(self, monkeypatch):
        from app.engine.utils import hf_fetch_worker

        monkeypatch.setattr(
            hf_fetch_worker, "snapshot_download",
            lambda **kw: "/cache/snap:" + repr(sorted(kw.items())),
        )
        result = hf_fetch_worker.run_download({"repo_id": "org/repo"})
        assert result.startswith("/cache/snap:")
        assert "'repo_id', 'org/repo'" in result

    def test_run_download_single_file_with_revision(self, monkeypatch):
        from app.engine.utils import hf_fetch_worker

        captured = {}

        def fake_hf_hub_download(**kw):
            captured.update(kw)
            return "/cache/file.safetensors"

        monkeypatch.setattr(hf_fetch_worker, "hf_hub_download", fake_hf_hub_download)
        result = hf_fetch_worker.run_download(
            {"repo_id": "org/repo", "filename": "f.safetensors", "revision": "rev1"},
        )
        assert result == "/cache/file.safetensors"
        assert captured == {
            "repo_id": "org/repo", "filename": "f.safetensors", "revision": "rev1",
        }

    def test_main_prints_path_and_exits_zero(self, monkeypatch, capsys):
        import io

        from app.engine.utils import hf_fetch_worker

        monkeypatch.setattr(
            hf_fetch_worker, "snapshot_download", lambda **kw: "/resolved/path",
        )
        monkeypatch.setattr(
            sys, "stdin", io.StringIO('{"repo_id": "org/repo"}'),
        )
        code = hf_fetch_worker.main()
        assert code == 0
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1] == "/resolved/path"

    def test_main_reports_error_and_exits_nonzero(self, monkeypatch, capsys):
        import io

        from app.engine.utils import hf_fetch_worker

        def boom(**kw):
            raise RuntimeError("network exploded")

        monkeypatch.setattr(hf_fetch_worker, "snapshot_download", boom)
        monkeypatch.setattr(
            sys, "stdin", io.StringIO('{"repo_id": "org/repo"}'),
        )
        code = hf_fetch_worker.main()
        assert code != 0
        err = capsys.readouterr().err
        assert "network exploded" in err
