"""One run and the queue, against the fake trainer and backend as real child processes. A test
that only needs finished runs on disk places them (``World.place_finished``) instead of training."""
import asyncio
import json
import os
import queue
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import psutil
import pytest

from app.core.naming import model_part_from_definition_id
from app.core.sampler_compare import isolation, launch, plan, runner
from app.core.sampler_compare.runner import port_taken
from app.core.sampler_compare.telemetry import Card
from app.engine.core import validation_compare as vc
from app.engine.core.pipeline.validation_pass import is_due

from . import fake_backend, fake_trainer
from .conftest import (DEFINITION, FAMILY_2, GIB, SEEDED, SEEDED_ARMS, FakeClock, end, fake_facts, hold_lock,
                       listening_owner, started_pids)
from .test_isolation import hub_snapshot

QUEUE = ["uniform_s42", "radc_s42", "uniform_s43", "radc_s43"]


def _records(c):
    path = c.work_dir / "runs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _events(c, label, event, suffix="log"):
    out = []
    for line in (c.work_dir / "logs" / f"{label}.{suffix}").read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("event") == event:
            out.append(record)
    return out


def _run_all(world, c=None, **seams):
    c = c or world.comparison()
    return c, runner.run_queue(c, world.seams(**seams))


# ── A whole queue, trained once ─────────────────────────────────────────────


def test_a_queue_of_two_arms_and_two_seeds_runs_to_the_end(ran_queue):
    world, c, stop = ran_queue
    assert stop is None
    records = _records(c)
    assert [r["label"] for r in records] == QUEUE
    assert all(r["complete"] and r["stopped_for"] is None and r["ran"] for r in records)
    assert world.trainer_starts == 4
    status = json.loads((c.work_dir / "status.json").read_text(encoding="utf-8"))
    assert status["version"] == 1 and status["queue_stop"] is None


def test_the_trainer_and_the_backend_get_the_comparison_port(ran_queue):
    _, c, _ = ran_queue
    started = _events(c, "uniform_s42", "fake_trainer_started")[0]
    assert started["port"] == str(c.port)
    assert _events(c, "uniform_s42", "fake_backend_started", "backend.log")[0]["port"] == str(c.port)
    assert started["db"].startswith(str(c.work_dir))
    assert started["offline"] == "1"


def test_the_telemetry_file_has_a_row_before_the_trainer_starts(ran_queue):
    _, c, _ = ran_queue
    assert _events(c, "uniform_s42", "fake_trainer_started")[0]["telemetry_lines"] >= 2
    lines = (c.work_dir / "logs" / "uniform_s42.telemetry.csv").read_text(encoding="utf-8").splitlines()
    assert lines[-1].endswith("ended: finished")


def test_the_identity_is_on_disk_before_the_trainer_starts(ran_queue):
    _, c, _ = ran_queue
    assert _events(c, "uniform_s42", "fake_trainer_started")[0]["identity_found"] is True


# ── Before a run ────────────────────────────────────────────────────────────


FAKE_BACKEND = Path(fake_trainer.__file__).with_name("fake_backend.py")
TINY_APP = """async def app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})
"""


def _event_loop_reuses_address() -> bool:
    """Whether a server the event loop starts here sets ``SO_REUSEADDR`` on its socket."""
    async def probe() -> bool:
        server = await asyncio.get_running_loop().create_server(asyncio.Protocol, "127.0.0.1", 0)
        try:
            return server.sockets[0].getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) != 0
        finally:
            server.close()
            await server.wait_closed()

    return asyncio.run(probe())


def _start(argv: list[str], port: int, db: Path, cwd: Path | None = None) -> subprocess.Popen:
    env = {**os.environ, "PORT": str(port), "MRLN_DB_PATH": str(db)}
    return subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _start_fake(world) -> subprocess.Popen:
    return _start([sys.executable, str(FAKE_BACKEND)], world.port, world.db)


def _uvicorn_argv(tmp_path: Path, port: int) -> list[str]:
    (tmp_path / "tiny_app.py").write_text(TINY_APP, encoding="utf-8")
    return [sys.executable, "-m", "uvicorn", "tiny_app:app", "--app-dir", str(tmp_path), "--lifespan", "off",
            "--host", "127.0.0.1", "--port", str(port)]


def _stop(child: subprocess.Popen) -> str:
    """Kills ``child`` and returns what it wrote."""
    child.kill()
    out, _ = child.communicate(timeout=30)
    return out or ""


def _first_line(child: subprocess.Popen, timeout: float) -> str | None:
    """The first line ``child`` writes within ``timeout`` (None: none came)."""
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True).start()
    try:
        return lines.get(timeout=timeout)
    except queue.Empty:
        return None


def _answers(url: str, child: subprocess.Popen, timeout: float) -> bool:
    """Whether ``url`` answers 200 within ``timeout`` while ``child`` lives; connects, never binds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and child.poll() is None:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            time.sleep(0.05)
    return False


def _served_to_the_end(url: str, child: subprocess.Popen, timeout: float) -> bool:
    """One HTTP/1.0 request to ``url``, read until the server closes the connection: the server's
    side closes first, so its end of the connection is the one left waiting on the port."""
    parts = urllib.parse.urlsplit(url)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and child.poll() is None:
        try:
            with socket.create_connection((parts.hostname, parts.port), timeout=2) as conn:
                conn.sendall(f"GET {parts.path} HTTP/1.0\r\nHost: {parts.hostname}\r\n\r\n".encode("ascii"))
                answer = b""
                while chunk := conn.recv(4096):
                    answer += chunk
                return answer.split(b"\r\n", 1)[0].split()[1:2] == [b"200"]
        except OSError:
            time.sleep(0.05)
    return False


def _serve_then_kill(argv_start, url: str) -> None:
    """A predecessor that served one request, killed: what a restart's replacement meets."""
    child = argv_start()
    try:
        assert _served_to_the_end(url, child, 60), child.poll()
    finally:
        _stop(child)


def test_the_fake_backend_sets_the_address_reuse_the_event_loop_sets_here():
    reuses = _event_loop_reuses_address()
    assert reuses == fake_backend.REUSE_ADDRESS
    assert reuses == fake_backend._Server.allow_reuse_address


def test_a_backend_starts_on_the_port_a_killed_one_just_served(world):
    url = f"http://127.0.0.1:{world.port}/api/datasets/Cars"
    _serve_then_kill(lambda: _start_fake(world), url)
    second = _start_fake(world)
    try:
        line = _first_line(second, 5)
        assert line and "fake_backend_started" in line, (line, second.poll())
        assert _answers(url, second, 5)
    finally:
        _stop(second)


def test_the_fake_backend_exits_with_3_at_once_when_its_port_is_listened_on(world):
    owner = listening_owner(world.port)
    try:
        backend = _start_fake(world)
        try:
            code = backend.wait(timeout=5)
        finally:
            out = _stop(backend)
    finally:
        owner.close()
    assert code == 3
    assert "fake_backend_started" not in out


def test_the_fake_backend_meets_a_taken_port_as_the_real_server_does(world, tmp_path):
    import uvicorn.config

    port = world.port
    argv = _uvicorn_argv(tmp_path, port)
    owner = listening_owner(port)
    try:
        real = _start(argv, port, world.db, cwd=tmp_path)
        try:
            real_code = real.wait(timeout=60)
        finally:
            _stop(real)
        fake = _start_fake(world)
        try:
            fake_code = fake.wait(timeout=60)
        finally:
            _stop(fake)
    finally:
        owner.close()
    assert real_code == fake_code == uvicorn.config.STARTUP_FAILURE == fake_backend.STARTUP_FAILURE == 3
    # With the port free again, both bind it at once after a predecessor that served was killed.
    starts = ((lambda: _start(argv, port, world.db, cwd=tmp_path), f"http://127.0.0.1:{port}/"),
              (lambda: _start_fake(world), f"http://127.0.0.1:{port}/api/datasets/Cars"))
    for start, url in starts:
        _serve_then_kill(start, url)
        successor = start()
        try:
            assert _answers(url, successor, 10), _stop(successor)
        finally:
            _stop(successor)


@pytest.mark.parametrize("reuse", [True, False])
def test_a_listening_port_is_taken_whichever_way_its_owner_bound(world, reuse):
    owner = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if reuse:
            owner.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        owner.bind(("127.0.0.1", world.port))
        owner.listen()
        assert port_taken(world.port) is True
    finally:
        owner.close()
    deadline = time.monotonic() + 5
    while port_taken(world.port) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert port_taken(world.port) is False


def test_a_taken_port_is_refused_and_its_owner_untouched(world):
    owner = listening_owner(world.port)
    try:
        c, stop = _run_all(world)
        assert "already taken" in stop
        assert world.backend_starts == 0 and world.trainer_starts == 0
        assert port_taken(world.port)
    finally:
        owner.close()


def test_a_power_limit_other_than_the_configured_one_refuses_the_run(world):
    world.card = Card(1000, 40.0, 100.0, 450.0)
    c, stop = _run_all(world)
    assert "the power limit reads 450 W, not 500 W" in stop
    assert world.trainer_starts == 0
    limits = {**json.loads(json.dumps(vars(c.limits))), "power_limit_w": None}
    assert runner.preflight(world.comparison(limits=limits), world.seams()) is None


def test_a_busy_card_is_waited_for_then_refused(world):
    world.card = Card(30000, 40.0, 100.0, 500.0)
    clock = FakeClock(scale=1.0)
    c, stop = _run_all(world, clock=clock.clock, sleep=clock.sleep)
    assert "the card is not idle after 30 min: 30000 MiB in use" in stop
    assert 30 * 60 <= clock.now <= 31 * 60
    assert world.trainer_starts == 0


# ── A stop leaves nothing running ───────────────────────────────────────────


def _assert_all_gone(c, label, trainer=True):
    pids = started_pids(c.work_dir / "logs" / f"{label}.backend.log", "fake_backend_started")
    if trainer:
        pids += started_pids(c.work_dir / "logs" / f"{label}.log", "fake_trainer_started")
    assert pids
    deadline = time.monotonic() + 10
    while any(psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE for p in pids):
        assert time.monotonic() < deadline, f"still alive: {pids}"
        time.sleep(0.1)
    assert not port_taken(c.port)


def test_no_child_survives_a_backend_that_never_answers(world, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND", "never_answers")
    c, stop = _run_all(world, ready_wait_s=3)  # real seconds: the backend gets to start, then is given up
    assert "did not answer within 0.05 min" in stop
    assert world.trainer_starts == 0
    _assert_all_gone(c, "uniform_s42", trainer=False)


def test_no_child_survives_a_trainer_that_fails(world):
    world.default_mode = "exit1"
    c, stop = _run_all(world)
    assert "the trainer exited with 1" in stop
    _assert_all_gone(c, "uniform_s42")


def test_no_child_survives_a_hot_card(world):
    world.default_mode = "hang"
    readings = iter([world.card] * 31)
    c, stop = _run_all(world, read_card=lambda: next(readings, Card(1000, 99.0, 100.0, 500.0)))
    assert "the card reads 99 C, over 94 C" in stop
    _assert_all_gone(c, "uniform_s42")


def test_no_child_survives_a_card_reader_that_raises(world):
    calls = {"n": 0}

    def read_card():
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("the card reader broke")
        return world.card

    world.default_mode = "hang"
    c = world.comparison()
    stop = runner.run_queue(c, world.seams(read_card=read_card))
    assert stop == "uniform_s42: the runner failed: RuntimeError: the card reader broke"
    _assert_all_gone(c, "uniform_s42")


def test_a_run_that_raises_leaves_its_verdict_its_record_and_a_final_status(world, monkeypatch):
    real_copy = runner.isolation.copy_database

    def broken(source, target, *args, **kwargs):
        if Path(target).name == Path(isolation.METADATA_SNAPSHOT).name:  # the comparison's snapshot is taken
            return real_copy(source, target, *args, **kwargs)
        raise RuntimeError("the database copy broke")

    monkeypatch.setattr(runner.isolation, "copy_database", broken)
    c, stop = _run_all(world)
    assert stop == "uniform_s42: the runner failed: RuntimeError: the database copy broke"
    assert world.trainer_starts == 0
    [record] = _records(c)
    assert record["label"] == "uniform_s42" and record["stopped_for"] == stop[len("uniform_s42: "):]
    assert record["error"] == "RuntimeError: the database copy broke"
    verdict = json.loads((c.work_dir / "logs" / "uniform_s42.verdict.json").read_text(encoding="utf-8"))
    assert verdict["accepted"] is False and "the database copy broke" in verdict["stopped_for"]
    status = json.loads((c.work_dir / "status.json").read_text(encoding="utf-8"))
    assert status["running"] is None and status["queue_stop"] == stop


def _grandchild_code(pid_file):
    """A child that starts a sleeping grandchild and writes the grandchild's pid."""
    return ("import pathlib, subprocess, sys, time\n"
            "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(g.pid))\n"
            "time.sleep(120)\n")


def _wait_pid(pid_file):
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text().strip()):
        assert time.monotonic() < deadline, "the child started no grandchild"
        time.sleep(0.05)
    return int(pid_file.read_text())


def _tree_of(pid):
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def _one_cpu():
    """A mask other than this process's own wherever the host has two CPUs."""
    return [psutil.Process().cpu_affinity()[-1]]


def test_every_process_a_child_starts_runs_on_the_configured_cpus(tmp_path):
    before = psutil.Process().cpu_affinity()
    mask = _one_cpu()
    children = runner._Children(mask)
    pid_file = tmp_path / "grandchild.pid"
    with open(tmp_path / "child.log", "w", encoding="utf-8") as log:
        try:
            proc = children.start([sys.executable, "-c", _grandchild_code(pid_file)], dict(os.environ), log)
            grandchild = _wait_pid(pid_file)
            assert psutil.Process().cpu_affinity() == before
            for p in [*_tree_of(proc.pid), *_tree_of(grandchild)]:
                assert p.cpu_affinity() == mask, p
        finally:
            children.stop()


def test_a_child_is_started_already_on_the_configured_cpus(tmp_path, monkeypatch):
    """A pin after the start races a venv launcher's own child: the mask is in place before it."""
    before = psutil.Process().cpu_affinity()
    mask = _one_cpu()
    real_popen, at_start = subprocess.Popen, []

    def popen(*args, **kwargs):
        at_start.append(psutil.Process().cpu_affinity())
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    children = runner._Children(mask)
    with open(tmp_path / "child.log", "w", encoding="utf-8") as log:
        try:
            children.start([sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ), log)
        finally:
            children.stop()
    assert at_start == [mask]
    assert psutil.Process().cpu_affinity() == before


def test_a_poll_pins_every_process_seen_under_a_child(tmp_path):
    before = psutil.Process().cpu_affinity()
    if len(before) < 2:
        pytest.skip("one CPU: no other mask to set")
    mask = _one_cpu()
    pid_file = tmp_path / "grandchild.pid"
    proc = subprocess.Popen([sys.executable, "-c", _grandchild_code(pid_file)], stdout=subprocess.DEVNULL)
    children = runner._Children(mask)
    children.procs.append(proc)
    try:
        grandchild = _wait_pid(pid_file)
        assert psutil.Process(grandchild).cpu_affinity() == before
        children.note(proc)
        for p in _tree_of(proc.pid):
            assert p.cpu_affinity() == mask, p
    finally:
        children.stop()


class _Unkillable:
    pid = 4242

    def wait(self, timeout=None):
        raise subprocess.TimeoutExpired("child", timeout)


def test_a_child_that_outlives_its_kill_raises_children_survived(monkeypatch):
    monkeypatch.setattr(runner.facts_module, "tree", lambda pid, unlisted=None: [])
    monkeypatch.setattr(runner.facts_module, "kill_all", lambda processes, wait_s: None)
    children = runner._Children()
    children.procs.append(_Unkillable())
    with pytest.raises(runner.ChildrenSurvived, match=f"process 4242 survived a kill for {runner.KILL_WAIT_S} s"):
        children.stop()


class _Exited:
    pid = 4241

    def wait(self, timeout=None):
        return 0


class _Surviving:
    """A process under a backend or trainer, still running after its kill."""

    pid = 4343

    def is_running(self):
        return True

    def status(self):
        return "running"


def test_a_descendant_that_outlives_its_kill_raises_children_survived_though_its_parent_ended(monkeypatch):
    monkeypatch.setattr(runner.facts_module, "tree", lambda pid, unlisted=None: [])
    monkeypatch.setattr(runner.facts_module, "kill_all", lambda processes, wait_s: [_Surviving()])
    children = runner._Children()
    children.procs.append(_Exited())
    with pytest.raises(runner.ChildrenSurvived, match=f"^process 4343 survived a kill for {runner.KILL_WAIT_S} s$"):
        children.stop()


class _Inspected:
    """A process under an ended backend or trainer, after its kill: ``status`` answers or raises."""

    pid = 4344

    def __init__(self, status):
        self._status = status

    def is_running(self):
        return True

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status


@pytest.mark.parametrize(
    ("status", "survives"),
    [(psutil.AccessDenied(4344), True), (psutil.NoSuchProcess(4344), False), (psutil.STATUS_ZOMBIE, False)],
    ids=["access-denied", "gone", "zombie"],
)
def test_a_descendant_that_cant_be_inspected_after_its_kill_counts_as_a_survivor(monkeypatch, status, survives):
    monkeypatch.setattr(runner.facts_module, "tree", lambda pid, unlisted=None: [])
    monkeypatch.setattr(runner.facts_module, "kill_all", lambda processes, wait_s: [_Inspected(status)])
    children = runner._Children()
    children.procs.append(_Exited())
    if survives:
        with pytest.raises(runner.ChildrenSurvived, match="^process 4344 survived a kill"):
            children.stop()
    else:
        children.stop()


_SPAWNS_THEN_ENDS = (
    "import os, pathlib, subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], stdin=subprocess.DEVNULL,\n"
    "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {g.pid}')\n"
    "while not pathlib.Path(sys.argv[2]).exists():\n"
    "    time.sleep(0.05)\n")


def _children_denied(self, recursive=False):
    raise psutil.AccessDenied(self.pid)


def _wait_for(path, deadline_s=30):
    deadline = time.monotonic() + deadline_s
    while not (path.exists() and len(path.read_text().split()) == 2):
        assert time.monotonic() < deadline, f"no {path}"
        time.sleep(0.05)


@pytest.mark.parametrize("listed", [False, True], ids=["children-unlisted", "children-listed"])
def test_a_run_child_whose_children_couldnt_be_listed_is_a_survivor_after_it_ended(tmp_path, monkeypatch, listed):
    """A backend or trainer that started a process (holding none of its pipes) and then ended: when
    its children could not be listed, their end can't be shown and the stop raises; when they were
    listed, the stop kills them and returns."""
    pids, go = tmp_path / "pids.txt", tmp_path / "go"
    children = runner._Children()
    with open(tmp_path / "child.log", "w", encoding="utf-8") as log:
        proc = children.start([sys.executable, "-c", _SPAWNS_THEN_ENDS, str(pids), str(go)], dict(os.environ), log)
        try:
            _wait_for(pids)
            with monkeypatch.context() as patched:
                if not listed:
                    patched.setattr(psutil.Process, "children", _children_denied)
                children.note(proc)
            go.write_text("", encoding="utf-8")
            proc.wait(timeout=30)  # the backend or trainer itself ended
            if listed:
                children.stop()
                started = [int(pid) for pid in pids.read_text().split()]
                assert runner.facts_module.still_running(
                    [p for p in children.seen.values() if p.pid in started]) == []
            else:
                with pytest.raises(runner.ChildrenSurvived,
                                   match=f"^the processes under process {proc.pid} could not be listed: their end "
                                         "after the kill is unverified$"):
                    children.stop()
        finally:
            leftover = []
            for pid in (pids.read_text().split() if pids.exists() else ()):
                try:
                    leftover.append(psutil.Process(int(pid)))
                except psutil.Error:
                    pass
            runner.facts_module.kill_all(leftover, 10)


def test_a_queue_whose_child_outlives_its_kill_records_the_run_and_raises(world, monkeypatch):
    real_stop = runner._Children.stop

    def stop_then_survive(self):
        real_stop(self)
        raise runner.ChildrenSurvived("process 7 survived a kill for 30 s")

    monkeypatch.setattr(runner._Children, "stop", stop_then_survive)
    c = world.comparison()
    with pytest.raises(runner.ChildrenSurvived) as survived:
        runner.run_queue(c, world.seams())
    assert survived.value.stop == "uniform_s42: the runner failed: ChildrenSurvived: process 7 survived a kill for 30 s"
    assert [r["arm"] for r in _records(c)] == ["uniform"] and world.trainer_starts == 1
    assert json.loads((c.work_dir / "status.json").read_text(encoding="utf-8"))["queue_stop"] == survived.value.stop


def test_a_launch_whose_child_outlives_its_kill_writes_its_report_and_says_so(world, monkeypatch):
    real_stop = runner._Children.stop

    def stop_then_survive(self):
        real_stop(self)
        raise runner.ChildrenSurvived("process 7 survived a kill for 30 s")

    monkeypatch.setattr(runner._Children, "stop", stop_then_survive)
    c = world.comparison()
    outcome = launch.run(c, world.seams(), report_only=False)
    assert outcome.survived == "process 7 survived a kill for 30 s"
    assert outcome.code == 1 and outcome.stop.startswith("uniform_s42: the runner failed")
    assert outcome.report["queue_stop"] == outcome.stop


def test_a_card_that_cant_be_told_apart_refuses_the_run(world):
    c, stop = _run_all(world, card_problem="2 cards: name one")
    assert stop == "uniform_s42: before the run: 2 cards: name one"
    assert world.backend_starts == 0 and world.trainer_starts == 0


def test_a_progress_line_written_in_two_halves_is_read_once(tmp_path):
    path = tmp_path / "trainer.log"
    path.write_text('{"event": "step_progress", "st', encoding="utf-8")
    with open(path, encoding="utf-8") as reader:
        progress = runner._StepReader(reader)
        progress.poll()
        assert (progress.step, progress.events) == (0, 0)
        with open(path, "a", encoding="utf-8") as out:
            out.write('ep": 5, "step_time": 0.5}\n{"event": "step_progress", "step": 6')
        progress.poll()
        assert (progress.step, progress.step_time, progress.events) == (5, 0.5, 1)
        with open(path, "a", encoding="utf-8") as out:
            out.write(', "step_time": 0.4}\n')
        progress.poll()
        assert (progress.step, progress.step_time, progress.events) == (6, 0.4, 2)


def test_a_stalled_run_is_stopped(world):
    world.default_mode = "hang"
    clock = FakeClock(scale=500.0)
    # The fast clock is for the stall limit; the backend's start keeps its real seconds.
    c, stop = _run_all(world, clock=clock.clock, sleep=clock.sleep, ready_wait_s=1e9)
    assert "no log output for 15 min" in stop
    _assert_all_gone(c, "uniform_s42")


class _Alive:
    returncode = None

    def poll(self):
        return None


def test_the_ready_wait_asks_nothing_before_the_port_is_bound(world, monkeypatch, tmp_path):
    def no_request(*args, **kwargs):
        raise AssertionError("a request went to a port nothing listens on")

    monkeypatch.setattr(runner.urllib.request, "urlopen", no_request)
    clock = FakeClock(scale=1.0)
    seams = world.seams(port_answers=lambda port: False, clock=clock.clock, sleep=clock.sleep, ready_wait_s=60,
                        poll_s=5)
    why = runner._wait_ready(world.comparison(), seams, _Alive(), "Cars", tmp_path / "backend.log")
    assert why == f"the comparison's backend did not answer within 1 min; see {tmp_path / 'backend.log'}"
    assert 60 <= clock.now < 61


def test_the_ready_wait_never_bind_probes_a_started_backend(world, monkeypatch):
    """A bind probe meeting the backend's own bind makes uvicorn's bind fail as in use: once the
    backend is started, its port is only connected to."""
    real_free, started, during = runner.restart_launcher.port_is_free, [], []

    def port_is_free(host, port):
        if started and not started[-1]:
            during.append(port)
        return real_free(host, port)

    def backend_argv(c):
        started.append(False)
        return world.backend_argv(c)

    def trainer_argv(c, definition_id, config):
        started[-1] = True  # the readiness wait is over
        return world.trainer_argv(c, definition_id, config)

    monkeypatch.setattr(runner.restart_launcher, "port_is_free", port_is_free)
    c = world.comparison(seeds=[42, 43])
    stop = runner.run_queue(c, world.seams(backend_argv=backend_argv, trainer_argv=trainer_argv))
    assert stop is None and len(started) == 4
    assert during == []


def test_the_port_wait_runs_on_the_seams_clock(world):
    clock = FakeClock(scale=10.0)
    asked = []
    seams = world.seams(port_taken=lambda port: asked.append(port) or True, clock=clock.clock, sleep=clock.sleep)
    c = world.comparison()
    assert runner._wait_port_free(c, seams) is False
    assert runner.PORT_FREE_WAIT_S <= clock.now < runner.PORT_FREE_WAIT_S + 3
    clock.now, asked[:] = 0.0, []
    free = world.seams(port_taken=lambda port: asked.append(port) or False, clock=clock.clock, sleep=clock.sleep)
    assert runner._wait_port_free(c, free) is True
    assert asked == [c.port] and clock.now == 0.0


# ── What a run measured ─────────────────────────────────────────────────────


def test_a_run_with_another_sampler_stops_the_queue(world):
    world.default_mode = "wrong_sampler"
    c, stop = _run_all(world)
    assert stop == "uniform_s42: the run's sampler is 'radc', not 'uniform'"
    assert world.trainer_starts == 1


def test_a_run_whose_split_differs_from_the_first_stops_the_queue(world):
    c = world.comparison()
    world.place_finished(c, "uniform", 42)
    world.modes["radc_s42"] = "other_split"
    stop = runner.run_queue(c, world.seams())
    assert stop.startswith("radc_s42: ")
    assert "not the same measurement as" in stop
    assert world.trainer_starts == 1


def test_a_split_without_content_digests_stops_the_queue(world):
    world.default_mode = "no_digest"
    c, stop = _run_all(world)
    assert "records no content digest" in stop
    assert not (c.work_dir / "comparison.json").exists()


def test_a_split_naming_another_model_stops_the_queue(world):
    world.default_mode = "other_model"
    c, stop = _run_all(world)
    assert "flux3-image-klein-base" in stop and DEFINITION in stop


def test_a_split_naming_no_model_stops_the_queue(world):
    world.default_mode = "no_model"
    c, stop = _run_all(world)
    assert "its split names no model" in stop


def test_every_run_recording_the_same_wrong_split_seed_is_refused(world):
    world.default_mode = "wrong_split_seed"
    c, stop = _run_all(world)
    assert "its split records split_seed 1, not 0" in stop
    assert world.trainer_starts == 1
    assert not (c.work_dir / "comparison.json").exists()


def test_every_run_recording_the_same_wrong_draw_count_is_refused(world):
    world.default_mode = "wrong_draws"
    c, stop = _run_all(world)
    assert "its split records noise_draws 1, not 4" in stop
    assert not (c.work_dir / "comparison.json").exists()


@pytest.mark.parametrize(("mode", "reason"), [("wrong_fraction", "holdout_fraction 0.15, not 0.3"),
                                              ("wrong_bands", "timestep_bands 4, not 8")])
def test_a_wrong_holdout_fraction_or_band_count_is_refused(world, mode, reason):
    world.default_mode = mode
    c, stop = _run_all(world)
    assert reason in stop


def test_a_held_out_picture_the_copied_dataset_lacks_is_refused(world):
    world.default_mode = "foreign_picture"
    c, stop = _run_all(world)
    assert "Cars/img00.png" in stop and "is not the copied dataset's picture" in stop


def test_a_metrics_record_with_another_draw_count_is_refused(world):
    world.default_mode = "one_bad_record"
    c, stop = _run_all(world)
    assert "records noise_draws 1, not 4" in stop and "metrics" in stop


def test_a_run_that_ends_without_every_pass_is_incomplete(world):
    world.default_mode = "partial"
    c, stop = _run_all(world)
    assert stop == "uniform_s42: incomplete metrics: passes [0, 500] of [0, 500, 1000, 1500, 1999]"
    assert _records(c)[0]["complete"] is False


def test_the_run_applied_its_own_seed(world):
    world.default_mode = "wrong_seed"
    c, stop = _run_all(world)
    assert stop == "uniform_s42: the run applied seed 7, not 42"


# ── Finished runs on disk ───────────────────────────────────────────────────


def test_a_skipped_complete_run_gets_the_same_split_check(world):
    c = world.comparison()
    world.place_all(c, modes={"radc_s42": "other_split"})
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "radc_s42" in stop and "not the same measurement as" in stop


def test_the_first_run_cannot_replace_the_recorded_measurement(world):
    c = world.comparison()
    world.place_all(c)
    assert runner.run_queue(c, world.seams()) is None
    recorded = (c.work_dir / "comparison.json").read_bytes()
    uniform = runner.run_dir(c, "uniform_s42", DEFINITION)
    content = json.loads((uniform / "validation_split.json").read_text(encoding="utf-8"))
    content["global_triggerword"] = "changed"
    (uniform / "validation_split.json").write_text(json.dumps(content), encoding="utf-8")
    stop = runner.run_queue(c, world.seams())
    assert stop is not None and "uniform_s42" in stop
    assert (c.work_dir / "comparison.json").read_bytes() == recorded
    assert world.trainer_starts == 0


def test_a_reference_split_given_another_band_count_is_reported_as_changed(world):
    c = world.comparison()
    world.place_all(c)
    assert runner.run_queue(c, world.seams()) is None
    recorded = json.loads((c.work_dir / "comparison.json").read_text(encoding="utf-8"))
    reference = Path(recorded["split"])
    content = json.loads(reference.read_text(encoding="utf-8"))
    content["timestep_bands"] = 2
    reference.write_text(json.dumps(content), encoding="utf-8")

    prepared = world.prepared(c)
    folders = {plan.label(arm, seed): runner.run_dir(c, plan.label(arm, seed), prepared.definition_id)
               for arm, seed in plan.queue(c)}
    later, folder = next((label, folder) for label, folder in folders.items() if folder != reference.parent)
    problem = runner.split_problem(folder, c, prepared.requested[later], prepared.manifest, record=False)

    assert problem is not None and "changed since it was recorded" in problem and str(reference) in problem
    assert "timestep_bands 2" in problem


def _folders(c):
    return {p.name: sorted(x.name for x in p.iterdir()) for p in (c.work_dir / "runs").iterdir()}


def test_a_changed_reference_setting_refuses_the_finished_runs(world):
    c = world.comparison()
    world.place_all(c)
    before = _folders(c)
    world.set_base(learning_rate=0.0002)
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "uniform_s42" in stop and "config.learning_rate" in stop
    assert _folders(c) == before


def _local_override(folder):
    return {"models": {"overrides": {DEFINITION: {"source_type": "local_diffusers", "local_path": str(folder)}}}}


def _weights(folder, content=b"weights A"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "transformer.safetensors").write_bytes(content)
    return folder


@pytest.mark.parametrize("change", ["local_path", "weights", "source_type", "local_files_only"])
def test_a_changed_model_source_refuses_the_finished_runs(world, tmp_path, change):
    model_a = _weights(tmp_path / "model-a")
    world.set_settings(_local_override(model_a))
    c = world.comparison()
    world.place_all(c)
    before = _folders(c)
    if change == "local_path":
        changed = _local_override(_weights(tmp_path / "model-b", b"weights B"))
    elif change == "weights":
        _weights(model_a, b"other weights, same folder")
        changed = _local_override(model_a)
    elif change == "source_type":
        changed = {"models": {"overrides": {}}}
    else:
        world.set_settings({"models": {"overrides": {}}})
        world.place_all(c := world.comparison())
        before = _folders(c)
        changed = {"models": {"global_offline_mode": True, "overrides": {}}}
    world.set_settings(changed)
    settings_copy = c.work_dir / isolation.ISOLATED_PATHS["MRLN_SETTINGS_PATH"]
    copied_before = settings_copy.read_bytes() if settings_copy.exists() else None
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "uniform_s42" in stop and f"model_source.{change}" in stop
    assert _folders(c) == before
    assert (settings_copy.read_bytes() if settings_copy.exists() else None) == copied_before


HUB_PATH = "huggingface:org/base"


def _hub_world(world, tmp_path, monkeypatch):
    """The world's definition loads ``HUB_PATH`` from a hub cache under ``tmp_path``."""
    cache = tmp_path / "hub"
    hub_snapshot(cache, "org/base", "a" * 40)
    monkeypatch.setattr(isolation, "hub_cache", lambda: cache)
    world.facts = lambda definition_id, arms, env, context: {**fake_facts(definition_id, arms, env, context),
                                                             "hub_paths": [HUB_PATH]}
    return cache


def test_a_changed_hub_snapshot_refuses_the_finished_runs(world, tmp_path, monkeypatch):
    cache = _hub_world(world, tmp_path, monkeypatch)
    c = world.comparison()
    world.place_all(c)
    before = _folders(c)
    world._prepared = []
    assert runner.run_queue(c, world.seams()) is None and world.trainer_starts == 0
    hub_snapshot(cache, "org/base", "b" * 40)  # another download moved main on
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "uniform_s42" in stop and "model_source.revision" in stop
    assert _folders(c) == before


def test_a_hub_snapshot_moved_between_arms_stops_the_queue(world, tmp_path, monkeypatch):
    cache = _hub_world(world, tmp_path, monkeypatch)
    real_argv = world.trainer_argv

    def argv(c, definition_id, config):
        if world.trainer_starts == 0:  # while the first arm trains, the live backend updates the model
            hub_snapshot(cache, "org/base", "b" * 40)
        return real_argv(c, definition_id, config)

    c = world.comparison()
    stop = runner.run_queue(c, world.seams(trainer_argv=argv))
    assert world.trainer_starts == 1
    assert stop.startswith("radc_s42: before the run:") and "model_source.revision" in stop


def test_permitted_downloads_finish_before_the_identities_are_fixed(world, tmp_path, monkeypatch):
    cache = _hub_world(world, tmp_path, monkeypatch)
    for entry in cache.iterdir():  # an empty cache: the component is not downloaded yet
        os.rename(entry, tmp_path / entry.name)
    prefetched = []

    def download(definition_id, env):  # ModelPathResolver.ensure_definition_cached, online
        prefetched.append((definition_id, env.get("HF_HUB_OFFLINE"), Path(env["MRLN_SETTINGS_PATH"]).read_bytes()))
        hub_snapshot(cache, "org/base", "a" * 40)

    real_argv = world.trainer_argv

    def argv(c, definition_id, config):  # a trainer with downloads on fetches what is missing
        if not (cache / "models--org--base").exists():
            hub_snapshot(cache, "org/base", "a" * 40)
        return real_argv(c, definition_id, config)

    c = world.comparison(allow_downloads=True)
    stop = runner.run_queue(c, world.seams(prefetch=download, trainer_argv=argv))
    assert stop is None and world.trainer_starts == 4
    assert prefetched == [(DEFINITION, None, world.settings.read_bytes())]
    identity = json.loads((c.work_dir / "logs" / "radc_s43.identity.json").read_text(encoding="utf-8"))
    assert identity["model_source"]["revision"] == {HUB_PATH: "a" * 40}


HUB_VAE = "huggingface:org/vae"


def test_a_local_diffusers_root_downloads_its_hub_components_before_the_identities(world, tmp_path, monkeypatch):
    cache = _hub_world(world, tmp_path, monkeypatch)
    for entry in cache.iterdir():  # an empty cache
        os.rename(entry, tmp_path / entry.name)
    world.facts = lambda definition_id, arms, env, context: {**fake_facts(definition_id, arms, env, context),
                                                             "hub_paths": [HUB_PATH, HUB_VAE],
                                                             "local_hub_paths": [HUB_VAE]}
    local = _weights(tmp_path / "local-diffusers")
    world.set_settings({"models": {"overrides": {DEFINITION: {"source_type": "local_diffusers",
                                                              "local_path": str(local)}}}})

    def download(definition_id, env):  # facts.prefetch_here: the loader's hub components under the local root
        hub_snapshot(cache, "org/vae", "c" * 40)

    real_argv = world.trainer_argv

    def argv(c, definition_id, config):  # the trainer's loader fetches the VAE it lacks
        if not (cache / "models--org--vae").exists():
            hub_snapshot(cache, "org/vae", "c" * 40)
        return real_argv(c, definition_id, config)

    c = world.comparison(allow_downloads=True)
    stop = runner.run_queue(c, world.seams(prefetch=download, trainer_argv=argv))
    assert stop is None and world.trainer_starts == 4
    identity = json.loads((c.work_dir / "logs" / "radc_s43.identity.json").read_text(encoding="utf-8"))
    assert identity["model_source"]["revision"] == {HUB_VAE: "c" * 40}  # the unused hub root is not recorded


def test_nothing_is_downloaded_unless_the_config_allows_it(world, tmp_path, monkeypatch):
    _hub_world(world, tmp_path, monkeypatch)

    def download(definition_id, env):
        raise AssertionError("a download without allow_downloads")

    c = world.comparison()
    world.place_all(c)
    assert runner.run_queue(c, world.seams(prefetch=download)) is None


def test_a_fully_local_override_does_not_follow_the_hub_cache(world, tmp_path, monkeypatch):
    cache = _hub_world(world, tmp_path, monkeypatch)
    weights = _weights(tmp_path / "local-model")
    world.set_settings({"models": {"overrides": {DEFINITION: {"source_type": "local_safetensors",
                                                              "local_path": str(weights)}}}})
    c = world.comparison()
    world.place_all(c)
    world._prepared = []
    hub_snapshot(cache, "org/base", "b" * 40)  # the definition's unused hub entry moves on
    assert runner.run_queue(c, world.seams()) is None and world.trainer_starts == 0


def _recreating_world(world):
    """The reference job masks its dataset and recreates the masked pictures as it trains."""
    world.set_base(datasets=[{"dataset_name": "Original", "masking_enabled": True, "recreate_masks": True,
                              "mask_opacity": 0.0}])


def _picture(path, mode="RGB", size=(16, 16), colour=(200, 40, 40)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, colour if mode == "RGB" else 255).save(path, format="PNG" if path.suffix.lower() ==
                                                                  ".png" else "JPEG")


def test_a_mask_that_cannot_be_rebuilt_stops_the_comparison_before_any_arm(world):
    _recreating_world(world)
    (world.dataset / "masks").mkdir()
    (world.dataset / "masks" / "img00.png").write_bytes(b"not a picture")  # a corrupt mask
    (world.dataset / "masked").mkdir()
    (world.dataset / "masked" / "img00.jpg").write_bytes(b"pixels changed by hand")
    c = world.comparison()
    stop = runner.run_queue(c, world.seams())
    assert "img00" in stop and "could not be rebuilt" in stop
    assert world.trainer_starts == 0 and world.backend_starts == 0
    assert not isolation.manifest_path(c.work_dir / isolation.DATASET_FOLDER).exists()


def test_masked_pictures_are_rebuilt_once_and_every_arm_trains_on_them(world):
    _recreating_world(world)
    _picture(world.dataset / "photo.JPG", mode="RGB")  # a camera's upper-case name
    _picture(world.dataset / "masks" / "photo.png", mode="L")
    c = world.comparison()
    stop = runner.run_queue(c, world.seams())
    assert stop is None and world.trainer_starts == 4
    manifest = isolation.read_manifest(c.work_dir / isolation.DATASET_FOLDER)
    assert "masked/photo.jpg" in manifest  # rebuilt in the copy, then recorded
    assert not (world.dataset / "masked").exists()  # never in the user's dataset
    assert isolation.copy_problem(c.work_dir, manifest) is None
    for label in QUEUE:
        identity = json.loads((c.work_dir / "logs" / f"{label}.identity.json").read_text(encoding="utf-8"))
        entry = identity["config"]["datasets"][0]
        assert entry["recreate_masks"] is False and entry["masking_enabled"] is True
        assert identity["masks_rebuilt"] is True


@pytest.mark.parametrize(("retry", "named"), [
    ({"mask_opacity": 0.5}, "mask_opacity"),
    ({"recreate_masks": False}, "masks_rebuilt"),
])
def test_a_retry_after_a_failed_start_under_another_mask_recipe_is_refused(world, retry, named):
    _recreating_world(world)
    calls = []

    def rebuild(target, opacity, env):
        calls.append(opacity)

    def no_download(*args):
        raise RuntimeError("the weight download failed")

    c = world.comparison(allow_downloads=True)
    assert runner.run_queue(c, world.seams(rebuild_masks=rebuild, prefetch=no_download)) == \
        "the weight download failed"
    assert calls == [0.0] and isolation.manifest_path(c.work_dir / isolation.DATASET_FOLDER).exists()
    world.set_base(datasets=[{**world.base["datasets"][0], **retry}])
    stop = runner.run_queue(c, world.seams(rebuild_masks=rebuild, prefetch=lambda *args: None))
    assert named in stop and "start a comparison of another name" in stop
    assert calls == [0.0] and world.trainer_starts == 0 and world.backend_starts == 0
    with pytest.raises(RuntimeError, match=named):  # the report's reading, which copies nothing
        runner.prepare(c, world.seams(rebuild_masks=rebuild), copy=False)


def test_a_retry_after_a_failed_start_under_the_same_mask_recipe_reuses_the_copy(world):
    _recreating_world(world)
    calls = []

    def rebuild(target, opacity, env):
        calls.append(opacity)

    def no_download(*args):
        raise RuntimeError("the weight download failed")

    c = world.comparison(allow_downloads=True)
    runner.run_queue(c, world.seams(rebuild_masks=rebuild, prefetch=no_download))
    assert runner.run_queue(c, world.seams(rebuild_masks=rebuild, prefetch=lambda *args: None)) is None
    assert calls == [0.0] and world.trainer_starts == 4


def test_a_definition_the_product_cannot_compare_is_refused_before_the_copy_or_a_download(world):
    from app.core.sampler_compare import facts as facts_module

    def product_facts(definition_id, arms, env, context):  # the product's own checks, as its child runs them
        try:
            return facts_module.facts_here("sdxl_base_1.0", arms, context)
        except facts_module.Refused as exc:
            raise RuntimeError(str(exc)) from None

    def download(*args):
        raise AssertionError("a download for a definition the comparison refuses")

    c = world.comparison(allow_downloads=True)
    stop = runner.run_queue(c, world.seams(facts=product_facts, prefetch=download))
    assert "declares no flow-matching timestep sampling" in stop
    assert not (c.work_dir / isolation.DATASET_FOLDER).exists()
    assert not (c.work_dir / isolation.METADATA_SNAPSHOT).exists()
    assert world.trainer_starts == 0 and world.backend_starts == 0


def test_a_job_without_mask_recreation_rebuilds_nothing(world):
    def rebuild(*args, **kwargs):
        raise AssertionError("a rebuild for a job that recreates no masks")

    c = world.comparison()
    world.place_all(c)
    assert runner.run_queue(c, world.seams(rebuild_masks=rebuild)) is None


def _enabled(db_path):
    db = sqlite3.connect(db_path)
    try:
        return db.execute("select count(*) from media_items where enabled=1").fetchone()[0]
    finally:
        db.close()


def test_every_arm_trains_on_one_metadata_snapshot(world):
    real_argv = world.trainer_argv

    def argv(c, definition_id, config):
        if world.trainer_starts == 1:  # after the first arm: the live backend switches a picture off
            world.disable_image("img03.png")
        return real_argv(c, definition_id, config)

    c = world.comparison()
    stop = runner.run_queue(c, world.seams(trainer_argv=argv))
    assert stop is None and world.trainer_starts == 4
    assert _enabled(world.db) == 19
    run_dbs = sorted(p for p in (c.work_dir / "data" / "db").glob("*_s*.db"))
    assert len(run_dbs) == 4
    assert [_enabled(p) for p in run_dbs] == [20, 20, 20, 20]


def test_a_dataset_copy_changed_between_arms_stops_the_queue(world):
    real_argv = world.trainer_argv

    def argv(c, definition_id, config):
        if world.trainer_starts == 0:  # while the first arm trains, its caption is edited in the copy
            (c.work_dir / isolation.DATASET_FOLDER / "img05.txt").write_text("edited", encoding="utf-8")
        return real_argv(c, definition_id, config)

    c = world.comparison()
    stop = runner.run_queue(c, world.seams(trainer_argv=argv))
    assert world.trainer_starts == 1
    assert stop.startswith("radc_s42: before the run: the dataset copy") and "changed img05.txt" in stop


def test_a_resume_trains_on_the_first_metadata_snapshot(world):
    c = world.comparison()
    world.place_all(c, skip={"radc_s43"})
    world.disable_image("img03.png")
    world._prepared = []
    stop = runner.run_queue(c, world.seams())
    assert stop is None and world.trainer_starts == 1
    assert [_enabled(p) for p in (c.work_dir / "data" / "db").glob("radc_s43*.db")] == [20]


def test_a_replaced_metadata_snapshot_refuses_the_finished_runs(world):
    c = world.comparison()
    world.place_all(c)
    before = _folders(c)
    world.disable_image("img03.png")
    world._prepared = []
    (c.work_dir / isolation.METADATA_SNAPSHOT).unlink()
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "uniform_s42" in stop and "dataset_metadata_digest" in stop
    assert _folders(c) == before


def test_every_refused_finished_run_is_named_before_anything_trains(world):
    c = world.comparison()
    world.place_all(c, skip={"uniform_s42"})
    world.set_base(learning_rate=0.0002)
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert [name for name in QUEUE if f"{name} (run earlier)" in stop] == QUEUE[1:]
    assert stop.count("config.learning_rate") == 3


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"steps": 1000}, "config.max_train_steps"),
        ({"validation": {"every": 250, "noise_draws": 4, "holdout_fraction": 0.3, "split_seed": 0}},
         "config.validation_every_n_steps"),
        ({"validation": {"every": 500, "noise_draws": 1, "holdout_fraction": 0.3, "split_seed": 0}},
         "config.validation_noise_draws"),
        ({"validation": {"every": 500, "noise_draws": 4, "holdout_fraction": 0.2, "split_seed": 0}},
         "config.validation_holdout_fraction"),
        ({"arms": {"uniform": {"timestep_sampling": "uniform"},
                   "radc": {"timestep_sampling": "radc", "radc_start": 0.9, "radc_end": 0.2}}}, "config.radc_end"),
    ],
)
def test_a_changed_arm_seed_steps_or_validation_refuses_the_finished_run(world, change, key):
    world.place_all(world.comparison())
    stop = runner.run_queue(world.comparison(**change), world.seams())
    assert world.trainer_starts == 0
    assert key in stop


def test_dataset_snapshot_a_retry_with_a_changed_arm_table_refuses_the_finished_runs(world):
    def arms(last):
        return {"uniform": {"timestep_sampling": "uniform"},
                "table": {"noise_sampler": "band_table", "band_table": [0.02] * 7 + [last]}}

    def no_download(*args):
        raise RuntimeError("the weight download failed")

    first = world.comparison(arms=arms(0.86), allow_downloads=True)
    assert runner.run_queue(first, world.seams(prefetch=no_download)) == "the weight download failed"
    world.place_all(first)
    retry = world.comparison(arms=arms(0.85), allow_downloads=True)
    stop = runner.run_queue(retry, world.seams(prefetch=lambda *args: None))
    assert world.trainer_starts == 0
    assert "table_s42" in stop and "effective_sampler.band_table" in stop
    assert "uniform_s42" not in stop


def test_a_finished_run_without_an_identity_is_refused(world):
    c = world.comparison()
    world.place_finished(c, "uniform", 42, identity=False)
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "uniform_s42" in stop and "no recorded identity" in stop


def test_an_unchanged_experiment_reuses_its_finished_runs(world):
    c = world.comparison()
    world.place_all(c)
    assert runner.run_queue(c, world.seams()) is None
    assert world.trainer_starts == 0
    reused = [r for r in _records(c) if r.get("reused")]
    assert [r["label"] for r in reused] == QUEUE
    assert all(r["complete"] for r in reused)


def test_the_same_wrong_split_is_refused_before_a_reuse(world):
    c = world.comparison()
    world.place_all(c, mode="wrong_split_seed")
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0
    assert "split_seed" in stop


def test_a_run_refused_for_its_sampler_is_never_reused(world):
    world.default_mode = "wrong_sampler"
    c, stop = _run_all(world)
    reason = "the run's sampler is 'radc', not 'uniform'"
    assert reason in stop
    verdict = json.loads((c.work_dir / "logs" / "uniform_s42.verdict.json").read_text(encoding="utf-8"))
    assert verdict["accepted"] is False
    assert runner.is_complete(runner.run_dir(c, "uniform_s42", DEFINITION), c)
    world.default_mode = "ok"
    starts = world.trainer_starts
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == starts and reason in stop
    isolation.write_json(c.work_dir / "logs" / "uniform_s42.verdict.json",
                         {**verdict, "accepted": True, "stopped_for": None})
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == starts and reason in stop


def test_a_run_refused_for_its_applied_seed_is_never_reused(world):
    world.default_mode = "wrong_seed"
    c, stop = _run_all(world)
    assert "the run applied seed 7, not 42" in stop
    world.default_mode = "ok"
    starts = world.trainer_starts
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == starts and "the run applied seed 7, not 42" in stop


def test_a_finished_run_without_a_verdict_is_refused(world):
    c = world.comparison()
    world.place_finished(c, "uniform", 42)
    (c.work_dir / "logs" / "uniform_s42.verdict.json").unlink()
    stop = runner.run_queue(c, world.seams())
    assert world.trainer_starts == 0 and "no recorded verdict" in stop


def test_a_partial_run_is_moved_aside_never_appended_to(world):
    world.default_mode = "partial"
    c, stop = _run_all(world)
    assert "incomplete" in stop
    world.default_mode = "ok"
    world.place_all(c, skip={"uniform_s42"})
    assert runner.run_queue(c, world.seams()) is None
    assert world.trainer_starts == 2
    partial = list((c.work_dir / "partial").iterdir())
    assert len(partial) == 1
    moved = sorted(p.name for p in partial[0].iterdir())
    assert runner.run_dir(c, "uniform_s42", DEFINITION).name in moved
    assert "uniform_s42.log" in moved and "uniform_s42.identity.json" in moved
    steps = [json.loads(line)["step"] for line in
             (runner.run_dir(c, "uniform_s42", DEFINITION) / "validation_metrics.jsonl").read_text().splitlines()]
    assert steps == plan.passes(c.steps, c.validation.every)


def _work_files(c):
    """Every path under the work folder -> (bytes, mtime) of a file, or None for a folder; the lock
    file another process holds can't be read on Windows: its size and mtime stand for it."""
    out = {}
    for path in sorted(c.work_dir.rglob("*")):
        if path.name == runner.LOCK_FILE:
            content = (path.stat().st_size, path.stat().st_mtime_ns)
        else:
            content = (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else None
        out[path.relative_to(c.work_dir).as_posix()] = content
    return out


def _partial_on_disk(world):
    """A comparison whose first run is partial on disk, as an active run looks from outside."""
    world.default_mode = "partial"
    c, stop = _run_all(world)
    assert "incomplete" in stop
    world.default_mode = "ok"
    world.trainer_starts = world.backend_starts = 0
    return c


def _hold_lock(c, tmp_path):
    """A real child holding ``c``'s work-folder lock until it is killed."""
    code = ("import sys, time; sys.path.insert(0, sys.argv[1])\n"
            "from app.core.sampler_compare import plan, runner\n"
            "with runner.work_lock(plan.load_comparison(sys.argv[2])):\n"
            "    print('locked', flush=True); time.sleep(120)\n")
    child = subprocess.Popen([sys.executable, "-c", code, str(plan.BACKEND), str(tmp_path / "comparison.json")],
                             stdout=subprocess.PIPE, text=True, cwd=tmp_path)
    assert child.stdout.readline().strip() == "locked"
    return child


def test_a_second_launch_while_the_first_holds_the_work_folder_moves_nothing(world, tmp_path):
    c = _partial_on_disk(world)
    child = _hold_lock(c, tmp_path)
    try:
        before = _work_files(c)
        stop = runner.run_queue(c, world.seams())
        assert "another comparison is running in" in stop and str(c.work_dir) in stop
        assert world.trainer_starts == 0 and world.backend_starts == 0
        assert _work_files(c) == before
    finally:
        child.kill()
        child.wait(timeout=30)
    deadline = time.monotonic() + 30  # Windows drops a killed process's locks soon after, not at once
    while runner.lock_problem(c) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert runner.run_queue(c, world.seams()) is None  # the lock goes with its process


def test_a_taken_port_is_checked_before_a_partial_run_is_moved(world):
    c = _partial_on_disk(world)
    folder = runner.run_dir(c, "uniform_s42", DEFINITION)
    before = sorted(p.name for p in folder.iterdir())
    owner = listening_owner(world.port)
    try:
        stop = runner.run_queue(c, world.seams())
    finally:
        owner.close()
    assert "already taken" in stop
    assert sorted(p.name for p in folder.iterdir()) == before
    assert list((c.work_dir / "partial").iterdir()) == []


def test_the_status_file_carries_the_lowest_ram_between_writes(world):
    c = world.comparison()
    world.place_all(c, skip={"uniform_s42"})
    readings = iter([50 * GIB, 50 * GIB, 20 * GIB])
    stop = runner.run_queue(c, world.seams(available_ram_bytes=lambda: next(readings, 40 * GIB)))
    assert stop is None and world.trainer_starts == 1
    status = json.loads((c.work_dir / "status.json").read_text(encoding="utf-8"))
    assert status["min_available_ram_gib"] == 20.0


# ── Facts the runner copies from the product ────────────────────────────────


def test_the_fake_trainer_runs_the_products_passes():
    config = {"max_train_steps": 2000, "validation_every_n_steps": 500}
    assert fake_trainer.passes(config) == [s for s in range(2000) if is_due(s, 500, 2000)]


def test_the_run_folder_is_the_one_the_trainer_writes(world):
    c = world.comparison()
    names = plan.run_names(c, "radc", 42)
    expected = runner.BACKEND / "app" / "engine" / "core" / "pipeline" / "pipeline_optimization.py"
    source = expected.read_text(encoding="utf-8")
    assert re.search(r'run_name = f"\{lora_name\}_\{model_part\}"', source)
    assert "os.path.join(output_root, run_name)" in source
    folder = runner.run_dir(c, "radc_s42", DEFINITION)
    assert folder == Path(names["output_dir"]) / f"{names['lora_name']}_{model_part_from_definition_id(DEFINITION)}"


def _split(**changes):
    split = {"representatives": [{"key": "Cars/a.png", "path": "D:/x/a.png", "sha256": "1" * 64}],
             "holdout": ["Cars/a.png"], "split_seed": 0, "global_triggerword": "", "noise_draws": 4}
    return json.dumps({**split, **changes})


@pytest.mark.parametrize(
    "changes",
    [{}, {"noise_draws": 1}, {"representatives": [{"key": "Cars/a.png", "path": "E:/moved/a.png", "sha256": "1" * 64}]},
     {"split_seed": 1}, {"holdout": ["Cars/b.png"]}, {"global_triggerword": "ohwx"},
     {"representatives": [{"key": "Cars/a.png", "path": "D:/x/a.png", "sha256": "2" * 64}]},
     {"timestep_bands": 2}],
    ids=["same", "draws", "moved", "seed", "holdout", "trigger", "digest", "bands"],
)
def test_the_recorded_measurement_digest_agrees_with_same_measurement(changes):
    """The digest agrees with same_measurement on every key but one: the band count, which it
    leaves out on purpose so that digests already recorded stay valid. split_problem checks the
    band count by value instead."""
    earlier, content = _split(), _split(**changes)
    same_digest = runner._measured_digest(earlier) == runner._measured_digest(content)
    if "timestep_bands" in changes:
        # The deliberate exception: another measurement, and the same digest.
        assert same_digest and not vc.same_measurement(earlier, content)
    else:
        assert same_digest == vc.same_measurement(earlier, content)


def test_the_recorded_measurement_digest_is_unchanged_for_files_already_recorded():
    # A comparison in progress holds this digest in its comparison.json; another value would stop it
    # as changed since it was recorded. The band count is checked by value instead.
    recorded = "027da1c1678a27d4bd2ba53f5fdc8643a06c5af389802a81ff6a7813162e8b60"
    assert runner._measured_digest(_split(timestep_bands=8)) == recorded
    assert runner._measured_digest(_split()) == recorded
    assert runner._measured_digest(_split(timestep_bands=2)) == recorded


# ── Seeded tables and the controller ────────────────────────────────────────

def _files(root):
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("change", "key"),
    [("table", "config.band_table"), ("flag", "config.radc_controller_enabled"),
     ("recipe", "band_table_seed.resolutions")],
)
def test_dataset_snapshot_a_retry_with_another_seeded_table_controller_flag_or_recipe_is_refused(world, change, key):
    c = world.comparison(arms=SEEDED_ARMS)
    folder = world.place_finished(c, "ctrl", 42)
    first = world.prepared(c)
    assert runner.existing_run(c, "ctrl_s42", folder, first.requested["ctrl_s42"], first.manifest,
                               record=False)[0] == "reuse"
    if change == "table":
        world.seed_table = [0.125] * 6 + [0.1, 0.15]
    elif change == "flag":
        c = world.comparison(arms={**SEEDED_ARMS, "ctrl": SEEDED})
    else:
        world.seed_resolutions = [512]
    before = _files(c.work_dir)
    retry = runner.prepare(c, world.seams(), copy=False)
    state, why = runner.existing_run(c, "ctrl_s42", folder, retry.requested["ctrl_s42"], retry.manifest,
                                     record=False)
    assert state == "refuse" and key in why
    assert "ctrl_s42 (run earlier)" in runner.refused_runs(c, retry)
    assert _files(c.work_dir) == before


def test_every_requested_identity_of_a_seeded_arm_holds_the_resolved_table(world):
    world.seed_table = [0.1] * 4 + [0.15] * 4
    c = world.comparison(arms=SEEDED_ARMS)
    requested = world.prepared(c).requested
    for seed in c.seeds:
        identity = requested[plan.label("ctrl", seed)]
        assert identity["config"]["band_table"] == identity["effective_sampler"]["band_table"] == [0.1] * 4 + [0.15] * 4
        assert "band_table_seed" not in identity["config"]
        assert identity["band_table_seed"]["source"] == "family"
        assert "band_table_seed" not in requested[plan.label("family", seed)]


def test_a_controller_run_without_a_decision_line_is_refused(world):
    from app.engine.components.radc_controller import log as decision_log

    c = world.comparison(arms=SEEDED_ARMS)
    prepared = world.prepared(c)
    folder = world.place_finished(c, "ctrl", 42, mode="no_decisions")
    requested = prepared.requested["ctrl_s42"]
    assert runner.finished_run_problem(folder, c, "ctrl_s42", requested, prepared.manifest,
                                       record=False) == runner.NO_DECISION
    with open(folder / decision_log.LOG_NAME, "a", encoding="utf-8") as log:
        log.write(json.dumps({"schema": decision_log.LOG_SCHEMA, "event": "resume", "step": 0}) + "\n")
    assert runner.finished_run_problem(folder, c, "ctrl_s42", requested, prepared.manifest,
                                       record=False) == runner.NO_DECISION
    with open(folder / decision_log.LOG_NAME, "a", encoding="utf-8") as log:
        log.write(json.dumps({"schema": decision_log.LOG_SCHEMA, "step": 500, "action": "hold", "version": 0,
                              "reasons": [], "segment": 1, "lineage": ["a"]}) + "\n")
    assert runner.finished_run_problem(folder, c, "ctrl_s42", requested, prepared.manifest, record=False) is None
    # An arm without the controller asks for no log.
    family = world.place_finished(c, "family", 42)
    assert runner.finished_run_problem(family, c, "family_s42", prepared.requested["family_s42"], prepared.manifest,
                                       record=False) is None


def test_the_facts_seam_gets_the_reference_jobs_resolutions_bands_steps_and_draws(world):
    contexts = []

    def facts(definition_id, arms, env, context):
        contexts.append(context)
        return world.world_facts(definition_id, arms, env, context)

    c = world.comparison(arms=SEEDED_ARMS)
    runner.prepare(c, world.seams(facts=facts), copy=False)
    assert contexts == [{"resolutions": None, "bands": 8, "steps": 2000, "noise_draws": 4, "num_frames": None}]
    world.set_base(resolutions=[512, 768], validation_timestep_bands=16, num_frames=49)
    runner.prepare(c, world.seams(facts=facts), copy=False)
    assert contexts[-1] == {"resolutions": [512, 768], "bands": 16, "steps": 2000, "noise_draws": 4,
                            "num_frames": 49}


# ── A comparison that names its family ──────────────────────────────────────


def test_a_family_key_leaves_every_run_identity_as_it_was(world):
    plain = runner.prepare(world.comparison(arms=SEEDED_ARMS), world.seams(), copy=False)
    named = runner.prepare(world.comparison(arms=SEEDED_ARMS, family="moss_image"), world.seams(), copy=False)
    assert named.requested == plain.requested


def test_folder_lock_is_the_work_lock(world):
    c = world.comparison()
    child = hold_lock(c.work_dir, world.root)
    try:
        assert runner.lock_problem(c) is not None
        assert runner.folder_lock_problem(c.work_dir, "x") == "x"
    finally:
        end(child)
    assert runner.lock_problem(c) is None
    assert runner.folder_lock_problem(c.work_dir, "x") is None


def test_the_folder_lock_is_reentrant_in_its_own_process(world):
    c = world.comparison()
    world.place_all(c)
    with runner.folder_lock(c.work_dir, "x"):
        with runner.folder_lock(c.work_dir, "x"), runner.work_lock(c):
            assert runner.lock_problem(c) is None
            assert launch.run(c, world.seams(), report_only=True).code == 0
    child = hold_lock(c.work_dir, world.root)
    end(child)


@pytest.mark.parametrize("copy", [False, True])
def test_a_reference_job_of_another_family_is_refused_before_the_facts_child(world, copy):
    world.add_job("job-x", "sdxl_base_1.0", "sdxl")
    c = world.comparison(reference_job="job-x", family=FAMILY_2)

    def facts(*args, **kwargs):
        raise AssertionError("the facts child was asked")

    with pytest.raises(plan.ConfigError) as refused:
        runner.prepare(c, world.seams(facts=facts), copy=copy)
    assert str(refused.value) == f"the reference job job-x trains the family 'sdxl', not '{FAMILY_2}'"
    assert not c.work_dir.exists()


def test_every_definition_names_the_family_the_registry_gives_it():
    from app.engine.models.registry import ModelRegistry, registry

    registry.load_definitions(ModelRegistry._central_definitions_dir())
    assert ModelRegistry._definitions
    for definition_id, definition in ModelRegistry._definitions.items():
        assert runner.definition_family(definition_id) == definition.family, definition_id
    assert runner.definition_family("no-such-definition") is None


@pytest.mark.parametrize("copy", [False, True])
def test_a_reference_job_of_another_family_is_refused_on_every_path(world, copy):
    c = world.comparison(family=FAMILY_2)
    with pytest.raises(plan.ConfigError) as refused:
        runner.prepare(c, world.seams(), copy=copy)
    assert str(refused.value) == f"the reference job job-1 trains the family 'moss_image', not '{FAMILY_2}'"
    assert not (c.work_dir / isolation.DATASET_FOLDER).exists()
