"""The restart launcher's heartbeat cadence, on a clock the test moves.

The subprocess tests in ``test_restart_launcher.py`` prove the beat reaches a
real console; how often it comes is a question about time, so it is asked on a
clock the test owns. Only the watch loop's inputs are stood in (its clock, its
port probe, its child); the narration itself, ``say`` included, is the shipped
code. Nothing here opens a port.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
import restart_launcher  # noqa: E402
from tests.support.launcher_console import STILL_STARTING, beats  # noqa: E402

#: Where the virtual clock starts. Not zero: at zero, a time measured from the
#: start and the clock's own reading are the same number, and a launcher that
#: confused the two would pass.
START = 1000.0


class _VirtualClock:
    """The launcher's ``time`` module, on a clock only ``sleep`` moves.

    Any name it does not define raises, so a launcher that starts reading
    another clock fails here instead of quietly running on real time.
    """

    strftime = staticmethod(time.strftime)
    gmtime = staticmethod(time.gmtime)

    def __init__(self) -> None:
        self.now = START
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def __getattr__(self, name: str):
        raise AttributeError(f"the virtual clock has no {name!r}; the launcher "
                             "must not read a clock the test does not move")


class _ChildStillRunning:
    pid = 4242

    def poll(self) -> None:
        return None


class _ConsoleThatTimesBeats(io.StringIO):
    """The console the real ``say`` writes to; it notes the virtual time at
    which each heartbeat line arrives."""

    def __init__(self, clock: _VirtualClock) -> None:
        super().__init__()
        self._clock = clock
        self.beat_times: list[float] = []

    def write(self, text: str) -> int:
        if STILL_STARTING in text:
            self.beat_times.append(self._clock.now)
        return super().write(text)


def _watch_virtually(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     serves_at: float | None, bound: float,
                     ) -> tuple[int, _ConsoleThatTimesBeats, _VirtualClock]:
    """Run the real ``_watch`` on a :class:`_VirtualClock`, serving *serves_at*
    seconds after it starts (``None``: never) and giving up at *bound*."""
    clock = _VirtualClock()
    monkeypatch.setattr(restart_launcher, "time", clock)
    monkeypatch.setattr(restart_launcher, "is_listening",
                        lambda host, port: (serves_at is not None
                                            and clock.now >= START + serves_at))
    console = _ConsoleThatTimesBeats(clock)
    log = restart_launcher.open_log(str(tmp_path / "restart.log"))
    try:
        code = restart_launcher._watch(log, _ChildStillRunning(), "127.0.0.1", 8137,
                                       bound, console=console)
    finally:
        log.close()
    return code, console, clock


@pytest.mark.parametrize(("serves_at", "beat_times"), [
    (0.0, []),
    (10.25, [10.0]),
    (35.0, [10.0, 20.0, 30.0]),
])
def test_watch_says_still_starting_once_per_interval_until_it_serves(
        tmp_path, monkeypatch, serves_at, beat_times):
    code, console, clock = _watch_virtually(tmp_path, monkeypatch, serves_at, 300.0)

    assert code == 0
    text = console.getvalue()
    lines = beats(text)
    assert len(lines) == len(beat_times), text
    for beat, at in zip(lines, beat_times):
        assert f"still starting... {at:.0f}s elapsed (pid 4242)" in beat, text
    assert f"serving http://127.0.0.1:8137 after {serves_at:.0f}s" in text.splitlines()[-1]
    assert clock.sleeps == [0.25] * int(serves_at / 0.25)
    assert console.beat_times == [START + at for at in beat_times]


def test_a_start_that_never_serves_speaks_until_the_bound(tmp_path, monkeypatch):
    code, console, _ = _watch_virtually(tmp_path, monkeypatch, None, 25.0)

    assert code == 1
    text = console.getvalue()
    assert "still not serving 127.0.0.1:8137 after 25s" in text.splitlines()[-1], text
    assert console.beat_times == [START + 10.0, START + 20.0]


def test_the_cadence_under_test_is_the_production_interval():
    assert restart_launcher.HEARTBEAT_INTERVAL == 10.0


def test_the_poll_under_test_is_the_production_poll():
    """The expected sleeps above are written as 0.25 s each."""
    assert restart_launcher._POLL_INTERVAL == 0.25


def test_the_virtual_clock_refuses_a_name_it_does_not_know():
    with pytest.raises(AttributeError, match="perf_counter"):
        _VirtualClock().perf_counter  # noqa: B018 - the lookup is the subject
