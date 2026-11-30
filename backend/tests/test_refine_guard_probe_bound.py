# backend/tests/test_refine_guard_probe_bound.py
"""LANE-70 — the readiness probe is bounded, in ONE place, to a few seconds.

The user, signing UAT round 7 (7.4): *"it takes a while until 'Generate'
becomes available when switching from OpenAI to ollama."* The CTA waits on
``refine_guard.endpoint_readiness``; before this lane the refine probe ran on
``OllamaClient``'s 120 s inference timeout and the caption probe on its own
10 s, so an endpoint that ACCEPTS the connection and never answers held the
button for that long. A model listing answers in well under a second or it
is not an endpoint the CTA should wait on — the sentence says "unreachable".

The endpoint under test is a REAL socket that listens and never accepts
(connections complete in the kernel backlog and then hang), the shape a
wedged server or a firewall's black-hole presents. Both entry points are
exercised — they share the one bound in ``endpoint_readiness``. Each silent
test runs the real listing with NO httpx timeout, so only the outer bound can
end it, and proves that bound did: the spy's armed timer fired (with
``PROBE_TIMEOUT_S``), the listing was cancelled (read inside the event loop,
before ``asyncio.run``'s shutdown cancels anything), and the listener holds a
pending connection. The armed timer starts only once the listener holds that
connection, so a slow host cannot fire it before the silent socket is reached.

No test reads a clock or asserts an elapsed time: a loaded host only makes
them slower. Mutations that turn the silent tests red:

- M1, drop the bound: the test's own ``_DEADLINE_S`` fails.
- M2, a literal bound instead of ``PROBE_TIMEOUT_S``: the recorded bound.
- M3, a literal httpx timeout in the caption listing: the listing's timeout.
- M4, ``asyncio.shield`` around the listing: the listing is not cancelled.
- M5, a listing that fails fast (``ConnectError``): no timer fired, nothing
  cancelled, the listener never reached.

The bound may be ``asyncio.wait_for`` or ``async with asyncio.timeout``: the
spy records and arms either. The positive control disarms the timer (see its
docstring for why and for the mutations that turn it red).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import pathlib
import select
import socket
from collections.abc import Callable

import httpx
import pytest

from app.core.llm import openai_compat, provider_settings, refine_guard
from app.core.llm.ollama_client import OllamaClient

#: Patched-in bound for the behavioural tests. Its value is asserted, never
#: raced: a slow host makes the tests slower, not red.
_TEST_BOUND_S = 0.05
#: The tests' own hang deadline, far above any load race: a removed bound
#: fails HERE instead of hanging the suite.
_DEADLINE_S = 30.0
#: How often the armed timer looks for the listener's pending connection.
_POLL_S = 0.001


@pytest.fixture
def silent_listener():
    """A loopback listener that never accepts, reads or answers."""
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        yield srv


def _has_pending_connection(srv: socket.socket) -> bool:
    """A connection the kernel completed and nobody accepted."""
    return bool(select.select([srv], [], [], 0)[0])


@pytest.fixture(scope="module", autouse=True)
def _refine_guard_is_left_as_found():
    """The module's patches (the ``asyncio`` name, the bound) are undone:
    compared, after the last test, against what was bound before the first.
    Module scope on purpose: it tears down after every test's ``monkeypatch``,
    whatever order other autouse fixtures set up in."""
    asyncio_before = refine_guard.asyncio
    bound_before = refine_guard.PROBE_TIMEOUT_S
    listing_before = openai_compat.list_models_async
    yield
    assert refine_guard.asyncio is asyncio_before
    assert refine_guard.PROBE_TIMEOUT_S == bound_before
    assert openai_compat.list_models_async is listing_before


class _FakeSettingsManager:
    def __init__(self, modules: dict[str, dict]) -> None:
        self.modules = modules

    def get_module_settings(self, module):
        return self.modules.get(module, {})

    def update_module_settings(self, module, settings):
        self.modules.setdefault(module, {}).update(settings)


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, _DEADLINE_S))


def _patch_bound(monkeypatch, *, armed: bool,
                 reached: Callable[[], bool] | None = None) -> _BoundSpy:
    """Patch ``PROBE_TIMEOUT_S`` to ``_TEST_BOUND_S`` and install a
    ``_BoundSpy`` as ``refine_guard``'s ``asyncio``."""
    monkeypatch.setattr(refine_guard, "PROBE_TIMEOUT_S", _TEST_BOUND_S)
    spy = _BoundSpy(armed=armed, reached=reached)
    monkeypatch.setattr(refine_guard, "asyncio", spy)
    return spy


_CLOCK_MODULES = {"time", "datetime"}
_CLOCK_NAMES = {"monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns",
                "process_time", "time", "time_ns", "now", "utcnow", "today"}


def test_the_probe_bound_tests_read_no_clock() -> None:
    """The silent tests decide by which layer ended the wait and with which
    bound, never by elapsed wall time: a loaded host must not turn them red.
    Walks the whole module, helpers included: no ``time``/``datetime`` import,
    and no clock read by name or attribute (``monotonic()``, ``loop.time()``,
    ``asyncio.get_running_loop().time()``, ``datetime.now()``)."""
    tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    reads: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            reads += [a.name for a in node.names
                      if a.name.split(".")[0] in _CLOCK_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _CLOCK_MODULES:
                reads.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Attribute) and node.attr in _CLOCK_NAMES:
            reads.append(ast.unparse(node))
        elif isinstance(node, ast.Name) and node.id in _CLOCK_NAMES:
            reads.append(node.id)
    assert reads == []


def test_shipped_bound_is_a_few_seconds() -> None:
    """The constant the UI waits on: single digits, never the client's 120 s."""
    assert 0 < refine_guard.PROBE_TIMEOUT_S <= 5.0


def test_refine_probe_of_a_silent_endpoint_is_unreachable_within_the_bound(
        monkeypatch, silent_listener) -> None:
    """The refine listing is the real ``OllamaClient.list_models`` against the
    real silent socket, on an httpx client with no timeout at all: only the
    outer bound can end it, and the test proves it did — the armed timer
    fired with ``PROBE_TIMEOUT_S`` and cancelled the listing."""
    spy = _patch_bound(monkeypatch, armed=True,
                       reached=lambda: _has_pending_connection(silent_listener))
    url = f"http://127.0.0.1:{silent_listener.getsockname()[1]}"

    async def go():
        async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as http:
            client = OllamaClient(base_url=url, client=http)
            listing = _ListingSpy(client.list_models)
            client.list_models = listing
            ready = await refine_guard.refine_readiness(client)
            return ready, listing.cancelled

    ready, cancelled = _run(go())

    assert ready.available is False
    assert ready.reason == refine_guard.unreachable_reason(url), ready.reason
    assert spy.bounds == [_TEST_BOUND_S]
    assert spy.timeouts == 1
    assert cancelled
    assert _has_pending_connection(silent_listener)


def test_caption_probe_of_a_silent_endpoint_is_unreachable_within_the_bound(
        monkeypatch, silent_listener) -> None:
    """The caption listing is the real async client against the real silent
    socket, with its own httpx timeout taken away: only the outer bound can
    end it, so the test proves that bound fired, with ``PROBE_TIMEOUT_S``,
    and cancelled the listing. The listing still records the timeout the probe
    handed it."""
    spy = _patch_bound(monkeypatch, armed=True,
                       reached=lambda: _has_pending_connection(silent_listener))
    listing = _ListingSpy(openai_compat.list_models_async)
    monkeypatch.setattr(openai_compat, "list_models_async", listing)
    base = f"http://127.0.0.1:{silent_listener.getsockname()[1]}/v1"
    mgr = _FakeSettingsManager(
        {provider_settings.MODULE: {"providers": {"custom": {"base_url": base}}}})
    monkeypatch.setattr(provider_settings, "_manager", lambda: mgr)

    async def go():
        ready = await refine_guard.caption_provider_readiness("custom", "llava:13b")
        return ready, listing.cancelled

    ready, cancelled = _run(go())

    assert ready.available is False
    assert ready.reason == refine_guard.unreachable_reason(
        base, refine_guard.CAPTION_SURFACE), ready.reason
    assert spy.bounds == [_TEST_BOUND_S]
    assert spy.timeouts == 1
    assert listing.calls == [(base, _TEST_BOUND_S)]
    assert cancelled
    assert _has_pending_connection(silent_listener)


class _BoundSpy:
    """Stands in for the ``asyncio`` name inside ``refine_guard``.

    ``wait_for`` and ``timeout`` record the bound they were asked for.
    Unarmed, they arm no timer. Armed, they arm a real ``asyncio.timeout``
    that fires the bound's delay after ``reached()`` first holds, and count
    in ``timeouts`` each wait that timer ended (its own deadline expired, not
    a ``TimeoutError`` from another layer). Every other attribute is the real
    module's.
    """

    def __init__(self, armed: bool = False,
                 reached: Callable[[], bool] | None = None) -> None:
        self.armed = armed
        self.reached = reached
        self.bounds: list[float] = []
        self.timeouts = 0

    async def wait_for(self, aw, timeout):
        self.bounds.append(timeout)
        if not self.armed:
            return await aw
        async with self._armed(timeout):
            return await aw

    def timeout(self, delay):
        self.bounds.append(delay)
        if not self.armed:
            return contextlib.nullcontext()
        return self._armed(delay)

    @contextlib.asynccontextmanager
    async def _armed(self, delay):
        deadline = asyncio.timeout(None)
        try:
            async with deadline:
                fire = asyncio.create_task(self._fire_once_reached(deadline, delay))
                try:
                    yield
                finally:
                    fire.cancel()
        except TimeoutError:
            # Only this spy's own deadline counts: a TimeoutError from any
            # other layer (an inner timeout) is no evidence the bound fired.
            if deadline.expired():
                self.timeouts += 1
            raise

    async def _fire_once_reached(self, deadline, delay) -> None:
        if self.reached is not None:
            while not self.reached():
                await asyncio.sleep(_POLL_S)
        await asyncio.sleep(delay)
        deadline.reschedule(0)  # a deadline already past: the timer fires now

    def __getattr__(self, name):
        return getattr(asyncio, name)


class _ListingSpy:
    """Stands in for a listing (``OllamaClient.list_models`` or
    ``openai_compat.list_models_async``): records each call's
    ``(base_url, timeout)`` where a timeout is passed, and whether a
    cancellation ended it, and awaits the real listing with NO httpx timeout,
    so nothing but the probe's outer bound can end it."""

    def __init__(self, real, inner_bound: float | None = None) -> None:
        self.real = real
        self.inner_bound = inner_bound
        self.calls: list[tuple[str, float | None]] = []
        self.cancelled = False

    async def __call__(self, **kwargs) -> list[str]:
        if "timeout" in kwargs:
            self.calls.append((kwargs["base_url"], kwargs["timeout"]))
            # Explicitly no timeout in any phase; a bare None reads as "unset".
            kwargs["timeout"] = httpx.Timeout(None)
        # ``inner_bound`` (the control test only): a timeout layer of its own
        # inside the outer bound, which must not count as the outer's.
        async with asyncio.timeout(self.inner_bound):
            try:
                return await self.real(**kwargs)
            except asyncio.CancelledError:
                self.cancelled = True
                raise


def test_an_inner_timeout_is_not_counted_as_the_outer_bound(
        monkeypatch, silent_listener) -> None:
    """Another timeout layer inside the probe's bound ends the listing first
    (it starts before the armed timer and is shorter): the spy must not count
    that ``TimeoutError`` as its own timer firing — only its own deadline's
    expiry is the outer bound's evidence."""
    spy = _patch_bound(monkeypatch, armed=True,
                       reached=lambda: _has_pending_connection(silent_listener))
    url = f"http://127.0.0.1:{silent_listener.getsockname()[1]}"

    async def go():
        async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as http:
            client = OllamaClient(base_url=url, client=http)
            listing = _ListingSpy(client.list_models, inner_bound=_TEST_BOUND_S / 5)
            client.list_models = listing
            ready = await refine_guard.refine_readiness(client)
            return ready, listing.cancelled

    ready, cancelled = _run(go())

    assert ready.available is False
    assert ready.reason == refine_guard.unreachable_reason(url), ready.reason
    assert spy.bounds == [_TEST_BOUND_S]
    assert cancelled
    assert spy.timeouts == 0


def test_positive_control_an_answering_endpoint_is_judged_not_timed_out(
        monkeypatch, fake_ollama) -> None:
    """The bound must wrap the listing, not replace it: the real client reaches
    the real socket, its answer decides the verdict, and the probe asked for
    ``PROBE_TIMEOUT_S`` — recorded, with the timer disarmed: a live answer raced
    against a short bound is decided by the host's load (client construction
    alone can spend most of it). Its hang bound is ``_DEADLINE_S``.

    Red when the timeout replaces the call (``raise TimeoutError``: the
    verdict; a canned list under the bound: no ``/api/tags`` hit), the bound
    is dropped (no recorded bound), or it is a literal, not ``PROBE_TIMEOUT_S``
    (the wrong recorded bound)."""
    spy = _patch_bound(monkeypatch, armed=False)
    fake_ollama.models[:] = ["qwen2.5:7b-instruct"]

    ready = _run(refine_guard.refine_readiness(
        OllamaClient(base_url=fake_ollama.url), "qwen2.5:7b-instruct"))
    assert ready.available is True
    assert ready.reason is None
    assert ready.installed == ["qwen2.5:7b-instruct"]

    missing = _run(refine_guard.refine_readiness(
        OllamaClient(base_url=fake_ollama.url), "gemma3:12b"))
    assert missing.available is True
    assert missing.reason == refine_guard.model_missing_reason(
        "gemma3:12b", fake_ollama.url)

    assert spy.bounds == [_TEST_BOUND_S, _TEST_BOUND_S]
    assert fake_ollama.hits == ["/api/tags", "/api/tags"]
