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
exercised — they share the one ``asyncio.wait_for`` in ``endpoint_readiness``.
The caption listing ALSO receives the bound as its httpx timeout, so that
test takes the inner timeout away (the real listing runs with none) and
asserts the outer bound's value and that it cancelled the listing; the
refine listing runs on the client's own 120 s, which only the outer bound
can cut short. The real timer is armed through a spy that records its bound.

No test reads a clock or asserts an elapsed time: a loaded host only makes
them slower. Mutations that turn the silent tests red:

- M1, drop the ``wait_for``: the test's own ``_DEADLINE_S`` fails.
- M2, a literal bound instead of ``PROBE_TIMEOUT_S``: the recorded bound.
- M3, a literal httpx timeout in the caption listing: the listing's timeout.

The positive control disarms the timer (see its docstring for why and for
the mutations that turn it red).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import socket
import sys

import pytest

from app.core.llm import openai_compat, provider_settings, refine_guard
from app.core.llm.ollama_client import OllamaClient

#: Patched-in bound for the behavioural tests. Its value is asserted, never
#: raced: a slow host makes the tests slower, not red.
_TEST_BOUND_S = 0.05
#: The tests' own hang deadline, far above any load race: a removed bound
#: fails HERE instead of waiting out the client's 120 s or hanging the suite.
_DEADLINE_S = 30.0


@pytest.fixture
def silent_port():
    """A loopback port whose listener never reads or answers."""
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        yield srv.getsockname()[1]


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


def test_the_probe_bound_tests_read_no_clock() -> None:
    """The silent tests decide by which layer ended the wait and with which
    bound, never by elapsed wall time: a loaded host must not turn them red."""
    assert "time" not in vars(sys.modules[__name__])
    for test in (test_refine_probe_of_a_silent_endpoint_is_unreachable_within_the_bound,
                 test_caption_probe_of_a_silent_endpoint_is_unreachable_within_the_bound):
        source = inspect.getsource(test)
        assert "perf_counter" not in source, test.__name__
        assert "elapsed" not in source, test.__name__


def test_shipped_bound_is_a_few_seconds() -> None:
    """The constant the UI waits on: single digits, never the client's 120 s."""
    assert 0 < refine_guard.PROBE_TIMEOUT_S <= 5.0


def test_refine_probe_of_a_silent_endpoint_is_unreachable_within_the_bound(
        monkeypatch, silent_port) -> None:
    """The refine listing runs on the client's 120 s inference timeout, so
    only the outer bound can end it before the test's deadline: the verdict
    proves that bound fired, and the spy that it was ``PROBE_TIMEOUT_S``."""
    monkeypatch.setattr(refine_guard, "PROBE_TIMEOUT_S", _TEST_BOUND_S)
    spy = _BoundSpy(armed=True)
    monkeypatch.setattr(refine_guard, "asyncio", spy)
    url = f"http://127.0.0.1:{silent_port}"

    ready = _run(refine_guard.refine_readiness(OllamaClient(base_url=url)))

    assert ready.available is False
    assert ready.reason == refine_guard.unreachable_reason(url), ready.reason
    assert spy.bounds == [_TEST_BOUND_S]


def test_caption_probe_of_a_silent_endpoint_is_unreachable_within_the_bound(
        monkeypatch, silent_port) -> None:
    """The caption listing is the real async client against the real silent
    socket, with its own httpx timeout taken away: only the outer bound can
    end it, so the verdict proves that bound fired, with ``PROBE_TIMEOUT_S``,
    and cancelled the listing. The listing still records the timeout the probe
    handed it."""
    monkeypatch.setattr(refine_guard, "PROBE_TIMEOUT_S", _TEST_BOUND_S)
    spy = _BoundSpy(armed=True)
    monkeypatch.setattr(refine_guard, "asyncio", spy)
    listing = _ListingSpy(openai_compat.list_models_async)
    monkeypatch.setattr(openai_compat, "list_models_async", listing)
    base = f"http://127.0.0.1:{silent_port}/v1"
    mgr = _FakeSettingsManager(
        {provider_settings.MODULE: {"providers": {"custom": {"base_url": base}}}})
    monkeypatch.setattr(provider_settings, "_manager", lambda: mgr)

    ready = _run(refine_guard.caption_provider_readiness("custom", "llava:13b"))

    assert ready.available is False
    assert ready.reason == refine_guard.unreachable_reason(
        base, refine_guard.CAPTION_SURFACE), ready.reason
    assert spy.bounds == [_TEST_BOUND_S]
    assert listing.timeouts == [_TEST_BOUND_S]
    assert listing.base_urls == [base]
    assert listing.ended == ["cancelled"]


class _BoundSpy:
    """Stands in for the ``asyncio`` name inside ``refine_guard``.

    ``wait_for`` and ``timeout`` record the bound they were asked for. Unarmed,
    they arm no timer; armed, they arm the real one with that bound. Every
    other attribute is the real module's.
    """

    def __init__(self, armed: bool = False) -> None:
        self.armed = armed
        self.bounds: list[float] = []

    async def wait_for(self, aw, timeout):
        self.bounds.append(timeout)
        if self.armed:
            return await asyncio.wait_for(aw, timeout)
        return await aw

    def timeout(self, delay):
        self.bounds.append(delay)
        if self.armed:
            return asyncio.timeout(delay)
        return contextlib.nullcontext()

    def __getattr__(self, name):
        return getattr(asyncio, name)


class _ListingSpy:
    """Stands in for ``openai_compat.list_models_async``: records what the
    probe asked for and how the call ended, and awaits the real listing with
    NO httpx timeout, so nothing but the probe's outer bound can end it."""

    def __init__(self, real) -> None:
        self.real = real
        self.base_urls: list[str] = []
        self.timeouts: list[float] = []
        self.ended: list[str] = []

    async def __call__(self, *, base_url: str, api_key: str | None,
                       timeout: float) -> list[str]:
        self.base_urls.append(base_url)
        self.timeouts.append(timeout)
        try:
            models = await self.real(base_url=base_url, api_key=api_key, timeout=None)
        except asyncio.CancelledError:
            self.ended.append("cancelled")
            raise
        except BaseException as e:
            self.ended.append(type(e).__name__)
            raise
        self.ended.append("returned")
        return models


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
    monkeypatch.setattr(refine_guard, "PROBE_TIMEOUT_S", _TEST_BOUND_S)
    spy = _BoundSpy()
    monkeypatch.setattr(refine_guard, "asyncio", spy)
    fake_ollama.models[:] = ["qwen2.5:7b-instruct"]

    def live(coro):
        return asyncio.run(asyncio.wait_for(coro, _DEADLINE_S))

    ready = live(refine_guard.refine_readiness(
        OllamaClient(base_url=fake_ollama.url), "qwen2.5:7b-instruct"))
    assert ready.available is True
    assert ready.reason is None
    assert ready.installed == ["qwen2.5:7b-instruct"]

    missing = live(refine_guard.refine_readiness(
        OllamaClient(base_url=fake_ollama.url), "gemma3:12b"))
    assert missing.available is True
    assert missing.reason == refine_guard.model_missing_reason(
        "gemma3:12b", fake_ollama.url)

    assert spy.bounds == [_TEST_BOUND_S, _TEST_BOUND_S]
    assert fake_ollama.hits == ["/api/tags", "/api/tags"]
