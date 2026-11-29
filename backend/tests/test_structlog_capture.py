"""The shared structlog capture sees events whatever the worker ran before.

Each test strands a real logger in-process, the way an earlier test in the
same xdist worker would: the logger logs once (so its cached ``bind`` holds the
processor list configured then), and ``setup_logging`` rebinds the config to a
new list. A raw ``capture_logs`` then reads an empty log; the shared capture
must not.
"""

from __future__ import annotations

import structlog
from structlog.testing import capture_logs

from app.core.logger import setup_logging
from app.engine.factories import quantization as quantization_module
from app.engine.utils import vram_estimator
from tests.support.structlog_capture import capture_structlog, drop_cached_binds, logging_restored_ctx

_ESTIMATOR = vram_estimator.logger
_QUANTIZATION = quantization_module.logger


def _strand(*proxies) -> None:
    for proxy in proxies:
        proxy.warning("probe_bind")
    setup_logging(include_file_handler=False)


def test_a_raw_capture_misses_a_stranded_module_logger_and_the_shared_capture_sees_it(logging_restored):
    _strand(_ESTIMATOR)

    with capture_logs() as raw:
        _ESTIMATOR.warning("probe_stranded", n=1)
    assert raw == []

    with capture_structlog() as logs:
        _ESTIMATOR.warning("probe_stranded", n=1)
    assert logs == [{"event": "probe_stranded", "n": 1, "log_level": "warning"}]


def test_the_shared_capture_sees_every_stranded_module_logger(logging_restored):
    _strand(_ESTIMATOR, _QUANTIZATION)

    with capture_structlog() as logs:
        _ESTIMATOR.warning("probe_a")
        _QUANTIZATION.warning("probe_b")
    assert [e["event"] for e in logs] == ["probe_a", "probe_b"]


def test_a_plain_capture_after_the_shared_capture_still_sees_the_event(logging_restored):
    """Nothing the shared capture does may strand a later plain capture."""
    _strand(_ESTIMATOR)

    with capture_structlog():
        pass
    with capture_logs() as logs:
        _ESTIMATOR.warning("probe_after")
    assert len(logs) == 1


def test_a_generator_named_in_also_is_repaired_on_entry_and_exit(logging_restored):
    held = structlog.get_logger("held_generator")
    held.warning("probe_bind")
    setup_logging(include_file_handler=False)

    with capture_structlog(also=(p for p in [held])) as logs:
        held.warning("probe_held")
    assert [e["event"] for e in logs] == ["probe_held"]
    assert "bind" not in held.__dict__


def test_the_restore_teardown_leaves_no_module_logger_stranded():
    """The binds must be taken INSIDE the window, after its reconfiguration.

    A bind taken before the reconfiguration holds the list the restore puts
    back, and would pass with no cleanup at all; so any bind an earlier test
    left is dropped first, then the window reconfigures, then each proxy binds.
    """
    drop_cached_binds()

    with logging_restored_ctx():
        setup_logging(include_file_handler=False)
        _ESTIMATOR.warning("probe_bind")
        _QUANTIZATION.warning("probe_bind")

        setup_logging(include_file_handler=False)
        with capture_logs() as inside:
            _ESTIMATOR.warning("probe_inside")
            _QUANTIZATION.warning("probe_inside")
        assert inside == [], "the strand did not take: this test proves nothing"

    with capture_logs() as after:
        _ESTIMATOR.warning("probe_after")
        _QUANTIZATION.warning("probe_after")
    assert len(after) == 2


class _Holder:
    def __init__(self) -> None:
        self.logger = structlog.get_logger("held")


def test_an_instance_held_logger_is_captured_only_when_named(logging_restored):
    """BOUNDARY: the scan covers module attributes only.

    A proxy held on an instance is not reached by the scan of ``sys.modules``,
    so a test that logs through one must name it with ``also=``.
    """
    holder = _Holder()
    _strand(holder.logger)

    with capture_structlog() as unnamed:
        holder.logger.warning("probe_held")
    assert unnamed == []

    with capture_structlog(also=[holder.logger]) as named:
        holder.logger.warning("probe_held")
    assert [e["event"] for e in named] == ["probe_held"]
