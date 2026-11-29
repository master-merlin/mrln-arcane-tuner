"""One structlog capture for every test, whatever the worker ran before it.

``setup_logging`` configures structlog with ``cache_logger_on_first_use=True``
(app/core/logger.py), so a module-level logger proxy freezes a bound logger
the first time it logs, and with it the processor LIST INSTANCE configured at
that moment (structlog/_config.py). ``structlog.testing.capture_logs`` installs
itself by refilling the CURRENTLY configured list in place
(structlog/testing.py), whereas ``configure(processors=...)`` rebinds the
config to a NEW list. Any ``setup_logging`` between a proxy's first log call
and a capture therefore strands that proxy on a list the capture never
touches, and the capture comes back empty: which xdist worker that happens in
is luck.

``capture_structlog`` drops the cached ``bind`` of every module-level proxy in
``sys.modules`` before it opens ``capture_logs``, so each proxy re-binds on the
capture's list. Two limits stay, each pinned by a test:

- a proxy held on an INSTANCE or a CLASS (``self.logger = ...``, as many
  engine classes do), not a module attribute, is not reached by the scan;
  name it with ``also=`` (test_structlog_capture.py);
- a reconfiguration INSIDE the capture window orphans the capture's own list,
  and nothing done before the capture can reach forward to it
  (``test_a_reconfiguration_inside_the_capture_window_loses_the_event``).
"""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Iterable, Iterator
from typing import Any

import structlog
from structlog.testing import capture_logs

from app.core.logger import _NOISY_DOWNLOAD_LOGGERS

_PROXY_TYPE = type(structlog.get_logger())


def drop_cached_binds(also: Iterable[Any] = ()) -> None:
    """Forget the cached ``bind`` of every module-level proxy, and of each in ``also``.

    Each proxy then binds again, on its next log call, against whatever
    processor list is configured at that moment.
    """
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for value in list(namespace.values()):
            if type(value) is _PROXY_TYPE:
                value.__dict__.pop("bind", None)
    for proxy in also:
        proxy.__dict__.pop("bind", None)


@contextlib.contextmanager
def capture_structlog(also: Iterable[Any] = ()) -> Iterator[list[dict[str, Any]]]:
    """Yield the captured event dicts, as ``capture_logs`` does, whatever ran before.

    Every module-level proxy (and each in ``also``) re-binds on the capture's
    processor list; see the module docstring for the mechanism and its limits.
    """
    also = tuple(also)  # walked again on exit: an iterator would be spent
    drop_cached_binds(also)
    try:
        with capture_logs() as logs:
            yield logs
    finally:
        # Leave no proxy bound to the capture's list, whatever structlog's
        # teardown does with it: the next caller binds afresh.
        drop_cached_binds(also)


# Every logger whose LEVEL ``setup_logging`` moves: ``config_log_level``
# (app/core/logger.py, root + uvicorn* + fastapi) and ``_quiet_noisy_loggers``
# (app/core/logger.py, the download libraries). Restoring only root would leave
# those thresholds raised for the rest of the worker, so a later test asserting
# on a filelock/urllib3/websockets INFO line would read an empty log for no
# reason of its own.
_LEVELS_SETUP_LOGGING_MOVES = (
    "",
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
    "fastapi",
    *_NOISY_DOWNLOAD_LOGGERS,
)
# ``setup_logging`` also empties these three loggers' own handler lists and
# forces ``propagate`` (app/core/logger.py).
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.access", "uvicorn.error")


@contextlib.contextmanager
def logging_restored_ctx() -> Iterator[None]:
    """Undo everything ``setup_logging`` touches, including the cached binds.

    It REPLACES root's handler list, moves the level of every logger in
    ``_LEVELS_SETUP_LOGGING_MOVES``, empties the uvicorn loggers' handlers, and
    rebinds structlog's global config, and a test that leaves any of those
    moved would silently change every later test in this worker.

    It drops the cached binds last: a proxy that logged during the test would
    otherwise stay on the abandoned list (see the module docstring), and a
    later ordinary ``capture_logs`` would read empty.

    Exposed as a context manager (not only as a fixture) so that the teardown
    happens INSIDE a test and can therefore be asserted on.
    """
    config = structlog.get_config()
    root = logging.getLogger()
    handlers = root.handlers[:]
    levels = {name: logging.getLogger(name).level for name in _LEVELS_SETUP_LOGGING_MOVES}
    uvicorn_state = {
        name: (logging.getLogger(name).handlers[:], logging.getLogger(name).propagate)
        for name in _UVICORN_LOGGERS
    }
    try:
        yield
    finally:
        structlog.configure(**config)
        root.handlers = handlers
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)
        for name, (uv_handlers, propagate) in uvicorn_state.items():
            uv_log = logging.getLogger(name)
            uv_log.handlers, uv_log.propagate = uv_handlers, propagate
        drop_cached_binds()
