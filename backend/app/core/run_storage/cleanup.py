"""Deletes whose result is read from the disk afterwards, never assumed.

A call returning is no proof: on Windows an antivirus scan or an indexer can
hold a file, ``shutil.rmtree`` with an error handler swallows it, and a caller
would then tell the user "deleted" while the bytes are still there. Each
function here retries once and then reports what the disk shows.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

RETRY_DELAY_S = 0.2


_lstat = os.lstat  # the look afterwards; a seam for tests of a failing look


def look(path: Path) -> tuple[bool, str | None]:
    """``(gone, error)``: gone only when lstat says the path does not exist.

    Any other error is no proof of absence (``isdir`` and ``lexists`` would
    read it as absent): it comes back as ``"not verified: ..."``.
    """
    try:
        _lstat(path)
    except FileNotFoundError:
        return True, None
    except OSError as exc:
        return False, f"not verified: {exc}"
    return False, None


def remove_tree_verified(target: Path) -> tuple[bool, str | None]:
    """Remove a folder tree; ``(removed, error)`` with ``removed`` read from disk."""
    retry_errors: list[str] = []

    def _on_error(func, err_path, exc):  # noqa: ANN001
        """Retry once after a short sleep (Windows AV / indexer locking)."""
        time.sleep(RETRY_DELAY_S)
        try:
            func(err_path)
        except OSError as retry_exc:
            retry_errors.append(f"{err_path}: {retry_exc}")

    shutil.rmtree(target, onexc=_on_error)
    return _verdict(target, retry_errors[0] if retry_errors else "the folder is still on disk")


def remove_file_verified(target: Path) -> tuple[bool, str | None]:
    """Remove one file (or a link itself); ``(removed, error)`` read from disk."""
    error: str | None = None
    for attempt in range(2):
        try:
            os.unlink(target)
            break
        except FileNotFoundError:
            break
        except PermissionError as exc:
            error = str(exc)
            if attempt == 0:
                time.sleep(RETRY_DELAY_S)
        except OSError as exc:
            error = str(exc)
            break
    return _verdict(target, error or "the file is still on disk")


def _verdict(target: Path, fallback: str) -> tuple[bool, str | None]:
    """``(removed, error)`` as the disk shows it; ``fallback`` when the path is still there."""
    gone, look_error = look(Path(target))
    if gone:
        return True, None
    return False, look_error or fallback
