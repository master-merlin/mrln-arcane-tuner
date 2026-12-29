"""Deletes whose result is read from the disk afterwards, never assumed.

A call returning is no proof: on Windows an antivirus scan or an indexer can
hold a file, ``shutil.rmtree`` with an error handler swallows it, and a caller
would then tell the user "deleted" while the bytes are still there. Each
function here retries once and then reports what the disk shows.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import stat
import time
from collections.abc import Sequence
from pathlib import Path

RETRY_DELAY_S = 0.2

# What a file or folder is called between its move aside and its removal.
_ASIDE_RE = re.compile(r"^\.(.+)\.removing-[0-9a-f]{12}$")


def original_name(name: str) -> str:
    """The name an item had before it was moved aside; any other name as it is."""
    moved = _ASIDE_RE.match(name)
    return moved.group(1) if moved else name


def aside(target: Path) -> Path:
    """A free name beside ``target`` to move it to before its removal."""
    return target.with_name(f".{original_name(target.name)}.removing-{secrets.token_hex(6)}")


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


def _read_only(target: Path) -> bool:
    """Windows moves a read-only file but refuses to delete it."""
    return os.name == "nt" and not os.lstat(target).st_mode & stat.S_IWRITE


def _moved_back(target: Path, staged: Path) -> str | None:
    """Give a file moved aside its name again; where it stays when that fails."""
    try:
        if os.path.lexists(target):  # POSIX would silently replace it
            raise FileExistsError(f"{target.name} exists again")
        os.rename(staged, target)
    except OSError as exc:
        return f"it is now named {staged.name} ({exc})"
    return None


def remove_files_together(targets: Sequence[Path]) -> list[tuple[bool, str | None]]:
    """Remove files that are no use without each other; ``(removed, error)`` for each.

    Every file is moved aside first, which the OS refuses while another
    process holds it: only when all could be moved is one removed. Until the
    first is gone, any failure moves them all back. A crash in between leaves
    them under a name ``original_name`` still reads.
    """
    moved: list[tuple[Path, Path]] = []

    def undone(why: str) -> list[tuple[bool, str | None]]:
        left = {target: _moved_back(target, staged) for target, staged in moved}
        return [(False, f"{why}; {left[t]}" if left.get(t) else why) for t in targets]

    for target in targets:
        try:
            if _read_only(target):
                return undone(f"skipped: {target.name} is read-only")
            staged = aside(target)
            os.rename(target, staged)
        except OSError as exc:
            return undone(f"skipped: {target.name} is in use ({exc})")
        moved.append((target, staged))
    results: list[tuple[bool, str | None]] = []
    for target, staged in moved:
        removed, error = remove_file_verified(staged)
        if not removed and not results:
            return undone(f"{target.name}: {error}")
        results.append((removed, None if removed else f"{error}; it is now named {staged.name}"))
    return results


def _verdict(target: Path, fallback: str) -> tuple[bool, str | None]:
    """``(removed, error)`` as the disk shows it; ``fallback`` when the path is still there."""
    gone, look_error = look(Path(target))
    if gone:
        return True, None
    return False, look_error or fallback
