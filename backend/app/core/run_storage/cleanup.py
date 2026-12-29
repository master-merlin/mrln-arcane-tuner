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
from collections.abc import Callable, Sequence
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


def rename_new(source: Path, target: Path) -> None:
    """Rename, failing when ``target`` exists: POSIX renames over a file, but
    never links over one (nor renames a folder over a file or a full folder)."""
    if os.name == "nt" or source.is_dir():
        os.rename(source, target)
        return
    os.link(source, target, follow_symlinks=False)
    os.unlink(source)


GONE = "it is gone"


def moved_back(target: Path, staged: Path) -> str | None:
    """Give an item moved aside its name again; None, or what became of it."""
    try:
        rename_new(staged, target)
    except FileNotFoundError:
        return GONE
    except OSError as exc:
        return _place(staged, f"its name could not be given back ({exc})")
    return None


def _place(staged: Path, why: str) -> str:
    """``why``, with the item's present name only when it is seen there."""
    try:
        _lstat(staged)
    except OSError:
        return why
    return f"{why}; it is now named {staged.name}"


def remove_files_together(
    targets: Sequence[Path], expected: Sequence[object], stamp_of: Callable[[Path], object]
) -> list[tuple[bool, str | None]]:
    """Remove files that are no use without each other; ``(removed, error)`` for each.

    Every file is moved aside first, which the OS refuses while another
    process holds it, and must then still have its ``expected`` stamp: only
    when all do is one removed. Until the first is gone, any failure moves
    them all back. A crash in between leaves them under a name
    ``original_name`` still reads.
    """
    moved: list[tuple[Path, Path]] = []

    def undone(why: str, first: dict[Path, str | None] | None = None) -> list[tuple[bool, str | None]]:
        left = dict(first or {})
        left.update({target: moved_back(target, staged) for target, staged in moved if target not in left})
        return [(False, f"{why}; {left[t]}" if left.get(t) else why) for t in targets]

    for target, stamp in zip(targets, expected, strict=True):
        try:
            if _read_only(target):
                return undone(f"skipped: {target.name} is read-only")
            staged = aside(target)
            os.rename(target, staged)
        except OSError as exc:
            return undone(f"skipped: {target.name} is in use ({exc})")
        moved.append((target, staged))
        if stamp is None or stamp_of(staged) != stamp:
            return undone(f"skipped: {target.name} changed since the preview")
    results: list[tuple[bool, str | None]] = []
    for target, staged in moved:
        removed, error = remove_file_verified(staged)
        if not removed and not results:
            back = moved_back(target, staged)
            if back != GONE:
                return undone(f"{target.name}: {error}", {target: back})
            removed = True  # it went, only the look afterwards failed
        results.append((removed, None if removed else _place(staged, str(error))))
    return results


def _verdict(target: Path, fallback: str) -> tuple[bool, str | None]:
    """``(removed, error)`` as the disk shows it; ``fallback`` when the path is still there."""
    gone, look_error = look(Path(target))
    if gone:
        return True, None
    return False, look_error or fallback
