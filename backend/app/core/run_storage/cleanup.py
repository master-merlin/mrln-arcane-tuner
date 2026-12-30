"""Deletes whose result is read from the disk afterwards, never assumed.

A call returning is no proof: on Windows an antivirus scan or an indexer can
hold a file, ``shutil.rmtree`` with an error handler swallows it, and a caller
would then tell the user "deleted" while the bytes are still there. Each
function here reports what the disk shows.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import time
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
        return False, f"not verified: {exc.strerror or exc}"
    return False, None


def remove_tree_verified(target: Path) -> tuple[bool, str | None]:
    """Remove a folder tree; ``(removed, error)`` with ``removed`` read from disk.

    An entry that fails is tried once more: a scanner's short lock would
    otherwise leave half a folder.
    """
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
    """Remove one file (or a link itself); ``(removed, error)`` read from disk.

    Never tried twice: by then the name could hold another file.
    """
    error = "the file is still on disk"
    try:
        os.unlink(target)
    except FileNotFoundError:
        pass
    except OSError as exc:
        error = exc.strerror or str(exc)  # without the path: a caller may give the file another
    return _verdict(target, error)


def put_back(staged: Path, target: Path) -> str:
    """Give an item moved aside its name again; ``""``, or why it could not be.

    Never onto something that has the name now, by what the OS itself refuses,
    not by a look before: Windows renames over nothing, a link is never made
    over a name, and a rename from ``name/`` moves only a real folder, which
    replaces no file and no full folder. A link made whose old name can't go
    is a file with two names: it says so. So what was a leftover keeps its new
    name on POSIX: two leftovers of one file would be deleted together, the
    last copy too.
    """
    try:
        if os.name == "nt":
            os.rename(staged, target)
        elif original_name(target.name) != target.name:
            return place(staged, "; its old name was not given back")
        elif staged.is_dir():
            os.rename(f"{staged}/", target)
        else:
            os.link(staged, target, follow_symlinks=False)
            try:
                staged.unlink(missing_ok=True)
            except OSError as exc:
                return (f"; its name is back, but a second name of the same file stayed ({exc.strerror or exc}): "
                        f"{staged.name}; deleting that one leaves the file")
    except OSError as exc:
        return place(staged, f"; its name could not be given back ({exc.strerror or exc})")
    return ""


def place(staged: Path, why: str) -> str:
    """``why``, with the item's present name only when it is seen there."""
    try:
        _lstat(staged)
    except OSError:
        return why
    return f"{why}; it is now named {staged.name}"


def _verdict(target: Path, fallback: str) -> tuple[bool, str | None]:
    """``(removed, error)`` as the disk shows it; ``fallback`` when the path is still there."""
    gone, look_error = look(Path(target))
    if gone:
        return True, None
    return False, look_error or fallback
