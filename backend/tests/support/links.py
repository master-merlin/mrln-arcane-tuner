"""Make a symlink or a Windows junction in a test, or skip where the OS refuses."""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def make_link(kind: str, link: Path, target: Path) -> None:
    """``kind`` is ``symlink_dir``, ``symlink_file`` or ``junction`` (Windows only).

    Windows refuses a symlink without Developer Mode or the right privilege;
    a junction needs neither, so the directory case is always covered there.
    """
    if kind == "junction":
        if os.name != "nt":
            pytest.skip("junctions are Windows only")
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    try:
        os.symlink(target, link, target_is_directory=(kind == "symlink_dir"))
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"this OS refuses a symlink here: {exc}")
