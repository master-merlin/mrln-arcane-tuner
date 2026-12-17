"""A ``Path.resolve`` stand-in that raises for one path and resolves every other."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


def resolve_failing_at(broken: Path, exc: BaseException) -> Callable[..., Path]:
    """Patch it in as ``Path.resolve``: resolving ``broken`` raises ``exc``."""
    resolve = Path.resolve

    def failing_resolve(self: Path, strict: bool = False) -> Path:
        if self == broken:
            raise exc
        return resolve(self, strict=strict)

    return failing_resolve
