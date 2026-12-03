"""The caption encoder's source identity: a full sha256 of every file its parts and tokenizer load.

The caption cache is keyed by it, so another revision or local checkpoint of any encoder file
(weights, configs, tokenizer files) never reuses streams the previous one cached. Each file is read
once per version: its hash is kept in a small JSON memo keyed by the absolute path, size and
``mtime_ns``. A file in a Hugging Face cache snapshot that resolves to a blob named by its sha256
(the hub's LFS layout) is identified by that name without reading.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 16 * 2**20
_SHA256_NAME = re.compile(r"[0-9a-f]{64}")


def _sha256_of_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path, memo: dict[str, dict]) -> str:
    """The file's content sha256: a hub blob's own name, a memo hit, or a full read (memoized)."""
    resolved = Path(os.path.realpath(path))
    if resolved.parent.name == "blobs" and _SHA256_NAME.fullmatch(resolved.name):
        return resolved.name
    stat = resolved.stat()
    key = str(resolved)
    hit = memo.get(key)
    if hit and hit.get("size") == stat.st_size and hit.get("mtime_ns") == stat.st_mtime_ns:
        return hit["sha256"]
    sha = _sha256_of_file(key)
    memo[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha}
    return sha


def _load_memo(memo_path: Path) -> dict[str, dict]:
    try:
        data = json.loads(memo_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_memo(memo_path: Path, memo: dict[str, dict]) -> None:
    memo_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = memo_path.with_name(f"{memo_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(memo, sort_keys=True), encoding="utf-8")
    os.replace(tmp, memo_path)


def _files(folder: Path) -> list[Path]:
    """Every file under ``folder``, hidden entries (``.cache``, ``.git``...) excepted, in name order."""
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts)
    )


def encoder_source_id(root: str | Path, subfolders: Iterable[str], memo_path: Path) -> str:
    """A short identity of every file under ``root/<subfolder>``: each relative name and content
    sha256, in order. A missing folder is an error naming it."""
    root = Path(root)
    memo = _load_memo(memo_path)
    before = dict(memo)
    digest = hashlib.sha256()
    for sub in subfolders:
        folder = root / sub
        if not folder.is_dir():
            raise FileNotFoundError(f"caption encoder source folder {folder} does not exist")
        for path in _files(folder):
            digest.update(f"{path.relative_to(root).as_posix()}={file_sha256(path, memo)};".encode())
    if memo != before:
        _save_memo(memo_path, memo)
    return digest.hexdigest()[:16]
