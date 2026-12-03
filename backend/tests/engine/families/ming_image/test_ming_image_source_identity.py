"""The encoder's source identity (``ming_image/source_identity.py``): a full sha256 of every file
the encoder parts and the tokenizer load, memoized per file version."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from app.engine.models.families.ming_image import source_identity

SUBFOLDERS = ("mllm", "connector", "mlp")


def _write_source(root):
    for sub in SUBFOLDERS:
        (root / sub).mkdir(parents=True)
        (root / sub / "config.json").write_text(json.dumps({"part": sub}), encoding="utf-8")
        (root / sub / "model.safetensors").write_bytes(sub.encode() * 1000)
    (root / "mllm" / "tokenizer.json").write_text('{"normalizer": null}', encoding="utf-8")
    return root


@pytest.fixture
def reads(monkeypatch):
    seen: list[str] = []
    real = source_identity._sha256_of_file

    def spy(path):
        seen.append(os.path.basename(path))
        return real(path)

    monkeypatch.setattr(source_identity, "_sha256_of_file", spy)
    return seen


def test_every_byte_of_every_file_counts(tmp_path):
    root = _write_source(tmp_path / "src")
    memo = tmp_path / "memo.json"
    first = source_identity.encoder_source_id(root, SUBFOLDERS, memo)
    data = bytearray((root / "mlp" / "model.safetensors").read_bytes())
    data[1234] ^= 1
    (root / "mlp" / "model.safetensors").write_bytes(bytes(data))
    assert source_identity.encoder_source_id(root, SUBFOLDERS, memo) != first


def test_a_second_call_reads_nothing(tmp_path, reads):
    root = _write_source(tmp_path / "src")
    memo = tmp_path / "memo.json"
    first = source_identity.encoder_source_id(root, SUBFOLDERS, memo)
    assert sorted(reads) == sorted(["config.json"] * 3 + ["model.safetensors"] * 3 + ["tokenizer.json"])
    reads.clear()
    assert source_identity.encoder_source_id(root, SUBFOLDERS, memo) == first  # the memo, from disk
    assert reads == []


def test_a_changed_file_is_read_again(tmp_path, reads):
    root = _write_source(tmp_path / "src")
    memo = tmp_path / "memo.json"
    source_identity.encoder_source_id(root, SUBFOLDERS, memo)
    reads.clear()
    (root / "mllm" / "tokenizer.json").write_text('{"normalizer": {"type": "Lowercase"}}', encoding="utf-8")
    source_identity.encoder_source_id(root, SUBFOLDERS, memo)
    assert reads == ["tokenizer.json"]


def test_a_hub_blob_named_by_its_sha256_is_not_read(tmp_path, reads):
    content = b"weights" * 100
    digest = hashlib.sha256(content).hexdigest()
    blob = tmp_path / "blobs" / digest
    blob.parent.mkdir()
    blob.write_bytes(content)
    assert source_identity.file_sha256(blob, {}) == digest
    assert reads == []


def test_a_missing_folder_is_refused_by_name(tmp_path):
    root = _write_source(tmp_path / "src")
    (root / "connector" / "config.json").unlink()
    (root / "connector" / "model.safetensors").unlink()
    (root / "connector").rmdir()
    with pytest.raises(FileNotFoundError, match="connector"):
        source_identity.encoder_source_id(root, SUBFOLDERS, tmp_path / "memo.json")
