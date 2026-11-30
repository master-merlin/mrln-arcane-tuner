"""A run's history files keep one line per step, each from the branch that led to the weights now training."""

from __future__ import annotations

import calendar
import json
import os

import pytest

from app.engine.components import run_history
from app.engine.components.run_history import (
    Trim,
    checked_lineage,
    new_segment,
    read_lineage,
    trim_history,
)

NAME = "validation_metrics.jsonl"


def _line(step, segment=None, event=None, eol=b"\n", **extra) -> bytes:
    record: dict = {"version": 2, "step": step}
    if event is not None:
        record = {"schema": 1, "event": event, "step": step}
    if segment is not None:
        record["segment"] = segment
    record.update(extra)
    return json.dumps(record).encode("utf-8") + eol


def _write(tmp_path, *lines: bytes):
    path = tmp_path / NAME
    path.write_bytes(b"".join(lines))
    return path


def _set_aside_files(tmp_path):
    return sorted(p for p in tmp_path.iterdir() if ".superseded-" in p.name)


def test_new_segment_is_32_hex_characters():
    a, b = new_segment(), new_segment()
    assert len(a) == 32 and int(a, 16) >= 0 and a != b


def test_a_resumed_older_checkpoint_keeps_only_its_own_branch(tmp_path):
    lines = [
        _line(0, "s1"),
        _line(3, "s1"),
        _line(6, "s1"),
        _line(7, "s2", event="resume"),
        _line(9, "s2"),
    ]
    path = _write(tmp_path, *lines)
    trim = trim_history(str(path), 16, [("s1", 0)])
    assert path.read_bytes() == b"".join(lines[:3])
    assert (trim.kept, trim.dropped, trim.unchecked) == (3, 2, 0)
    assert trim.error is None


def test_a_lineage_of_two_segments_keeps_each_inside_its_span(tmp_path):
    lines = [
        _line(0, "s1"),
        _line(3, "s1"),
        _line(6, "s1"),
        _line(9, "s1"),
        _line(12, "s1"),
        _line(7, "s2", event="resume"),
        _line(9, "s2"),
    ]
    path = _write(tmp_path, *lines)
    trim_history(str(path), 10, [("s1", 0), ("s2", 8)])
    assert path.read_bytes() == b"".join(lines[:3] + lines[5:])


def test_an_empty_lineage_sets_every_line_with_a_segment_aside(tmp_path):
    path = _write(tmp_path, _line(0, "s1"), _line(3, "s1"))
    trim = trim_history(str(path), 5, [])
    assert trim.kept == 0 and trim.dropped == 2
    assert path.read_bytes() == b""


def test_a_first_step_of_zero_sets_the_whole_history_aside(tmp_path):
    lines = [_line(0), _line(3), _line(6)]
    path = _write(tmp_path, *lines)
    trim = trim_history(str(path), 0, [])
    assert path.read_bytes() == b""
    assert trim.dropped == 3
    (aside,) = _set_aside_files(tmp_path)
    assert aside.read_bytes() == b"".join(lines)


def test_a_trim_keeps_the_lines_below_the_first_step_byte_for_byte(tmp_path):
    lines = [_line(s) for s in (0, 500, 1000, 1500, 1999)]
    path = _write(tmp_path, *lines)
    trim = trim_history(str(path), 1501, [])
    assert path.read_bytes() == b"".join(lines[:4])
    assert trim == Trim(
        path=str(path),
        kept=4,
        dropped=1,
        unchecked=4,
        set_aside=trim.set_aside,
        error=None,
    )
    assert trim.set_aside is not None


@pytest.mark.parametrize(
    ("first_step", "kept"),
    [(1501, [0, 1, 2, 5]), (5000, [0, 1, 2, 5, 6]), (501, [0, 1])],
)
def test_a_history_of_two_branches_keeps_the_later_branch_once_per_step(tmp_path, first_step, kept):
    lines = [_line(s, tag=i) for i, s in enumerate((0, 500, 1000, 1500, 1999, 1500, 1999))]
    path = _write(tmp_path, *lines)
    trim_history(str(path), first_step, [])
    assert path.read_bytes() == b"".join(lines[i] for i in kept)


def test_a_repeated_step_keeps_its_last_line(tmp_path):
    lines = [_line(0), _line(500, tag=1), _line(500, tag=2)]
    path = _write(tmp_path, *lines)
    trim_history(str(path), 5000, [])
    assert path.read_bytes() == lines[0] + lines[2]


def test_a_backward_step_supersedes_the_lines_at_and_after_it(tmp_path):
    lines = [_line(s) for s in (0, 1000, 1999, 1500, 1600)]
    path = _write(tmp_path, *lines)
    trim_history(str(path), 5000, [])
    assert path.read_bytes() == lines[0] + lines[1] + lines[3] + lines[4]


def test_a_marker_keeps_the_record_of_its_own_step(tmp_path):
    lines = [
        _line(6),
        _line(7),
        _line(7, event="resume", tag=1),
        _line(9),
        _line(7, event="resume", tag=2),
    ]
    path = _write(tmp_path, *lines)
    trim_history(str(path), 8, [])
    assert path.read_bytes() == lines[0] + lines[1] + lines[2] + lines[4]


def test_old_lines_stay_only_below_the_lineages_first_step(tmp_path):
    lines = [_line(0), _line(3), _line(9), _line(9, "s1")]
    path = _write(tmp_path, *lines)
    trim = trim_history(str(path), 12, [("s1", 8)])
    assert path.read_bytes() == lines[0] + lines[1] + lines[3]
    assert trim.unchecked == 2


def test_a_repeated_line_of_one_segment_keeps_its_last(tmp_path):
    lines = [_line(3, "s1", tag=1), _line(3, "s1", tag=2)]
    path = _write(tmp_path, *lines)
    trim_history(str(path), 10, [("s1", 0)])
    assert path.read_bytes() == lines[1]


@pytest.mark.parametrize(
    ("lines", "kept"),
    [
        pytest.param([_line(0), _line(9), _line(3)], [0, 2], id="lf"),
        pytest.param(
            [_line(0, eol=b"\r\n"), _line(9, eol=b"\r\n"), _line(3, eol=b"\r\n")],
            [0, 2],
            id="crlf",
        ),
        pytest.param([_line(0), _line(3), b'{"step": 15, "k": "\xc3'], [0, 1], id="cut-utf8"),
        pytest.param([_line(0), _line(3), _line(5, eol=b"")], [0, 1], id="unended"),
    ],
)
def test_kept_and_set_aside_bytes_are_the_old_bytes(tmp_path, lines, kept):
    old = b"".join(lines)
    path = _write(tmp_path, *lines)
    trim = trim_history(str(path), 100, [])
    (aside,) = _set_aside_files(tmp_path)
    kept_bytes, aside_bytes = path.read_bytes(), aside.read_bytes()
    assert kept_bytes == b"".join(lines[i] for i in kept)
    assert aside_bytes == b"".join(line for i, line in enumerate(lines) if i not in kept)
    assert len(kept_bytes) + len(aside_bytes) == len(old)
    assert kept_bytes.count(b"\r") + aside_bytes.count(b"\r") == old.count(b"\r")
    assert trim.set_aside == str(aside)


def test_the_dropped_lines_are_set_aside_verbatim(tmp_path):
    lines = [_line(0), _line(9), _line(3)]
    path = _write(tmp_path, *lines)
    when = calendar.timegm((2026, 1, 2, 3, 4, 5, 0, 0, 0))
    trim = trim_history(str(path), 100, [], clock=lambda: when)
    expected = tmp_path / "validation_metrics.superseded-20260102-030405Z.jsonl"
    assert trim.set_aside == str(expected)
    assert expected.read_bytes() == lines[1]


def test_a_taken_set_aside_name_gets_a_number(tmp_path):
    when = calendar.timegm((2026, 1, 2, 3, 4, 5, 0, 0, 0))
    taken = tmp_path / "validation_metrics.superseded-20260102-030405Z.jsonl"
    taken.write_bytes(b"earlier\n")
    path = _write(tmp_path, _line(0), _line(9), _line(3))
    trim = trim_history(str(path), 100, [], clock=lambda: when)
    assert trim.set_aside == str(tmp_path / "validation_metrics.superseded-20260102-030405Z-2.jsonl")
    assert taken.read_bytes() == b"earlier\n"


def test_nothing_to_drop_leaves_the_file_untouched_and_no_set_aside_file(tmp_path):
    lines = [_line(0), _line(3)]
    path = _write(tmp_path, *lines)
    before = path.stat().st_mtime_ns
    trim = trim_history(str(path), 5, [])
    assert path.read_bytes() == b"".join(lines)
    assert path.stat().st_mtime_ns == before
    assert list(tmp_path.iterdir()) == [path]
    assert trim.dropped == 0 and trim.set_aside is None and trim.error is None


def test_a_missing_file_is_no_error_and_stays_missing(tmp_path):
    path = tmp_path / NAME
    trim = trim_history(str(path), 5, [])
    assert trim.error is None and trim.kept == trim.dropped == 0
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failing", ["set_aside", "history"])
def test_a_failed_replace_leaves_the_old_file_whole(tmp_path, monkeypatch, failing):
    lines = [_line(0), _line(9), _line(3)]
    path = _write(tmp_path, *lines)
    real_replace = os.replace

    def replace(src, dst):
        is_history = os.path.basename(dst) == NAME
        if is_history == (failing == "history"):
            raise PermissionError("denied")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    trim = trim_history(str(path), 100, [])
    assert path.read_bytes() == b"".join(lines)
    assert trim.error is not None
    assert str(path) in trim.error and "PermissionError" in trim.error
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_a_history_over_the_byte_budget_is_left_untouched_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(run_history, "MAX_HISTORY_BYTES", 64)
    lines = [_line(0), _line(9), _line(3)]
    assert len(b"".join(lines)) > 64
    path = _write(tmp_path, *lines)
    before = path.stat().st_mtime_ns

    reads: list = []
    real_open = open

    class Spy:
        def __init__(self, handle):
            self._handle = handle

        def read(self, *args):
            reads.append(args)
            return self._handle.read(*args)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()

    def spy_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if os.fspath(file) == str(path) and "r" in mode:
            return Spy(handle)
        return handle

    monkeypatch.setattr(run_history, "open", spy_open, raising=False)
    trim = trim_history(str(path), 5, [])
    assert path.read_bytes() == b"".join(lines)
    assert path.stat().st_mtime_ns == before
    assert list(tmp_path.iterdir()) == [path]
    assert trim.kept == trim.dropped == 0
    assert str(path) in trim.error and "larger than 64 bytes" in trim.error
    assert reads == [(65,)]

    exact = tmp_path / "exact" / NAME
    exact.parent.mkdir()
    body = _line(0) + _line(9)
    body += b"x" * (64 - len(body) - 1) + b"\n"
    assert len(body) == 64
    exact.write_bytes(body)
    trim = trim_history(str(exact), 5, [])
    assert trim.error is None and trim.dropped == 2 and exact.read_bytes() == _line(0)


def test_checked_lineage_accepts_only_a_well_formed_lineage():
    assert checked_lineage([["a", 0], ["b", 8]]) == ([("a", 0), ("b", 8)], None)
    assert checked_lineage([["a", 0], ["b", 0]]) == ([("a", 0), ("b", 0)], None)
    for bad in (5, [["", 0]], [["a", -1]], [["a", True]], [["a", 1.0]], [["a"]], [["a", 8], ["b", 0]]):
        lineage, why = checked_lineage(bad)
        assert lineage is None and why, bad


def _state(tmp_path, text: str) -> str:
    folder = tmp_path / "checkpoint-000007"
    folder.mkdir(exist_ok=True)
    (folder / "training_state.json").write_text(text, encoding="utf-8")
    return str(folder)


def test_read_lineage_tells_an_old_checkpoint_from_an_unreadable_one(tmp_path):
    folder = _state(tmp_path, json.dumps({"lineage": [["a", 0], ["b", 8]]}))
    assert read_lineage(folder) == ([("a", 0), ("b", 8)], None)
    folder = _state(tmp_path, json.dumps({}))
    assert read_lineage(folder) == ([], None)
    state_path = os.path.join(folder, "training_state.json")
    for text in (
        json.dumps({"lineage": 5}),
        json.dumps({"lineage": [["a", 8], ["b", 0]]}),
        json.dumps({"lineage": [["", 0]]}),
        "not json",
    ):
        folder = _state(tmp_path, text)
        lineage, problem = read_lineage(folder)
        assert lineage == [] and problem.startswith(state_path), text
    missing = str(tmp_path / "checkpoint-000099")
    lineage, problem = read_lineage(missing)
    assert lineage == [] and problem.startswith(os.path.join(missing, "training_state.json"))


def _save_checkpoint(run, lineage):
    import torch.nn as nn

    from app.engine.components.checkpoints import CheckpointManager

    manager = CheckpointManager(str(run))
    if lineage is not None:
        manager.lineage = lineage
    manager.save_checkpoint(8, {"model": nn.Linear(4, 4)}, config={"lora_name": "t"})
    return str(run / "checkpoint-000008")


def test_a_checkpoint_records_its_lineage_and_read_lineage_returns_it(tmp_path):
    folder = _save_checkpoint(tmp_path, [("r1", 0), ("r2", 8)])
    assert read_lineage(folder) == ([("r1", 0), ("r2", 8)], None)


def test_a_checkpoint_without_a_lineage_writes_no_key(tmp_path):
    folder = _save_checkpoint(tmp_path, None)
    with open(os.path.join(folder, "training_state.json"), encoding="utf-8") as f:
        assert "lineage" not in json.load(f)
    assert read_lineage(folder) == ([], None)
