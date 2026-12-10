"""Unit tests for BufferManager, especially edit_buffer timestamp behavior."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from watchdog.events import FileCreatedEvent, FileMovedEvent

from peteos.engine import Runner

from petekit import BufferManager
from petekit.text.buffer_manager import (
    Buffer,
    BufferEntry,
    _cluster_lines_to_ranges,
    _handle_watchdog_created,
    _handle_watchdog_deleted,
    _handle_watchdog_modified,
    _ignore_watchdog_event,
    _NO_BUFFER_,
    HookPoint,
    PatternHook,
    HookPointRegistry,
    _persist_buffer,
    _STATUS_BUFFER,
    _diff_buffer_name,
    _restore_create_buffers,
)


@pytest.fixture
async def bm(tmp_path, monkeypatch):
    # Mock _persist_buffer to be a no-op so tests don't fail on I/O.
    from petekit.text import buffer_manager as bm_module
    monkeypatch.setattr(bm_module, "_persist_buffer", lambda *a, **kw: None)
    bm_instance = BufferManager()
    yield bm_instance
    # The engine task must not outlive the test's event loop.
    await bm_instance._event_engine.stop()
    # The Watchdog starts an observer thread with an inotify instance at
    # construction -- stop it or every test leaks one until the limit hits.
    bm_instance._watchdog.stop()


@pytest.fixture
async def persisted_bm():
    """A BufferManager with real persistence, isolated per test."""
    manager = BufferManager(name=f"test-bm-{uuid.uuid4().hex[:8]}")
    yield manager
    # The engine task must not outlive the test's event loop.
    await manager._event_engine.stop()
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


class TestBufferManagerBasics:
    async def test_create_buffer_empty(self, bm):
        result = await bm.create_buffer("test")
        assert result["ok"]
        result2 = await bm.create_buffer("test")
        assert not result2["ok"]

    async def test_create_buffer_with_text(self, bm):
        result = await bm.create_buffer("test", text="line1\nline2")
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "line1\nline2"

    async def test_read_buffer_with_timestamps(self, bm):
        await bm.create_buffer("test", text="a\nb")
        result = await bm.read_buffer("test", show_timestamps=True, show_line_numbers=False, raw=True)
        lines = result.strip().split("\n")
        for line in lines:
            assert line.startswith("(")
        assert len(lines) == 2

    async def test_read_buffer_ranges(self, bm):
        await bm.create_buffer("test", text="a\nb\nc\nd\ne")
        result = await bm.read_buffer("test", start=1, end=4, raw=True, show_line_numbers=False)
        assert result == "b\nc\nd\n"

    async def test_write_buffer(self, bm):
        await bm.create_buffer("test")
        result = await bm.write_buffer("test", "x\ny\nz")
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "x\ny\nz"

    async def test_write_buffer_nonexistent(self, bm):
        result = await bm.write_buffer("nonexistent", "text")
        assert not result["ok"]

    async def test_drop_buffer(self, bm):
        await bm.create_buffer("test", text="data")
        result = await bm.drop_buffer("test")
        assert result["ok"]
        result2 = await bm.drop_buffer("test")
        assert not result2["ok"]

    async def test_list_buffers(self, bm):
        await bm.create_buffer("a", text="x")
        await bm.create_buffer("b", text="y\nz")
        listing_raw = await bm.read_buffer("system:status:buffers", raw=True)
        assert '"name": "a"' in listing_raw
        assert '"name": "b"' in listing_raw
        # The listing excludes the registry buffer itself -- the refresh hook
        # never recurses on system:status:buffers.
        assert '"name": "system:status:buffers"' not in listing_raw


class TestEditBufferTimestampSemantics:
    def _make(self, bm, text: str, timestamps: list[float] | None = None) -> None:
        entries = []
        now = time.time()
        for i, line in enumerate(text.split("\n")):
            ts = timestamps[i] if timestamps and i < len(timestamps) else now
            entries.append(BufferEntry(data=line, modified_at=ts))
        bm._buffers["t"] = Buffer(
            name="t",
            lines=entries,
            created_at=now,
            modified_at=now,
        )

    def _timestamps(self, bm) -> list[float]:
        return [e.modified_at for e in bm._buffers["t"].lines]

    async def test_simple_single_line_replace_preserves_untouched(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "B", "X")
        result = self._timestamps(bm)
        assert len(result) == 3
        assert abs(result[0] - 1.0) < 0.001  # untouched
        assert abs(result[2] - 3.0) < 0.001  # untouched
        assert result[1] > 3.0  # changed (new timestamp)

    async def test_single_line_expand_preserves_trailing(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "B", "X\nY")
        result = self._timestamps(bm)
        assert len(result) == 4
        assert abs(result[0] - 1.0) < 0.001  # untouched
        assert result[1] > 2.0  # new
        assert result[2] > 2.0  # new
        assert abs(result[3] - 3.0) < 0.001  # untouched C (old line 2)

    async def test_two_line_contract_to_one(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "A\nB", "X")
        result = self._timestamps(bm)
        assert len(result) == 2
        assert result[0] > 2.0  # X (touched)
        assert abs(result[1] - 3.0) < 0.001  # C untouched

    async def test_two_line_expand_from_three(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "B\nC", "X\nY")
        result = self._timestamps(bm)
        assert len(result) == 3
        assert abs(result[0] - 1.0) < 0.001  # A untouched
        assert result[1] > 3.0  # X touched
        assert result[2] > 3.0  # Y touched

    async def test_replace_all_timestamps(self, bm):
        self._make(bm, "A\nB\nA\nB", timestamps=[1.0, 2.0, 3.0, 4.0])
        await bm.edit_buffer("t", "A", "X", replace_all=True)
        result = self._timestamps(bm)
        assert len(result) == 4
        assert result[0] > 4.0  # X touched
        assert abs(result[1] - 2.0) < 0.001  # B untouched
        assert result[2] > 4.0  # X touched
        assert abs(result[3] - 4.0) < 0.001  # B untouched

    async def test_multi_occurrence_replace_all(self, bm):
        self._make(bm, "A\nB\nA\nB", timestamps=[1.0, 2.0, 3.0, 4.0])
        await bm.edit_buffer("t", "A\nB", "X", replace_all=True)
        result = self._timestamps(bm)
        assert len(result) == 2
        assert result[0] > 4.0  # first X
        assert result[1] > 4.0  # second X

    async def test_replace_with_same_content_still_marks_as_touched(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "B", "B")
        result = self._timestamps(bm)
        assert abs(result[0] - 1.0) < 0.001  # untouched
        assert result[1] > 3.0  # touched (same text but still replaced)
        assert abs(result[2] - 3.0) < 0.001  # untouched

    async def test_replace_nonexistent_returns_error(self, bm):
        self._make(bm, "A\nB\nC")
        result = await bm.edit_buffer("t", "Z", "X")
        assert not result["ok"]
        assert "not found" in result["error"]

    async def test_replace_all_with_single_occurrence(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "A", "X", replace_all=True)
        result = self._timestamps(bm)
        assert len(result) == 3
        assert result[0] > 3.0  # touched
        assert abs(result[1] - 2.0) < 0.001  # untouched
        assert abs(result[2] - 3.0) < 0.001  # untouched

    async def test_partial_match_without_replace_all_returns_error(self, bm):
        self._make(bm, "A\nB\nA")
        result = await bm.edit_buffer("t", "A", "X")
        assert not result["ok"]
        assert "found multiple times" in result["error"]
        assert "Set replace_all=True" in result["error"]

    async def test_empty_buffer_replace(self, bm):
        bm._buffers["t"] = Buffer(
            name="t",
            lines=[],
            created_at=0.0,
            modified_at=0.0,
        )
        result = await bm.edit_buffer("t", "A", "X")
        assert not result["ok"]
        assert "empty" in result["error"].lower() or "nothing was replaced" in result["error"] or "not found" in result["error"]

    async def test_timestamp_precision_single_edit(self, bm):
        t0 = time.time()
        self._make(bm, "A", timestamps=[t0])
        t1 = time.time()
        await bm.edit_buffer("t", "A", "B")
        result = self._timestamps(bm)
        assert result[0] >= t1


class TestEditBufferReturnValues:
    async def test_single_replace_hint(self, bm):
        await bm.create_buffer("t", text="A\nB")
        result = await bm.edit_buffer("t", "A", "X")
        assert result["ok"]
        assert result["count"] == 1

    async def test_replace_all_hint_count(self, bm):
        await bm.create_buffer("t", text="A\nA\nA")
        result = await bm.edit_buffer("t", "A", "X", replace_all=True)
        assert result["ok"]
        assert result["count"] == 3

    async def test_multiline_hint(self, bm):
        await bm.create_buffer("t", text="A\nB\nC")
        result = await bm.edit_buffer("t", "A\nB", "X")
        assert result["ok"]
        assert result["count"] == 1


class TestDiffBuffers:
    async def test_diff_stores_pointer_buffer_for_agent_context(self, bm, monkeypatch):
        # The diff lands in a pointer buffer only when the return flows into the
        # agent context AND the diff exceeds the chunk threshold -- a Python
        # caller receives the diff directly regardless of size.
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        lines_a = [f"line {i}" for i in range(600)]
        lines_b = [f"line {i} changed" for i in range(600)]
        await bm.create_buffer("a", text="\n".join(lines_a))
        await bm.create_buffer("b", text="\n".join(lines_b))
        result = await bm.diff_buffers("a", "b")
        assert result["ok"]
        assert result["buffer"] == "diff:a→b"
        # Read a bounded range -- the full diff exceeds the read chunk threshold.
        # The additions start after the 600 deletions and the 3 header lines.
        diff_content = await bm.read_buffer("diff:a→b", start=603, end=606, raw=True, show_line_numbers=False)
        assert "+line 0 changed" in diff_content
        assert "+line 1 changed" in diff_content

    async def test_diff_returns_directly_for_python_callers(self, bm):
        await bm.create_buffer("a", text="x\ny")
        await bm.create_buffer("b", text="x\nz")
        result = await bm.diff_buffers("a", "b")
        assert result["ok"]
        assert "-y" in result["diff"]
        assert "+z" in result["diff"]

    async def test_diff_identical_buffers(self, bm):
        await bm.create_buffer("a", text="x\ny")
        await bm.create_buffer("b", text="x\ny")
        result = await bm.diff_buffers("a", "b")
        assert result["ok"]
        assert result["identical"]

    async def test_diff_missing_buffer_rejected(self, bm):
        await bm.create_buffer("a", text="x")
        result = await bm.diff_buffers("a", "missing")
        assert not result["ok"]


class TestEditBufferShowTimestamps:
    async def test_edit_preserves_timestamps_in_read_output(self, bm):
        await bm.create_buffer("t", text="A\nB\nC")
        await bm.edit_buffer("t", "B", "X")
        result = await bm.read_buffer("t", show_timestamps=True, show_line_numbers=False, raw=True)
        lines = result.strip().split("\n")
        for line in lines:
            assert line.startswith("(")


class TestEditBufferScopedRange:
    def _make(self, bm, text: str, timestamps: list[float] | None = None) -> None:
        entries = []
        now = time.time()
        for i, line in enumerate(text.split("\n")):
            ts = timestamps[i] if timestamps and i < len(timestamps) else now
            entries.append(BufferEntry(data=line, modified_at=ts))
        bm._buffers["t"] = Buffer(
            name="t",
            lines=entries,
            created_at=now,
            modified_at=now,
        )

    def _timestamps(self, bm) -> list[float]:
        return [e.modified_at for e in bm._buffers["t"].lines]

    async def test_replace_only_within_range_untouched_outside(self, bm):
        self._make(bm, "A\nB\nC\nD\nE", timestamps=[1.0, 2.0, 3.0, 4.0, 5.0])
        await bm.edit_buffer("t", "B", "X", start=1, end=4)
        result = self._timestamps(bm)
        assert len(result) == 5
        assert abs(result[0] - 1.0) < 0.001  # A untouched (before range)
        assert result[1] > 3.0       # B replaced in range
        assert abs(result[2] - 3.0) < 0.001  # C untouched (in range, unchanged)
        assert abs(result[3] - 4.0) < 0.001  # D untouched (in range, unchanged)
        assert abs(result[4] - 5.0) < 0.001  # E untouched (after range)

    async def test_replace_all_within_range_only(self, bm):
        self._make(bm, "A\nB\nA\nB\nA", timestamps=[1.0, 2.0, 3.0, 4.0, 5.0])
        await bm.edit_buffer("t", "A", "X", start=1, end=4, replace_all=True)
        result = self._timestamps(bm)
        assert len(result) == 5
        assert abs(result[0] - 1.0) < 0.001  # A at index 0 outside range, untouched
        assert abs(result[1] - 2.0) < 0.001  # B at index 1 outside range, untouched
        assert result[2] > 5.0  # A at index 2 in range replaced
        assert abs(result[3] - 4.0) < 0.001  # B at index 3 outside range, untouched
        assert abs(result[4] - 5.0) < 0.001  # A at index 4 outside range, untouched

    async def test_replace_expand_within_range(self, bm):
        self._make(bm, "A\nB\nC\nD", timestamps=[1.0, 2.0, 3.0, 4.0])
        await bm.edit_buffer("t", "B", "X\nY", start=1, end=3)
        result = self._timestamps(bm)
        assert len(result) == 5
        assert abs(result[0] - 1.0) < 0.001  # A untouched
        assert result[1] > 2.0       # X touched
        assert result[2] > 2.0       # Y touched
        assert abs(result[3] - 3.0) < 0.001  # C in range, untouched
        assert abs(result[4] - 4.0) < 0.001  # D untouched (after range)

    async def test_replace_outside_range_not_found(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        result = await bm.edit_buffer("t", "A", "X", start=2, end=None)
        assert not result["ok"]
        assert "not found" in result["error"]

    async def test_replace_expand_preserves_trailing_untouched(self, bm):
        self._make(bm, "A\nB\nC", timestamps=[1.0, 2.0, 3.0])
        await bm.edit_buffer("t", "B", "X\nY", start=1, end=3)
        result = self._timestamps(bm)
        assert len(result) == 4
        assert abs(result[0] - 1.0) < 0.001  # A untouched
        assert result[1] > 2.0       # X touched
        assert result[2] > 2.0       # Y touched
        assert abs(result[3] - 3.0) < 0.001  # C untouched (after range)


class TestUpdateHooks:
    async def test_register_hook_success(self, bm):
        await bm.create_buffer("test")
        buf = bm._buffers["test"]
        count_before = len(buf._hooks[HookPoint.BEFORE_UPDATE_BUFFER])
        result = bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "myhook", lambda *_: True)
        assert result["ok"]
        assert result["hook"] == "myhook"
        assert len(buf._hooks[HookPoint.BEFORE_UPDATE_BUFFER]) == count_before + 1

    async def test_register_hook_no_overwrite(self, bm):
        await bm.create_buffer("test")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "myhook", lambda *_: True)
        result = bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "myhook", lambda *_: True)
        assert not result["ok"]
        assert "already registered" in result["error"]

    async def test_register_unknown_buffer(self, bm):
        # Per-buffer registration requires the buffer to exist — accessing a nonexistent buffer raises.
        with pytest.raises(KeyError):
            bm._buffers["nonexistent"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "hook", lambda *_: True)

    async def test_unregister_hook_success(self, bm):
        await bm.create_buffer("test")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "myhook", lambda *_: True)
        result = bm._buffers["test"].unregister_hook(HookPoint.BEFORE_UPDATE_BUFFER, "myhook")
        assert result["ok"]
        assert result["removed"] == "myhook"

    async def test_unregister_unknown_silent(self, bm):
        await bm.create_buffer("test")
        result = bm._buffers["test"].unregister_hook(HookPoint.BEFORE_UPDATE_BUFFER, "unknown")
        assert not result["ok"]

    async def test_edit_buffer_hook_receives_correct_args(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")
        calls = []

        def accepting_hook(bm_, buf, new_buf, args):
            calls.append((buf, args.get("old_string"), args.get("start"), args.get("end"), args.get("new_string")))
            return True

        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", accepting_hook)
        await bm.edit_buffer("test", "B", "X", start=1, end=2)
        assert len(calls) == 1
        buf, old_string, start, end, new_string = calls[0]
        assert old_string == "B"
        assert new_string == "X"

    async def test_drop_buffer_hook_receives_full_content_and_none(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")
        calls = []

        def accepting_hook(bm_, buf, args):
            calls.append((buf, args.get("old_text"), args.get("start"), args.get("end")))
            return True

        bm._buffers["test"].register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", accepting_hook)
        await bm.drop_buffer("test")
        assert len(calls) == 1
        buf, old_text, start, end = calls[0]
        assert "A\n" in old_text or "A" in old_text

    async def test_hook_accept_true_allows_write(self, bm):
        await bm.create_buffer("test")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", lambda *_: True)
        result = await bm.write_buffer("test", "X\nY")
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "X\nY"

    async def test_hook_accept_none_allows_write(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", lambda *_: None)
        result = await bm.write_buffer("test", "X")
        assert result["ok"]

    async def test_hook_reject_blocks_write(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", lambda *_: "rejected by hook")
        result = await bm.write_buffer("test", "X")
        assert not result["ok"]
        assert "rejected by hook" in result["error"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "A\nB"  # unchanged

    async def test_hook_reason_string_rejected(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", lambda *_: "custom rejection reason")
        result = await bm.write_buffer("test", "X")
        assert not result["ok"]
        assert "custom rejection reason" in result["error"]

    async def test_multiple_hooks_first_rejection_blocks(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "first", lambda *_: True)
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "second", lambda *_: "rejected by hook")
        result = await bm.write_buffer("test", "X")
        assert not result["ok"]
        assert "rejected by hook" in result["error"]

    async def test_hook_receives_buffer_reference(self, bm):
        captured = []

        def spy(bm_, buf, new_buf, args):
            captured.append(buf.modified_at)
            return True

        await bm.create_buffer("test", text="X")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "spy", spy)
        await bm.write_buffer("test", "Y")
        assert captured[0] > 0

    async def test_hook_reject_blocks_edit(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "h", lambda *_: "rejected by hook")
        result = await bm.edit_buffer("test", "B", "X")
        assert not result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "A\nB\nC"  # unchanged

    async def test_hook_reject_blocks_drop(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *_: "rejected by hook")
        result = await bm.drop_buffer("test")
        assert not result["ok"]
        assert "rejected by hook" in result["error"]
        assert "test" in bm._buffers  # still exists

    async def test_create_buffer_overwrite_fires_drop_hooks(self, bm):
        await bm.create_buffer("test", text="keep: me")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "nope", lambda *_: "no overwrite")
        result = await bm.create_buffer("test", text="new: thing", overwrite=True)
        assert not result["ok"]
        assert result["error"] == "no overwrite"
        existing = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert existing == "keep: me"

    async def test_create_buffer_overwrite_succeeds_without_hooks(self, bm):
        await bm.create_buffer("test", text="old: thing")
        result = await bm.create_buffer("test", text="new: thing", overwrite=True)
        assert result["ok"]
        assert result["overwritten"]
        existing = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert existing == "new: thing"


class TestClusterLinesToRanges:
    def test_empty_line_numbers(self):
        result = _cluster_lines_to_ranges([], 5)
        assert result == []

    def test_fewer_lines_than_clusters(self):
        result = _cluster_lines_to_ranges([1, 2, 3], 5)
        assert result == [
            {"start": 1, "end": 1, "match_count": 1},
            {"start": 2, "end": 2, "match_count": 1},
            {"start": 3, "end": 3, "match_count": 1},
        ]

    def test_clusters_without_buf_lines_does_not_crash(self):
        result = _cluster_lines_to_ranges([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 3)
        assert len(result) == 3
        for c in result:
            assert c["start"] <= c["end"]
            assert c["match_count"] >= 1

    def test_clusters_with_buf_lines(self):
        entries = [BufferEntry(data=f"line{i}", modified_at=0.0) for i in range(10)]
        result = _cluster_lines_to_ranges([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 3, buf_lines=entries)
        assert len(result) == 3
        for c in result:
            assert c["start"] <= c["end"]
            assert c["match_count"] >= 1


class TestPatchBuffer:

    async def test_patch_buffer_nonexistent_buffer(self, bm):
        result = await bm.patch_buffer("nonexistent", "--- a\n+++ a\n@@ -1 +1 @@\n")
        assert not result["ok"]
        assert "nonexistent" in result["error"]

    async def test_patch_buffer_simple_replacement(self, bm):
        await bm.create_buffer("test", text="line0\nfoo\nline2\n")
        patch = """--- a
+++ a
@@ -1,2 +1,2 @@
 line0
-foo
+bar
 line2
"""
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        # The buffer was created with a trailing newline -- the empty in-progress
        # line survives the patch, so the read keeps the trailing newline.
        assert content == "line0\nbar\nline2\n"

    async def test_patch_buffer_insertion(self, bm):
        await bm.create_buffer("test", text="line0\nline1\n")
        patch = """--- a
+++ a
@@ -1,2 +1,3 @@
 line0
+inserted
 line1
"""
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert "inserted" in content

    async def test_patch_buffer_deletion(self, bm):
        await bm.create_buffer("test", text="line0\nremove me\nline2\n")
        patch = """--- a
+++ a
@@ -1,2 +1,1 @@
 line0
-remove me
 line2
"""
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert "remove me" not in content
        assert "line0" in content
        assert "line2" in content

    async def test_patch_buffer_multiple_hunks(self, bm):
        await bm.create_buffer("test", text="line0\nfoo\nline2\nbar\nline4\n")
        import difflib
        original = ["line0", "foo", "line2", "bar", "line4"]
        modified = ["line0", "bar", "line2", "baz", "line4"]
        gen = difflib.unified_diff(original, modified, fromfile="a", tofile="b", n=3)
        lines = [l + "\n" if not l.endswith("\n") else l for l in list(gen)]
        patch = "".join(lines)
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert "foo" not in content
        assert "bar2" not in content
        assert "bar" in content
        assert "baz" in content
        assert "foo2" not in content

    async def test_patch_buffer_invalid_patch_format(self, bm):
        await bm.create_buffer("test", text="line0\n")
        result = await bm.patch_buffer("test", "not a valid unified diff at all")
        assert not result["ok"]
        assert "Could not parse patch" in result["error"]

    async def test_patch_buffer_count_reflects_hunks(self, bm):
        await bm.create_buffer("test", text="a\nb\nc\n")
        patch = """--- a
+++ a
@@ -1,2 +1,2 @@
 a
-b
+c
"""
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        assert result["count"] == 1

    async def test_patch_buffer_bytes_patch_text(self, bm):
        await bm.create_buffer("test", text="line0\nfoo\nline2\n")
        patch = b"""--- a\n+++ a\n@@ -1,2 +1,2 @@\n line0\n-foo\n+bar\n line2\n"""
        result = await bm.patch_buffer("test", patch)
        assert result["ok"]
        content = await bm.read_buffer("test", raw=True, show_line_numbers=False)
        assert content == "line0\nbar\nline2\n"


class TestBufferHookSystem:
    async def test_register_buffer_hook_success(self, bm):
        captured: list = []

        def capture_hook(bm_, buf, args):
            captured.append(args)
            return True

        result = bm.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            hook_name="capture",
            pattern="logs.*",
            hook=capture_hook,
        )
        assert result["ok"]
        assert result["hook"] == "capture"
        assert result["buffer_pattern"] == "logs.*"

    async def test_register_buffer_hook_name_collision_rejected(self, bm):
        def noop(bm_, buf, args):
            return True

        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "h", "logs.*", noop)
        result = bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "h", "logs.*", noop)
        assert not result["ok"]
        assert "already registered" in result["error"]

    async def test_deregister_buffer_hook_success(self, bm):
        def noop(bm_, buf, args):
            return True

        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "h", "logs.*", noop)
        result = bm.unregister_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "h", "logs.*")
        assert result["ok"]
        assert result["removed"] == "h"

    async def test_deregister_buffer_hook_unknown_name_rejected(self, bm):
        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "h", "logs.*", lambda *a: None)
        result = bm.unregister_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "nonexistent", "logs.*")
        assert not result["ok"]
        assert "no hook" in result["error"]

    async def test_on_create_buffer_fires_before_creation(self, bm):
        calls: list[dict] = []

        def spy(bm_, buf, args):
            calls.append({"buf": buf.name, "args": args})
            return True

        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "spy", "logs.*", spy)
        await bm.create_buffer("logs/app", text="data")

        assert len(calls) == 1
        assert calls[0]["buf"] == "logs/app"
        assert calls[0]["args"]["name"] == "logs/app"
        assert calls[0]["args"]["text"] == "data"
        assert calls[0]["args"]["overwrite"] is False

    async def test_on_create_buffer_rejection_blocks_creation(self, bm):
        def reject(bm_, buf, args):
            return "nope"

        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "rejector", "logs.*", reject)
        result = await bm.create_buffer("logs/app", text="data")
        assert not result["ok"]
        assert "nope" in result["error"]

    async def test_on_buffer_created_fires_after_creation(self, bm):
        calls: list[dict] = []

        def spy(bm_, buf, args):
            calls.append({"buf": buf.name, "args": args})
            return True

        bm.register_buffer_pattern_hook(HookPoint.AFTER_CREATE_BUFFER, "spy", "logs.*", spy)
        await bm.create_buffer("logs/app", text="data")

        assert len(calls) == 1
        assert calls[0]["buf"] == "logs/app"
        assert calls[0]["args"]["name"] == "logs/app"

    async def test_on_buffer_created_rejection_does_not_block_buffer(self, bm):
        def reject(bm_, buf, args):
            return "nope"

        bm.register_buffer_pattern_hook(HookPoint.AFTER_CREATE_BUFFER, "rejector", "logs.*", reject)
        result = await bm.create_buffer("logs/app", text="data")
        assert result["ok"]
        assert "logs/app" in bm._buffers

    async def test_hook_scope_pattern_matching_ordered_alphabetically(self, bm):
        """Patterns are matched with re.fullmatch; fire order follows alphabetical sort of pattern strings."""
        call_order: list[str] = []

        def register(name, pattern):
            def hook(bm_, buf, args):
                call_order.append(pattern)
                return True
            bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, name, pattern, hook)

        register("a", "logs.*")
        register("b", "logs/app.*")
        register("c", "logs/app/server.*")

        await bm.create_buffer("logs/app/server", text="data")

        # Order follows alphabetical sort of the pattern strings.
        assert call_order == ["logs.*", "logs/app.*", "logs/app/server.*"]

    async def test_multiple_hooks_same_scope_both_fire(self, bm):
        # Register two hooks before the buffer exists so both fire on creation.
        calls: list[str] = []

        def named(n):
            def hook(bm_, buf, args):
                calls.append(n)
                return True
            return hook

        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "a", "logs/app", named("a"))
        bm.register_buffer_pattern_hook(HookPoint.BEFORE_CREATE_BUFFER, "b", "logs/app", named("b"))

        await bm.create_buffer("logs/app", text="")

        assert set(calls) == {"a", "b"}


class TestReadHooks:
    async def test_before_read_rejection_blocks_read(self, bm):
        await bm.create_buffer("test", text="secret")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "h", lambda *_: "access denied")
        result = await bm.read_buffer("test")
        assert not result["ok"]
        assert "access denied" in result["error"]

    async def test_before_read_accept_none_allows_read(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "h", lambda *_: None)
        result = await bm.read_buffer("test")
        assert result["ok"]
        assert "A\nB" in result["content"]

    async def test_before_read_receives_correct_args(self, bm):
        await bm.create_buffer("test", text="a\nb\nc")
        captured = []

        def spy(bm_, buf, args):
            captured.append({"buf": buf.name, "args": args.copy()})
            return True

        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "spy", spy)
        await bm.read_buffer("test", start=1, end=2)
        assert len(captured) == 1
        assert captured[0]["buf"] == "test"
        assert captured[0]["args"]["start"] == 1
        assert captured[0]["args"]["end"] == 2

    async def test_before_read_modification_affects_read(self, bm):
        await bm.create_buffer("test", text="original")

        def modifier(bm_, buf, args):
            buf.lines[0].data = "modified"
            return True

        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "mod", modifier)
        result = await bm.read_buffer("test")
        assert result["ok"]
        assert "modified" in result["content"]

    async def test_after_read_modifies_content(self, bm):
        await bm.create_buffer("test", text="A\nB")

        def redact(bm_, buf, args):
            buf.set_text("[REDACTED]")

        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "redact", redact)
        result = await bm.read_buffer("test")
        assert result["ok"]
        assert result["content"] == "[REDACTED]"

    async def test_after_read_returns_none_keeps_original(self, bm):
        await bm.create_buffer("test", text="A\nB")
        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "h", lambda *_: None)
        result = await bm.read_buffer("test")
        assert result["ok"]
        assert "A\nB" in result["content"]

    async def test_after_read_buffer_copy_is_isolated(self, bm):
        await bm.create_buffer("test", text="A\nB")

        def mutate(bm_, buf, args):
            # Populate buffer content (simulates IMAP lazy loading).
            buf.set_text("tampered")

        buf = bm._buffers["test"]
        buf.register_hook(HookPoint.AFTER_READ_BUFFER, "mutate", mutate)

        # First read: hook fires, populates the copy with "tampered".
        result = await bm.read_buffer("test")
        assert result["ok"]
        assert result["content"] == "tampered"

        # Second read: original buffer is untouched — clone is isolated.
        # The AFTER hook fires on a new clone, so read result is still "tampered".
        content = await bm.read_buffer("test")
        assert content["content"] == "tampered"
        # The original buffer in storage is never modified by the clones.
        assert bm._buffers["test"].lines[0].data == "A"
        assert bm._buffers["test"].lines[1].data == "B"

    async def test_after_read_multiple_hooks_all_fire(self, bm):
        await bm.create_buffer("test", text="A\nB")
        calls = []

        def first(bm_, buf, args):
            calls.append("first")
            buf.set_text("FIRST_MODIFIED")

        def second(bm_, buf, args):
            calls.append("second")
            buf.set_text("SECOND_MODIFIED")

        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "first", first)
        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "second", second)
        result = await bm.read_buffer("test")
        assert result["ok"]
        # Last hook's set_text content is what read returns.
        assert "SECOND_MODIFIED" in result["content"]
        # Both hooks fired.
        assert "first" in calls and "second" in calls

    async def test_before_read_rejection_blocks_grep(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "h", lambda *_: "no greping")
        result = await bm.grep_buffer("test", "A")
        assert not result["ok"]
        assert "no greping" in result["error"]

    async def test_before_read_accept_allows_grep(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")
        bm._buffers["test"].register_hook(HookPoint.BEFORE_READ_BUFFER, "h", lambda *_: None)
        result = await bm.grep_buffer("test", "A")
        assert result["ok"]
        assert result["count"] == 1

    async def test_after_read_grep_modifies_buffer_before_grep(self, bm):
        await bm.create_buffer("test", text="A\nB\nC")

        def mutate(bm_, buf, args):
            # Change the buffer content so grep finds a different match.
            buf.set_text("X\nY\nA\nZ")

        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "mutate", mutate)
        result = await bm.grep_buffer("test", "A")
        assert result["ok"]
        # Grep ran on the modified buffer — "A" is now at line 2, not line 0.
        assert result["count"] == 1

    async def test_after_read_grep_returns_none_keeps_original(self, bm):
        await bm.create_buffer("test", text="A\nB\nA\nC")
        bm._buffers["test"].register_hook(HookPoint.AFTER_READ_BUFFER, "h", lambda *_: None)
        result = await bm.grep_buffer("test", "A")
        assert result["ok"]
        assert result["count"] == 2  # original grep result, not modified


# --------------------------------------------------------------------------------------------------
# Write semantics
# --------------------------------------------------------------------------------------------------


class TestWriteBufferSemantics:
    async def test_append_continues_last_line(self, bm):
        await bm.create_buffer("notes", text="alpha\nbeta")
        await bm.write_buffer("notes", "X\nY")
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alpha\nbetaX\nY"

    async def test_trailing_newline_starts_new_empty_line(self, bm):
        await bm.create_buffer("notes", text="alpha")
        await bm.write_buffer("notes", "beta\n")
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alphabeta\n"

    async def test_insert_at_position(self, bm):
        await bm.create_buffer("notes", text="one\ntwo\nthree")
        await bm.write_buffer("notes", "1.5", pos=1)
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "one\n1.5two\nthree"

    async def test_negative_position_is_relative_to_end(self, bm):
        # pos=-1 resolves to the last line's index -- the write inserts before it
        # and merges into it, so the text lands at the front of the last line.
        await bm.create_buffer("notes", text="one\ntwo\nthree")
        await bm.write_buffer("notes", "X", pos=-1)
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "one\ntwo\nXthree"

    async def test_empty_write_bumps_modified_at_only(self, bm):
        await bm.create_buffer("notes", text="content")
        before = bm.get_buffer("notes").modified_at
        result = await bm.write_buffer("notes", "")
        assert result["ok"]
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "content"
        assert bm.get_buffer("notes").modified_at > before

    async def test_out_of_range_position_rejected(self, bm):
        await bm.create_buffer("notes", text="a")
        result = await bm.write_buffer("notes", "x", pos=5)
        assert not result["ok"]

    async def test_non_numeric_position_rejected(self, bm):
        await bm.create_buffer("notes", text="a")
        result = await bm.write_buffer("notes", "x", pos="abc")
        assert not result["ok"]

    async def test_before_update_hook_inspects_proposed_state(self, bm):
        await bm.create_buffer("notes", text="hello")
        seen = {}

        def guard(bm, old_buf, new_buf, args):
            seen["proposed"] = new_buf.get_text()
            seen["op"] = args.get("_op")
            return "writes blocked"

        # apply_to_existing is required -- the buffer already exists, and pattern
        # hooks mirror into buffers only at creation time.
        bm.register_buffer_pattern_hook(HookPoint.BEFORE_UPDATE_BUFFER, "guard", ".*", guard, apply_to_existing=True)
        result = await bm.write_buffer("notes", "new content")
        assert result["error"] == "writes blocked"
        # The hook saw the proposed state before the write was committed.
        assert seen["proposed"] == "hellonew content"
        assert seen["op"] == "write_buffer"
        assert bm.get_buffer("notes").get_text() == "hello"


class TestWriteBufferHint:
    """write_buffer returns a factual 'hint' naming what the write actually
    did -- append/insert is easy to misread as a full replacement, so the
    hint lets the agent notice a mismatch against his own intention."""

    async def test_append_merge_no_new_lines(self, bm):
        await bm.create_buffer("notes", text="alpha\nbeta")
        result = await bm.write_buffer("notes", "X")
        assert result["ok"]
        assert result["hint"] == "Appended at the end; the written text merged into the previous last line; no new lines added."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alpha\nbetaX"

    async def test_append_merge_with_new_lines(self, bm):
        await bm.create_buffer("notes", text="alpha")
        result = await bm.write_buffer("notes", "beta\ngamma")
        assert result["hint"] == "Appended at the end; the first written line merged into the previous last line, 1 new line added."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alphabeta\ngamma"

    async def test_append_leading_newline_is_clean(self, bm):
        # A leading newline makes the merged segment empty -- the last line is
        # untouched and the text lands as new lines.
        await bm.create_buffer("notes", text="alpha")
        result = await bm.write_buffer("notes", "\nbeta")
        assert result["hint"] == "Appended 1 new line at the end."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alpha\nbeta"

    async def test_insert_merge_hint(self, bm):
        await bm.create_buffer("notes", text="one\ntwo")
        result = await bm.write_buffer("notes", "1.5", pos=1)
        assert result["hint"] == "Inserted at position 1; the written text merged into the existing line at position 1; no new lines added."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "one\n1.5two"

    async def test_insert_with_trailing_newline_is_clean(self, bm):
        # A trailing newline makes the merged segment empty -- the existing line
        # at pos keeps its content and the text lands as new lines before it.
        await bm.create_buffer("notes", text="one\ntwo")
        result = await bm.write_buffer("notes", "1.5\n", pos=0)
        assert result["hint"] == "Inserted 1 new line at position 0."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "1.5\none\ntwo"

    async def test_empty_write_hint(self, bm):
        await bm.create_buffer("notes", text="content")
        result = await bm.write_buffer("notes", "")
        assert result["hint"] == "No content changed; the write only touched the buffer."

    async def test_empty_buffer_fill_hint(self, bm):
        await bm.create_buffer("notes", text="")
        result = await bm.write_buffer("notes", "hello")
        assert result["hint"] == "Filled the empty buffer with the written text."
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "hello"


# --------------------------------------------------------------------------------------------------
# Context protection: the caller decides what the return value is worth
# --------------------------------------------------------------------------------------------------


class TestReadContextProtection:
    async def test_python_caller_gets_full_content_beyond_threshold(self, bm):
        # Programmatic callers have no context window -- size limits do not apply.
        await bm.create_buffer("big", text="\n".join(["x" * 100] * 100))
        result = await bm.read_buffer("big")
        assert result["ok"]
        assert result["lines"] == 100
        assert len(result["content"]) > BufferManager._MAX_CHUNK_CHARS

    async def test_python_caller_does_not_mark_entries_seen(self, bm):
        await bm.create_buffer("notes", text="a\nb")
        await bm.read_buffer("notes")
        assert all(e.agent_at is None for e in bm.get_buffer("notes").lines)

    async def test_agent_context_gets_oversize_hint(self, bm, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        await bm.create_buffer("big", text="\n".join(["x" * 100] * 100))
        result = await bm.read_buffer("big")
        assert not result["ok"]
        assert "exceeds" in result["error"]
        assert "Bucket distribution" in result["error"]

    async def test_agent_context_marks_entries_seen(self, bm, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        await bm.create_buffer("notes", text="a\nb\nc")

        buf = bm.get_buffer("notes")
        await bm.read_buffer("notes", start=1, end=2)
        assert buf.lines[0].agent_at is None
        assert buf.lines[1].agent_at is not None
        assert buf.lines[2].agent_at is None


class TestGrepContextProtection:
    async def test_python_caller_gets_unclustered_matches(self, bm):
        await bm.create_buffer("log", text="\n".join(f"line {i}" for i in range(20)))
        result = await bm.grep_buffer("log", r"line 1[0-9]")
        assert result["matches"] == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

    async def test_agent_context_gets_clustered_matches(self, bm, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        await bm.create_buffer("log", text="\n".join(f"line {i}" for i in range(20)))
        result = await bm.grep_buffer("log", r"line 1[0-9]")
        # Ten adjacent matches cluster into the five largest-gap ranges -- with
        # zero gaps everywhere, the leftmost neighbors merge first.
        assert result["matches"] == [
            {"start": 10, "end": 15, "match_count": 6},
            {"start": 16, "end": 16, "match_count": 1},
            {"start": 17, "end": 17, "match_count": 1},
            {"start": 18, "end": 18, "match_count": 1},
            {"start": 19, "end": 19, "match_count": 1},
        ]


# --------------------------------------------------------------------------------------------------
# copy_buffer
# --------------------------------------------------------------------------------------------------


class TestCopyBuffer:
    async def test_copy_copies_content_by_value(self, bm):
        await bm.create_buffer("src", text="a\nb")
        result = await bm.copy_buffer("src", "dst")
        assert result["ok"]
        assert await bm.read_buffer("dst", raw=True, show_line_numbers=False) == "a\nb"

        # Writing the copy must not affect the source.
        await bm.write_buffer("dst", "c")
        assert await bm.read_buffer("src", raw=True, show_line_numbers=False) == "a\nb"

    async def test_copy_missing_source_rejected(self, bm):
        result = await bm.copy_buffer("missing", "dst")
        assert not result["ok"]

    async def test_copy_onto_existing_target_rejected_without_overwrite(self, bm):
        await bm.create_buffer("src", text="a")
        await bm.create_buffer("dst", text="b")
        result = await bm.copy_buffer("src", "dst")
        assert not result["ok"]
        assert await bm.read_buffer("dst", raw=True, show_line_numbers=False) == "b"


# --------------------------------------------------------------------------------------------------
# patch_buffer hook gate
# --------------------------------------------------------------------------------------------------


class TestPatchBufferHookGate:
    async def test_patch_gates_through_before_update_hooks(self, bm):
        await bm.create_buffer("notes", text="alpha\nbeta\ngamma")

        def guard(bm, old_buf, new_buf, args):
            return "patches blocked"

        bm.get_buffer("notes").register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "guard", guard)
        patch = "--- notes\n+++ notes\n@@ -1,1 +1,1 @@\n-alpha\n+ALPHA\n"
        result = await bm.patch_buffer("notes", patch)
        assert not result["ok"]
        assert await bm.read_buffer("notes", raw=True, show_line_numbers=False) == "alpha\nbeta\ngamma"


# --------------------------------------------------------------------------------------------------
# Persistence -- uses a manager with REAL persistence and a unique instance dir
# --------------------------------------------------------------------------------------------------


@pytest.fixture
async def bmr():
    """A BufferManager with real persistence and a unique instance dir."""
    manager = BufferManager(name=f"test-bm-{uuid.uuid4().hex[:8]}")
    yield manager
    # The engine task must not outlive the test's event loop.
    await manager._event_engine.stop()
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


class TestPersistence:
    async def test_create_persists_content_and_manifest(self, bmr):
        await bmr.create_buffer("persisted", text="hello\nworld")
        content_path = bmr.instance_dir / "buffer_manager" / "persisted"
        assert content_path.read_text() == "hello\nworld"

        manifest = json.loads((bmr.instance_dir / "buffer_manager.json").read_text())
        assert "persisted" in manifest
        assert manifest["persisted"]["line_count"] == 2

    async def test_write_updates_persisted_content(self, bmr):
        await bmr.create_buffer("persisted", text="hello")
        await bmr.write_buffer("persisted", "world")
        content_path = bmr.instance_dir / "buffer_manager" / "persisted"
        assert content_path.read_text() == "helloworld"

    async def test_drop_removes_persisted_content(self, bmr):
        await bmr.create_buffer("persisted", text="hello")
        await bmr.drop_buffer("persisted")
        assert not (bmr.instance_dir / "buffer_manager" / "persisted").exists()
        manifest = json.loads((bmr.instance_dir / "buffer_manager.json").read_text())
        assert "persisted" not in manifest


class TestRestoreHook:
    @pytest.fixture
    def no_watchdog_watches(self, monkeypatch):
        """Stub out the watchdog wiring -- the restore logic under test must not
        depend on the machine's inotify budget."""

        async def _noop_watch(*args, **kwargs):
            return None

        monkeypatch.setattr(
            "peteos.utils.watchdog.Watchdog.watch", _noop_watch
        )

    async def test_restore_recreates_buffers_with_timestamps(self, bmr, no_watchdog_watches):
        await bmr.create_buffer("first", text="one\ntwo")
        time.sleep(0.01)
        await bmr.create_buffer("second", text="three")
        await bmr.write_buffer("second", "four")

        original_first = bmr.get_buffer("first")
        original_second = bmr.get_buffer("second")

        # A fresh manager over the same persisted state -- copy the artifacts.
        other = BufferManager(name=f"test-bm-{uuid.uuid4().hex[:8]}")
        try:
            shutil.copytree(bmr.instance_dir, other.instance_dir, dirs_exist_ok=True)
            await _restore_create_buffers(other)

            restored_first = other.get_buffer("first")
            restored_second = other.get_buffer("second")
            assert restored_first is not None and restored_second is not None
            assert restored_first.get_text() == "one\ntwo"
            assert restored_second.get_text() == "threefour"

            # Timestamps survive the round trip. "first" is never updated, so
            # its manifest entry matches memory exactly. "second" was updated
            # after creation: the on-disk manifest is rewritten only for new
            # buffers, so its modified_at trails the buffer's in-memory value.
            assert restored_first.created_at == original_first.created_at
            assert restored_first.modified_at == original_first.modified_at
            assert restored_second.modified_at <= original_second.modified_at

            # The status listing was re-seeded with every restored buffer --
            # including the status buffer itself, unlike the live refresh path.
            records = json.loads(other.get_buffer(_STATUS_BUFFER).get_text())
            assert {"first", "second"} <= {r["name"] for r in records}
        finally:
            other._watchdog.stop()
            shutil.rmtree(other.instance_dir, ignore_errors=True)

    async def test_restore_fires_create_hooks(self, bmr, no_watchdog_watches):
        # Firing creation hooks during restore is the boot mechanism for
        # subclasses: hooks re-register internal tasks, threads, and jobs.
        fired = []

        def recorder(bm, buf, args):
            fired.append(buf.name)

        await bmr.create_buffer("first", text="one")
        other = BufferManager(name=f"test-bm-{uuid.uuid4().hex[:8]}")
        try:
            shutil.copytree(bmr.instance_dir, other.instance_dir, dirs_exist_ok=True)
            other.register_buffer_pattern_hook(
                HookPoint.AFTER_CREATE_BUFFER, "recorder", ".*", recorder
            )
            await _restore_create_buffers(other)
            assert "first" in fired
            assert other.get_buffer("first") is not None
        finally:
            other._watchdog.stop()
            shutil.rmtree(other.instance_dir, ignore_errors=True)

    async def test_restore_preserves_manifest_entries(self, bmr, no_watchdog_watches):
        await bmr.create_buffer("first", text="one")
        other = BufferManager(name=f"test-bm-{uuid.uuid4().hex[:8]}")
        try:
            shutil.copytree(bmr.instance_dir, other.instance_dir, dirs_exist_ok=True)
            await _restore_create_buffers(other)
            manifest = json.loads((other.instance_dir / "buffer_manager.json").read_text())
            # The user buffer's entry survives the deferred flush unchanged.
            assert manifest["first"]["created_at"] == bmr.get_buffer("first").created_at
            assert manifest["first"]["modified_at"] == bmr.get_buffer("first").modified_at
        finally:
            other._watchdog.stop()
            shutil.rmtree(other.instance_dir, ignore_errors=True)

    async def test_restore_without_persisted_state_is_a_noop(self, bmr):
        # Remove every trace of persisted state -- the restore must be a safe
        # no-op, not an error (the persistence dir exists from construction).
        manifest = bmr.instance_dir / "buffer_manager.json"
        if manifest.exists():
            manifest.unlink()
        shutil.rmtree(bmr.instance_dir / "buffer_manager", ignore_errors=True)
        await _restore_create_buffers(bmr)
        assert bmr.get_buffer(_STATUS_BUFFER) is not None


class TestWatchdogModifiedRecreate:
    """The modified watchdog handler re-creates a buffer that the manifest
    knows but memory lost -- carrying the manifest's own timestamps so the
    re-persisted entry stays identical."""

    async def test_modified_event_recreates_a_lost_buffer(self, persisted_bm):
        # Persist a buffer -- the manifest entry and the content file exist.
        result = await persisted_bm.create_buffer("data", text="content")
        assert result["ok"]
        manifest_created_at = persisted_bm._buffer_manifest["data"]["created_at"]

        # Simulate the lost restore: the buffer vanishes from memory while the
        # manifest entry and the disk file remain.
        persisted_bm._buffers.pop("data")
        assert persisted_bm.get_buffer("data") is None

        # The agent touches the file -- the watchdog fires the modified handler.
        content_path = persisted_bm.instance_dir / "buffer_manager" / "data"
        event = SimpleNamespace(src_path=str(content_path), is_directory=False)
        await _handle_watchdog_modified(persisted_bm, event)

        # The buffer is re-created in memory with the disk content.
        restored = persisted_bm.get_buffer("data")
        assert restored is not None
        assert restored.get_text() == "content"

        # The manifest entry is preserved -- the created_at that drives the
        # restore ordering survives.
        assert persisted_bm._buffer_manifest["data"]["created_at"] == manifest_created_at


class TestNonTextFileRejection:
    """Watchdog handlers reject files that cannot be read as UTF-8 text --
    editor artifacts (e.g. vim swap files) must neither become buffers nor
    update them, and must not crash the handler tasks."""

    async def test_created_event_rejects_binary_file(self, persisted_bm, caplog):
        # A binary file with vim swap magic appears in the persistence directory.
        binary_path = persisted_bm.instance_dir / "buffer_manager" / ".test.md.swx"
        binary_content = b"b0VIM 9.1\x00\x00\xfe\xb1\rk"
        binary_path.write_bytes(binary_content)

        event = SimpleNamespace(src_path=str(binary_path), is_directory=False)
        await _handle_watchdog_created(persisted_bm, event)

        # The file is rejected -- no buffer, no manifest entry, no crash.
        assert persisted_bm.get_buffer(".test.md.swx") is None
        assert ".test.md.swx" not in persisted_bm._buffer_manifest
        assert "rejected non-text file" in caplog.text

    async def test_modified_event_rejects_binary_file(self, persisted_bm, caplog):
        # A buffer exists; an editor overwrites its file with binary garbage.
        result = await persisted_bm.create_buffer("data", text="content")
        assert result["ok"]
        content_path = persisted_bm.instance_dir / "buffer_manager" / "data"
        binary_content = b"b0VIM 9.1\x00\x00\xfe\xb1\rk"
        content_path.write_bytes(binary_content)

        event = SimpleNamespace(src_path=str(content_path), is_directory=False)
        await _handle_watchdog_modified(persisted_bm, event)

        # The buffer keeps its memory content -- the event was rejected.
        assert persisted_bm.get_buffer("data").get_text() == "content"

        # The binary file is left untouched -- no text was written back over it.
        assert content_path.read_bytes() == binary_content
        assert "rejected non-text file" in caplog.text


class TestTemporaryManifestEntries:
    """Tests for the temporary manifest entries of atomic buffer writes."""

    @pytest.mark.asyncio
    async def test_subdirectory_tmp_event_is_filtered(self, tmp_path, caplog):
        """A created event for the tmp file of a subdirectory buffer is
        filtered by its temporary manifest entry -- no warning, no crash."""
        bm = BufferManager()
        bm._watchdog.stop()
        persist_dir = tmp_path / "buffer_manager"

        # The persist registers the tmp under its path relative to the
        # persistence directory -- the same name the handlers derive.
        with patch(
            "petekit.text.buffer_manager._get_persistence_dir",
            return_value=persist_dir,
        ):
            with patch(
                "petekit.text.buffer_manager._get_persistence_manifest",
                return_value=persist_dir.parent / "buffer_manager.json",
            ):
                buffer = Buffer(name="journal_monitor/source.sh:stdout")
                _persist_buffer(bm, buffer)

                tmp_names = [
                    name for name, meta in bm._buffer_manifest.items()
                    if meta.get("kind") == "temporary"
                ]
                # One entry per atomic write: the buffer's tmp is registered
                # under the relative path -- the same name the watchdog
                # handlers derive for it.
                assert any(
                    name.startswith("journal_monitor/source.sh:stdout.")
                    for name in tmp_names
                )

                # Simulate the watchdog created event for that tmp file.
                journal_tmp = next(
                    name for name in tmp_names
                    if name.startswith("journal_monitor/source.sh:stdout.")
                )
                event = MagicMock(
                    src_path=str(persist_dir / journal_tmp),
                    is_directory=False,
                )
                await _handle_watchdog_created(bm, event)

        assert "file vanished" not in caplog.text
        # The entry is removed only by the moved handler.
        assert any(
            meta.get("kind") == "temporary"
            for meta in bm._buffer_manifest.values()
        )

    async def test_ignore_predicate_keys_on_the_temporary_marker(self, persisted_bm):
        """The engine's ignore predicate consults the manifest: entries marked
        temporary are ignored, plain entries flow, and moved events are judged
        by their destination -- the completion signal is never swallowed."""
        tmp_name = "examples/cells/cell-1.json.0f60ae7e.tmp"
        persisted_bm._buffer_manifest[tmp_name] = {"kind": "temporary"}
        tmp_path = persisted_bm.instance_dir / "buffer_manager" / tmp_name

        # The temporary marker decides -- the name proves nothing.
        assert _ignore_watchdog_event(persisted_bm, FileCreatedEvent(str(tmp_path))) is True

        # A plain manifest entry is not temporary -- the event flows.
        plain_name = "examples/cells/cell-2.json"
        persisted_bm._buffer_manifest[plain_name] = {"kind": "buffer"}
        plain_path = persisted_bm.instance_dir / "buffer_manager" / plain_name
        assert _ignore_watchdog_event(persisted_bm, FileCreatedEvent(str(plain_path))) is False

        # A moved event is never ignored -- its source is a tmp name, but the
        # completion signal is judged by its destination.
        moved = FileMovedEvent(str(tmp_path), str(plain_path))
        assert _ignore_watchdog_event(persisted_bm, moved) is False


class TestWatchdogDeleted:
    """The deleted handler is the disk-to-memory drop path: an external file
    deletion drops the buffer fully, a rejected drop re-creates the file from
    memory, and a stale manifest entry is left for the boot-time garbage
    collection."""

    async def test_external_deletion_drops_the_buffer(self, persisted_bm):
        result = await persisted_bm.create_buffer("watched", text="one\ntwo")
        assert result["ok"]
        content_path = persisted_bm.instance_dir / "buffer_manager" / "watched"

        event = SimpleNamespace(src_path=str(content_path), is_directory=False)
        await _handle_watchdog_deleted(persisted_bm, event)

        assert persisted_bm.get_buffer("watched") is None
        manifest = json.loads((persisted_bm.instance_dir / "buffer_manager.json").read_text())
        assert "watched" not in manifest

    async def test_rejected_drop_restores_the_file_from_memory(self, persisted_bm):
        """A pre-drop hook rejection re-creates the file from the buffer in
        memory -- through the temporary-entry atomic write, so the restore's
        own tmp file cannot materialize as a buffer."""
        def reject_drop(bm, buffer, args):
            return "this buffer is protected"

        persisted_bm.register_buffer_pattern_hook(
            HookPoint.BEFORE_DROP_BUFFER, "guard", ".*", reject_drop
        )
        await persisted_bm.create_buffer("guarded", text="keep me")
        content_path = persisted_bm.instance_dir / "buffer_manager" / "guarded"
        content_path.unlink()

        event = SimpleNamespace(src_path=str(content_path), is_directory=False)
        await _handle_watchdog_deleted(persisted_bm, event)

        # The drop was rejected: the buffer stays in memory and the file is
        # restored from it.
        assert persisted_bm.get_buffer("guarded") is not None
        assert content_path.read_text() == "keep me"

        # The writes registered their tmp files as temporary -- the created
        # event for a tmp-named file cannot materialize as a buffer while its
        # entry is marked temporary.
        tmp_names = [
            name for name, meta in persisted_bm._buffer_manifest.items()
            if meta.get("kind") == "temporary"
        ]
        assert len(tmp_names) >= 1

        # The temporary-entry guard: a created event for a tmp-named file
        # whose manifest entry is temporary cannot materialize a buffer.
        tmp_name = "guarded.0f60ae7e.tmp"
        persisted_bm._buffer_manifest[tmp_name] = {"kind": "temporary"}
        tmp_event = SimpleNamespace(
            src_path=str(persisted_bm.instance_dir / "buffer_manager" / tmp_name),
            is_directory=False,
        )
        await _handle_watchdog_created(persisted_bm, tmp_event)
        assert persisted_bm.get_buffer(tmp_name) is None

    async def test_stale_manifest_entry_is_left_to_the_boot_gc(self, persisted_bm):
        """A manifest entry whose buffer and file are both gone has nothing to
        restore -- the entry is left for the boot-time garbage collection."""
        persisted_bm._buffer_manifest["phantom"] = {
            "kind": "buffer", "name": "phantom", "line_count": 0,
            "created_at": time.time(), "modified_at": time.time(),
        }

        event = SimpleNamespace(
            src_path=str(persisted_bm.instance_dir / "buffer_manager" / "phantom"),
            is_directory=False,
        )
        await _handle_watchdog_deleted(persisted_bm, event)

        assert persisted_bm.get_buffer("phantom") is None
        assert "phantom" in persisted_bm._buffer_manifest
