"""Unit tests for StreamBufferManager: stream markers, append-only writes, and time-based reading."""

from __future__ import annotations

import shutil
import uuid

import pytest

from peteos.engine import Runner

from petekit.stream.stream_buffer_manager import StreamBufferManager, _resolve_time
from petekit.text.buffer import BufferEntry
from petekit.text.buffer_manager import HookPoint


@pytest.fixture
def sbm():
    """A real StreamBufferManager with its own instance dir, cleaned up afterwards."""
    manager = StreamBufferManager(name=f"test-sbm-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


@pytest.fixture
async def sbm_with_stream(sbm):
    """A real stream whose six entries carry fixed timestamps 10..60.

    The last entry is the empty in-progress line a real append-only stream
    ends with.
    """
    await sbm.create_stream_buffer("stream:t", text="a\nb\nc\nd\ne\n")
    buf = sbm.get_buffer("stream:t")
    data = ["a", "b", "c", "d", "e", ""]
    ts = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    buf.lines = [BufferEntry(data=d, modified_at=t) for t, d in zip(ts, data)]
    buf.modified_at = ts[-1]
    return sbm


def _timestamps(content: str) -> list[float]:
    """Extract the timestamp prefixes from time-based read content."""
    return [
        float(line.split(")")[0].split("(")[1])
        for line in content.split("\n")
        if "(" in line
    ]


class TestResolveTime:
    def test_positive_passes_through(self):
        assert _resolve_time(123.456, anchor=200.0) == 123.456

    def test_negative_adds_to_anchor(self):
        assert _resolve_time(-30.0, anchor=100.0) == 70.0

    def test_negative_zero_is_absolute_not_relative(self):
        # -0.0 compares equal to 0.0 and must not be treated as a relative
        # offset -- otherwise it would resolve to the anchor itself.
        assert _resolve_time(-0.0, anchor=100.0) == 0.0
        assert _resolve_time(-0.0, anchor=100.0) < 100.0


class TestStreamMarkers:
    async def test_create_stream_buffer_marks_the_buffer(self, sbm):
        result = await sbm.create_stream_buffer("events", text="entry\n")
        assert result["ok"]
        assert sbm.get_buffer("events") is not None
        assert sbm.get_buffer("events[stream]") is not None
        assert sbm.is_stream_buffer("events")

    async def test_create_stream_buffer_carries_content(self, sbm):
        await sbm.create_stream_buffer("events", text="entry\n")
        assert sbm.get_buffer("events").get_text() == "entry\n"

    async def test_create_stream_buffer_twice_blocked(self, sbm):
        await sbm.create_stream_buffer("events", text="entry\n")
        result = await sbm.create_stream_buffer("events", text="entry\n")
        assert not result["ok"]

    async def test_create_stream_buffer_overwrite_rejected_by_append_only(self, sbm):
        # Overwriting a stream's content is exactly what append-only forbids --
        # the enforcement hook rejects the overwrite of an existing stream.
        await sbm.create_stream_buffer("events", text="entry\n")
        result = await sbm.create_stream_buffer("events", text="new\n", overwrite=True)
        assert not result["ok"]
        assert "append-only" in result["error"]
        assert sbm.get_buffer("events").get_text() == "entry\n"

    async def test_dropping_origin_removes_stream_status(self, sbm):
        await sbm.create_stream_buffer("events", text="entry\n")
        await sbm.drop_buffer("events")
        assert not sbm.is_stream_buffer("events")

    async def test_plain_buffer_is_not_a_stream(self, sbm):
        await sbm.create_buffer("plain", text="x")
        assert not sbm.is_stream_buffer("plain")

    async def test_doc_buffer_seeded(self, sbm):
        assert sbm.get_buffer("doc/stream_buffers") is not None


class TestAppendOnly:
    async def test_append_with_trailing_newline_allowed(self, sbm_with_stream):
        result = await sbm_with_stream.write_buffer("stream:t", "f\n")
        assert result["ok"]
        # The appended text continues the empty in-progress line.
        assert sbm_with_stream.get_buffer("stream:t").get_text() == "a\nb\nc\nd\ne\nf\n"

    async def test_empty_overwrite_clears_the_stream(self, sbm_with_stream):
        # An empty new state is the sanctioned stream clear: the guard allows
        # it and the stream ends up empty, still a stream.
        result = await sbm_with_stream.create_buffer("stream:t", text="", overwrite=True)

        assert result["ok"], result
        assert sbm_with_stream.get_buffer("stream:t").get_text() == ""

    async def test_append_after_clear_allowed(self, sbm_with_stream):
        # A cleared stream behaves like a fresh one: the next append starts
        # from the empty state.
        await sbm_with_stream.create_buffer("stream:t", text="", overwrite=True)

        result = await sbm_with_stream.write_buffer("stream:t", "f\n")

        assert result["ok"]
        assert sbm_with_stream.get_buffer("stream:t").get_text() == "f\n"

    async def test_removing_content_via_edit_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.edit_buffer("stream:t", "b\n", "")
        assert not result["ok"]
        assert "append-only" in result["error"]

    async def test_missing_trailing_newline_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.write_buffer("stream:t", "f")
        assert not result["ok"]
        assert "trailing newline" in result["error"]

    async def test_middle_insert_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.write_buffer("stream:t", "X", pos=2)
        assert not result["ok"]
        assert "append-only" in result["error"]

    async def test_completing_the_in_progress_line_allowed(self, sbm_with_stream):
        # Appending to the empty in-progress line is a pure append.
        result = await sbm_with_stream.write_buffer("stream:t", "f\n")
        assert result["ok"]

    async def test_edit_buffer_replacement_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.edit_buffer("stream:t", "c", "C")
        assert not result["ok"]
        assert "append-only" in result["error"]

    async def test_patch_buffer_modification_rejected(self, sbm_with_stream):
        patch = "--- s\n+++ s\n@@ -1,1 +1,1 @@\n-a\n+A\n"
        result = await sbm_with_stream.patch_buffer("stream:t", patch)
        assert not result["ok"]
        assert "append-only" in result["error"]

    async def test_overwrite_keeps_enforcement(self, sbm):
        # After a drop-and-recreate cycle the enforcement hook is re-registered
        # by the fresh [stream] option buffer.
        await sbm.create_stream_buffer("events", text="entry\n")
        await sbm.drop_buffer("events")
        await sbm.create_stream_buffer("events", text="new\n", overwrite=True)
        result = await sbm.edit_buffer("events", "new", "rewritten")
        assert not result["ok"]
        assert "append-only" in result["error"]


class TestAppendedLinesPublication:
    """The append-only guard publishes the exact appended lines into the update
    args before the window cuts -- AFTER_UPDATE consumers (the routing dispatch)
    must see every appended line even when the window discards old ones."""

    async def test_publication_happens_before_the_window_cut(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')

        captured = []
        buf = sbm.get_buffer("s5")

        async def capture(buffer_manager, old_buffer, new_buffer, args):
            captured.append(args.get("_stream_appended_lines"))

        buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "capture", capture)

        # The append of three lines pushes three old lines out of the window --
        # the published lines still name every appended entry, and they are the
        # tail entries of the committed buffer.
        await sbm.write_buffer("s5", "6\n7\n8\n")

        assert len(captured) == 1
        assert [entry.data for entry in captured[0]] == ["6", "7", "8", ""]
        assert [entry.data for entry in buf.lines[-5:]] == ["5", "6", "7", "8", ""]

    async def test_publication_names_lines_the_window_discarded(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')

        captured = []
        buf = sbm.get_buffer("s5")

        async def capture(buffer_manager, old_buffer, new_buffer, args):
            captured.append(args.get("_stream_appended_lines"))

        buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "capture", capture)

        await sbm.write_buffer("s5", "6\n7\n8\n9\n10\n")

        # The append exceeded the window: line 6 is already discarded from
        # storage, but the publication still names every appended line.
        assert [entry.data for entry in captured[0]] == ["6", "7", "8", "9", "10", ""]
        assert "6" not in [entry.data for entry in buf.lines]


class TestTimeBasedReading:
    async def test_absolute_range_is_inclusive_of_bounds(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=20.0, end=40.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [20.0, 30.0, 40.0]

    async def test_float_start_only(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=35.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [40.0, 50.0, 60.0]

    async def test_float_end_only(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", end=25.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [10.0, 20.0]

    async def test_start_beyond_all_entries_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=100.0)
        assert not result["ok"]
        assert "No entries at or after" in result["error"]

    async def test_end_before_all_entries_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", end=5.0)
        assert not result["ok"]
        assert "No entries at or before" in result["error"]

    async def test_negative_start_relative_to_last_entry(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=-20.0)
        assert result["ok"]
        # anchor is 60 (the in-progress line) -- -20 resolves to 40.
        assert _timestamps(result["content"]) == [40.0, 50.0, 60.0]

    async def test_negative_end_relative_to_last_entry(self, sbm_with_stream):
        # The end bound is inclusive of entries at the resolved timestamp
        # (bisect_right): end=-20 resolves to 40 and keeps the entry at 40.
        result = await sbm_with_stream.read_buffer("stream:t", end=-20.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [10.0, 20.0, 30.0, 40.0]

    async def test_both_negative_relative_range(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=-30.0, end=-10.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [30.0, 40.0, 50.0]

    async def test_negative_zero_reads_from_the_beginning(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=-0.0)
        assert result["ok"]
        assert _timestamps(result["content"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    async def test_time_based_reads_show_timestamps(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=20.0, end=30.0)
        assert result["ok"]
        assert "(20.000000)" in result["content"]

    async def test_raw_time_based_read_returns_plain_string(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=20.0, end=30.0, raw=True)
        assert isinstance(result, str)
        assert "20.000000" not in result  # raw skips the auto timestamps
        assert "b" in result

    async def test_time_based_read_on_non_stream_rejected(self, sbm_with_stream):
        await sbm_with_stream.create_buffer("regular", text="x")
        result = await sbm_with_stream.read_buffer("regular", start=10.0)
        assert not result["ok"]
        assert "has no [stream] option" in result["error"]

    async def test_time_based_read_on_missing_buffer_rejected(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("missing", start=10.0)
        assert not result["ok"]

    async def test_line_based_reading_still_works_on_streams(self, sbm_with_stream):
        result = await sbm_with_stream.read_buffer("stream:t", start=1, end=3)
        assert result["ok"]
        assert result["content"] == "b\nc\n"


class TestTimeBasedContextProtection:
    async def test_agent_context_marks_entries_seen(self, sbm_with_stream, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        buf = sbm_with_stream.get_buffer("stream:t")
        await sbm_with_stream.read_buffer("stream:t", start=20.0, end=40.0)
        # The resolved range [1:4) covers entries b, c, d.
        assert [e.agent_at is not None for e in buf.lines] == [
            False, True, True, True, False, False,
        ]

    async def test_python_caller_does_not_mark_entries(self, sbm_with_stream):
        await sbm_with_stream.read_buffer("stream:t", start=20.0, end=40.0)
        assert all(e.agent_at is None for e in sbm_with_stream.get_buffer("stream:t").lines)

    async def test_agent_context_gets_oversize_hint(self, sbm, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: True)
        await sbm.create_stream_buffer("big", text="x" * 100 + "\n")
        buf = sbm.get_buffer("big")
        buf.lines = [BufferEntry(data="x" * 100, modified_at=1.0)] * 100
        result = await sbm.read_buffer("big", start=0.0, end=100.0)
        assert not result["ok"]
        assert "exceeds" in result["error"]

    async def test_python_caller_gets_full_content_beyond_threshold(self, sbm, monkeypatch):
        monkeypatch.setattr(Runner, "returns_to_context", lambda: False)
        await sbm.create_stream_buffer("big", text="x" * 100 + "\n")
        buf = sbm.get_buffer("big")
        buf.lines = [BufferEntry(data="x" * 100, modified_at=1.0)] * 100
        result = await sbm.read_buffer("big", start=0.0, end=100.0)
        assert result["ok"]
        assert len(result["content"]) > 8000


class TestStreamWindow:
    async def test_default_window_truncates_prefix(self, sbm):
        # 1000 content lines plus the empty in-progress line; the append merges
        # into that line and adds its own, leaving 1002 -- two lines over the
        # default window of 1000, so the two oldest lines are cut.
        await sbm.create_stream_buffer("s", text="")
        buf = sbm.get_buffer("s")
        buf.lines = [
            BufferEntry(data=(f"line {i}" if i < 1000 else ""), modified_at=float(i))
            for i in range(1001)
        ]
        await sbm.write_buffer("s", "new\n")
        buf = sbm.get_buffer("s")
        assert len(buf.lines) == 1000
        assert buf.lines[0].data == "line 2"
        assert buf.lines[-2].data == "new"
        assert buf.lines[-1].data == ""

    async def test_configured_window_truncates_prefix(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')
        await sbm.write_buffer("s5", "6\n")
        buf = sbm.get_buffer("s5")
        assert len(buf.lines) == 5
        assert buf.get_text() == "3\n4\n5\n6\n"

    async def test_window_change_takes_effect_immediately(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 10}')
        await sbm.write_buffer("s5", "6\n")
        assert len(sbm.get_buffer("s5").lines) == 7
        # Shrinking the window applies to the very next write -- the hook reads
        # the option buffer on every update.
        await sbm.create_buffer("s5[stream]", text='{"window": 3}', overwrite=True)
        await sbm.write_buffer("s5", "7\n")
        buf = sbm.get_buffer("s5")
        assert len(buf.lines) == 3
        assert buf.get_text() == "6\n7\n"

    async def test_truncated_stream_still_ends_with_newline(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')
        await sbm.write_buffer("s5", "6\n")
        assert sbm.get_buffer("s5").get_text().endswith("\n")

    async def test_append_only_still_enforced_with_window(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')
        result = await sbm.edit_buffer("s5", "3", "X")
        assert not result["ok"]
        assert "append-only" in result["error"]

    async def test_time_reads_work_on_windowed_stream(self, sbm):
        await sbm.create_buffer("s5", text="1\n2\n3\n4\n5\n")
        await sbm.create_buffer("s5[stream]", text='{"window": 5}')
        await sbm.write_buffer("s5", "6\n")
        result = await sbm.read_buffer("s5", start=-10.0)
        assert result["ok"]


class TestStreamWindowValidation:
    async def test_valid_window_allowed(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text='{"window": 5}')
        assert result["ok"]

    async def test_empty_content_allowed(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text="")
        assert result["ok"]

    async def test_zero_window_rejected(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text='{"window": 0}')
        assert not result["ok"]
        assert "positive integer" in result["error"]

    async def test_negative_window_rejected(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text='{"window": -3}')
        assert not result["ok"]

    async def test_non_int_window_rejected(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text='{"window": "abc"}')
        assert not result["ok"]

    async def test_non_object_content_rejected(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text='["a", "b"]')
        assert not result["ok"]
        assert "JSON object" in result["error"]

    async def test_invalid_json_rejected(self, sbm):
        await sbm.create_buffer("origin", text="data")
        result = await sbm.create_buffer("origin[stream]", text="{not json")
        assert not result["ok"]
        assert "valid JSON" in result["error"]
