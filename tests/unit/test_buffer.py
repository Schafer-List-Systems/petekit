"""Unit tests for petekit.text.buffer -- Buffer, BufferEntry, and the pure helpers.

These are the data backbone of every BufferManager: alias/clone semantics,
text assembly with the in-progress-line newline rule, insertion/edition
returns-as-alias semantics, hook firing mechanics, and the read/grep views.
"""

import time

import pytest

from petekit.text.buffer import (
    Buffer,
    BufferEntry,
    HookPoint,
    _cluster_lines_to_ranges,
    _resolve_line_number,
    _resolve_line_range,
)


# --------------------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------------------


def make_buffer(text: str, base_ts: float = 1000.0) -> Buffer:
    """Build a Buffer from text with deterministic timestamps."""
    buf = Buffer(name="buf", created_at=base_ts, modified_at=base_ts)
    buf.set_text(text, modified_at=base_ts)
    return buf


@pytest.fixture
def buf() -> Buffer:
    return make_buffer("alpha\nbeta\ngamma")


# --------------------------------------------------------------------------------------------------
# Construction, alias, clone
# --------------------------------------------------------------------------------------------------


class TestBufferConstruction:
    def test_empty_buffer_has_single_empty_entry(self):
        buf = Buffer(name="b")
        assert len(buf.lines) == 1
        assert buf.lines[0].data == ""
        assert buf.empty()

    def test_empty_reports_content_correctly(self, buf):
        assert not buf.empty()
        assert len(buf) == 3

    def test_alias_shares_lines_and_hooks(self, buf):
        alias = buf.alias()
        assert alias.lines is buf.lines
        assert alias._hooks is buf._hooks

        # Mutating the alias's lines list mutates the original's list object.
        alias.lines.append(BufferEntry(data="x", modified_at=1.0))
        assert len(buf.lines) == 4

    def test_clone_is_fully_independent(self, buf):
        clone = buf.clone()
        assert clone.lines is not buf.lines
        assert clone._hooks is not buf._hooks
        assert [e.data for e in clone.lines] == [e.data for e in buf.lines]

        clone.lines[0].data = "mutated"
        assert buf.lines[0].data == "alpha"


# --------------------------------------------------------------------------------------------------
# get_text / set_text
# --------------------------------------------------------------------------------------------------


class TestGetText:
    def test_joins_lines_without_trailing_newline(self, buf):
        # The last line is the in-progress line -- no trailing newline.
        assert buf.get_text() == "alpha\nbeta\ngamma"

    def test_bounded_range_gets_trailing_newline(self, buf):
        assert buf.get_text(0, 2) == "alpha\nbeta\n"

    def test_negative_indices(self, buf):
        assert buf.get_text(-1) == "gamma"
        assert buf.get_text(-2, -1) == "beta\n"

    def test_empty_bounded_slice_returns_newline(self, buf):
        # A bounded range keeps its trailing-newline rule even when the slice is
        # empty -- only the unbounded read (end=None) returns no newline. Note
        # the get_text docstring's "empty slice returns empty string" claim only
        # holds for the unbounded case.
        assert buf.get_text(1, 1) == "\n"

    def test_end_caps_at_last_line(self, buf):
        assert buf.get_text(1, 99) == "beta\ngamma"


class TestSetText:
    def test_splits_and_preserves_trailing_empty_entry(self):
        buf = Buffer(name="b")
        buf.set_text("a\nb\n")
        assert [e.data for e in buf.lines] == ["a", "b", ""]

    def test_sets_timestamps_on_entries(self):
        buf = Buffer(name="b", modified_at=42.0)
        buf.set_text("a\nb", modified_at=43.0)
        assert buf.modified_at == 43.0
        assert all(e.modified_at == 43.0 and e.object_at == 43.0 for e in buf.lines)

    def test_defaults_to_buffer_modified_at(self):
        buf = Buffer(name="b", modified_at=42.0)
        buf.set_text("a")
        assert buf.modified_at == 42.0


# --------------------------------------------------------------------------------------------------
# inserted_buffer
# --------------------------------------------------------------------------------------------------


class TestInsertedBuffer:
    def test_append_continues_last_line(self, buf):
        # The first text line merges into the buffer's last line.
        result = buf.inserted_buffer("X\nY", pos=3)
        assert result["ok"]
        merged = result["buffer"]
        assert [e.data for e in merged.lines] == ["alpha", "beta", "gammaX", "Y"]

    def test_insert_merges_last_text_line_into_pos(self, buf):
        # The line at pos is absorbed into the tail of the inserted text --
        # the mirror image of the append rule, where the inserted text
        # continues the buffer's last line.
        result = buf.inserted_buffer("one\ntwo", pos=1)
        assert result["ok"]
        merged = result["buffer"]
        assert [e.data for e in merged.lines] == ["alpha", "one", "twobeta", "gamma"]

    def test_insert_at_zero(self, buf):
        result = buf.inserted_buffer("head", pos=0)
        assert result["ok"]
        assert [e.data for e in result["buffer"].lines] == ["headalpha", "beta", "gamma"]

    def test_empty_write_changes_no_content(self, buf):
        # An empty write replaces the target line with itself -- only timestamps move.
        before = [e.data for e in buf.lines]
        modified_before = buf.modified_at
        result = buf.inserted_buffer("", pos=3)
        assert result["ok"]
        merged = result["buffer"]
        assert [e.data for e in merged.lines] == before
        assert merged.modified_at > modified_before

    def test_out_of_range_position_rejected(self, buf):
        result = buf.inserted_buffer("x", pos=4)
        assert result == {"ok": False, "error": "Position 4 is out of range (0–3)."}

    def test_negative_position_rejected(self, buf):
        result = buf.inserted_buffer("x", pos=-1)
        assert not result["ok"]

    def test_result_shares_hooks_dict(self, buf):
        buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "marker", lambda *a: None)
        result = buf.inserted_buffer("x", pos=3)
        assert result["buffer"]._hooks is buf._hooks

    def test_original_untouched_until_caller_commits(self, buf):
        # inserted_buffer returns an alias; the original keeps its lines.
        buf.inserted_buffer("X", pos=3)
        assert [e.data for e in buf.lines] == ["alpha", "beta", "gamma"]


# --------------------------------------------------------------------------------------------------
# edited_buffer
# --------------------------------------------------------------------------------------------------


class TestEditedBuffer:
    def test_empty_old_string_rejected(self, buf):
        assert not buf.edited_buffer("", "x")["ok"]

    def test_no_match_reports_error(self, buf):
        result = buf.edited_buffer("zzz", "x")
        assert not result["ok"]
        assert "not found" in result["error"]

    def test_single_replacement(self, buf):
        result = buf.edited_buffer("beta", "BETA")
        assert result["ok"]
        assert result["count"] == 1
        assert result["buffer"].get_text() == "alpha\nBETA\ngamma"

    def test_multiple_matches_require_replace_all(self, buf):
        buf.set_text("same\nsame\nsame")
        result = buf.edited_buffer("same", "other")
        assert not result["ok"]
        assert "replace_all" in result["error"]
        assert "3 total" in result["error"]

    def test_replace_all_replaces_every_occurrence(self, buf):
        buf.set_text("same\nsame\nsame")
        result = buf.edited_buffer("same", "other", replace_all=True)
        assert result["ok"]
        assert result["count"] == 3
        assert result["buffer"].get_text() == "other\nother\nother"

    def test_range_limits_the_search(self, buf):
        # 'beta' occurs only inside [1:3) here -- the range excludes it from [0:2).
        buf.set_text("beta\nmid\nbeta")
        result = buf.edited_buffer("beta", "x", start=1, end=3)
        assert result["ok"]
        assert result["buffer"].get_text() == "beta\nmid\nx"

    def test_empty_range_rejected(self, buf):
        result = buf.edited_buffer("alpha", "x", start=1, end=1)
        assert not result["ok"]
        assert "empty" in result["error"]

    def test_multiline_replacement(self, buf):
        result = buf.edited_buffer("beta\ngamma", "BETA")
        assert result["ok"]
        assert result["buffer"].get_text() == "alpha\nBETA"

    def test_untouched_lines_keep_their_timestamps(self, buf):
        # Give each line a distinct timestamp, then replace only the middle line.
        ts = [1001.0, 1002.0, 1003.0]
        buf.lines = [
            BufferEntry(data="alpha", modified_at=ts[0]),
            BufferEntry(data="beta", modified_at=ts[1]),
            BufferEntry(data="gamma", modified_at=ts[2]),
        ]
        before = time.time()
        result = buf.edited_buffer("beta", "BETA")
        assert result["ok"]
        entries = result["buffer"].lines

        # Replaced line gets the current time; untouched neighbors keep theirs.
        assert entries[0].modified_at == ts[0]
        assert entries[1].modified_at >= before
        assert entries[2].modified_at == ts[2]

    def test_original_untouched_until_caller_commits(self, buf):
        buf.edited_buffer("beta", "BETA")
        assert buf.get_text() == "alpha\nbeta\ngamma"


# --------------------------------------------------------------------------------------------------
# patched_buffer
# --------------------------------------------------------------------------------------------------


class TestPatchedBuffer:
    def test_applies_unified_diff(self, buf):
        patch = (
            "--- buf\n+++ buf\n"
            "@@ -1,3 +1,3 @@\n"
            " alpha\n"
            "-beta\n"
            "+BETA\n"
            " gamma\n"
        )
        result = buf.patched_buffer(patch)
        assert result["ok"]
        assert result["buffer"].get_text() == "alpha\nBETA\ngamma"

    def test_malformed_patch_rejected(self, buf):
        result = buf.patched_buffer("this is not a patch")
        assert not result["ok"]

    def test_context_mismatch_applies_with_fuzzy_matching(self, buf):
        # paatch applies hunks even when the context line matches nowhere --
        # only a structurally invalid patch is rejected.
        patch = (
            "--- buf\n+++ buf\n"
            "@@ -1,3 +1,3 @@\n"
            " wrong-context\n"
            "-beta\n"
            "+BETA\n"
            " gamma\n"
        )
        result = buf.patched_buffer(patch)
        assert result["ok"]
        assert result["buffer"].get_text() == "alpha\nBETA\ngamma"


# --------------------------------------------------------------------------------------------------
# Hook registration and firing
# --------------------------------------------------------------------------------------------------


class TestHookRegistration:
    def test_duplicate_name_rejected(self, buf):
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *a: None)
        result = buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *a: None)
        assert not result["ok"]
        assert "already registered" in result["error"]

    def test_overwrite_existing_replaces(self, buf):
        calls = []
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *a: calls.append("first"))
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *a: calls.append("second"), overwrite_existing=True)
        assert len(buf._hooks[HookPoint.BEFORE_DROP_BUFFER]) == 1

    def test_unregister_unknown_hook_rejected(self, buf):
        result = buf.unregister_hook(HookPoint.BEFORE_DROP_BUFFER, "missing")
        assert not result["ok"]

    def test_unregister_removes_hook(self, buf):
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "h", lambda *a: None)
        result = buf.unregister_hook(HookPoint.BEFORE_DROP_BUFFER, "h")
        assert result["ok"] and result["removed"] == "h"
        assert buf._hooks[HookPoint.BEFORE_DROP_BUFFER] == {}


class TestHookFiring:
    @pytest.mark.asyncio
    async def test_pre_op_hooks_run_all_and_join_rejections(self, buf):
        # Every hook fires even after a rejection -- silencing later validators
        # would lose the reports the two-pass restoration depends on.
        fired = []

        async def rejecting(bm, buffer, args):
            fired.append("rejecting")
            return "no way"

        def allowing(bm, buffer, args):
            fired.append("allowing")
            return True

        def also_rejecting(bm, buffer, args):
            fired.append("also_rejecting")
            return "still no"

        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "rejecting", rejecting)
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "allowing", allowing)
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "also_rejecting", also_rejecting)

        result = await buf._fire_hooks(None, None, HookPoint.BEFORE_DROP_BUFFER, {})
        assert result == "no way\n\nstill no"
        assert fired == ["rejecting", "allowing", "also_rejecting"]

    @pytest.mark.asyncio
    async def test_pre_op_hooks_pass_true_and_none(self, buf):
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "true", lambda *a: True)
        buf.register_hook(HookPoint.BEFORE_DROP_BUFFER, "none", lambda *a: None)
        assert await buf._fire_hooks(None, None, HookPoint.BEFORE_DROP_BUFFER, {}) is True

    @pytest.mark.asyncio
    async def test_post_op_hooks_fire_all_and_swallow_exceptions(self, buf):
        fired = []

        def boom(bm, buffer, args):
            fired.append("boom")
            raise RuntimeError("hook exploded")

        def after_boom(bm, buffer, args):
            fired.append("after_boom")

        buf.register_hook(HookPoint.AFTER_DROP_BUFFER, "boom", boom)
        buf.register_hook(HookPoint.AFTER_DROP_BUFFER, "after_boom", after_boom)

        # The exception is logged, not raised -- the remaining hook still fires.
        assert await buf._fire_hooks(None, None, HookPoint.AFTER_DROP_BUFFER, {}) is True
        assert fired == ["boom", "after_boom"]

    @pytest.mark.asyncio
    async def test_hook_arg_shapes(self, buf):
        # Create/drop hooks receive (bm, buffer, args); update hooks receive (bm, old, new, args).
        received = {}

        buf.register_hook(HookPoint.BEFORE_CREATE_BUFFER, "create", lambda bm, b, a: received.setdefault("create", (bm, b, a)))
        buf.register_hook(HookPoint.BEFORE_UPDATE_BUFFER, "update", lambda bm, old, new, a: received.setdefault("update", (bm, old, new, a)))

        new_buf = buf.alias()
        await buf._fire_hooks("the-bm", None, HookPoint.BEFORE_CREATE_BUFFER, {"x": 1})
        await buf._fire_hooks("the-bm", new_buf, HookPoint.BEFORE_UPDATE_BUFFER, {"x": 2})

        assert received["create"][0] == "the-bm"
        assert received["create"][1] is buf
        assert received["create"][2] == {"x": 1}
        assert received["update"][1] is buf
        assert received["update"][2] is new_buf
        assert received["update"][3] == {"x": 2}

    @pytest.mark.asyncio
    async def test_update_hook_with_three_args_is_wrapped(self, buf):
        # A 3-arg update hook receives (bm, new_buffer, args) -- the old buffer is discarded.
        received = {}
        buf.register_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "three_arg",
            lambda bm, new, args: received.update(new=new),
        )
        new_buf = buf.alias()
        await buf._fire_hooks(None, new_buf, HookPoint.BEFORE_UPDATE_BUFFER, {})
        assert received["new"] is new_buf

    @pytest.mark.asyncio
    async def test_no_hooks_returns_true(self, buf):
        assert await buf._fire_hooks(None, None, HookPoint.BEFORE_DROP_BUFFER, {}) is True


# --------------------------------------------------------------------------------------------------
# read / grep
# --------------------------------------------------------------------------------------------------


class TestRead:
    def test_default_format_has_line_numbers(self, buf):
        result = buf.read()
        assert result.kind == "content"
        assert result.content == "0: alpha\n1: beta\n2: gamma"
        assert result.line_count == 3

    def test_line_numbers_off(self, buf):
        result = buf.read(show_line_numbers=False)
        assert result.content == "alpha\nbeta\ngamma"

    def test_timestamps_prefix(self, buf):
        result = buf.read(0, 1, show_timestamps=True, show_line_numbers=False)
        assert result.content == "(1000.000000) alpha\n"

    def test_bounded_range_appends_newline(self, buf):
        result = buf.read(0, 2)
        assert result.content == "0: alpha\n1: beta\n"

    def test_start_at_or_beyond_length_is_error(self, buf):
        result = buf.read(start=3)
        assert result.kind == "error"
        assert "beyond buffer length" in result.error

    def test_invalid_range_is_error(self, buf):
        result = buf.read(start=2, end=1)
        assert result.kind == "error"


class TestGrep:
    def test_matches_reported_with_indices(self, buf):
        result = buf.grep("a")
        assert result.ok
        assert result.matches == [0, 1, 2]  # alpha, beta, gamma all contain an 'a'
        assert result.count == 3

    def test_range_limits_matching(self, buf):
        result = buf.grep("a", start=2)
        assert result.ok
        assert result.matches == [2]

    def test_invalid_regex_rejected(self, buf):
        result = buf.grep("[unclosed")
        assert not result.ok
        assert "Invalid regex" in result.error

    def test_trailing_newline_is_matchable_on_non_last_lines(self, buf):
        # A pattern ending in \n matches non-last lines (newline appended) but not the last line.
        result = buf.grep("a\n")
        assert result.ok
        assert result.matches == [0, 1]

    def test_no_match_returns_empty(self, buf):
        result = buf.grep("zzz")
        assert result.ok and result.matches == [] and result.count == 0


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


class TestResolveLineNumber:
    def test_end_string_resolves_to_total(self):
        assert _resolve_line_number(3, "end") == 3

    def test_none_resolves_to_total(self):
        assert _resolve_line_number(3, None) == 3

    def test_numeric_string_coerced(self):
        assert _resolve_line_number(3, "1") == 1

    def test_negative_index_relative_to_end(self):
        assert _resolve_line_number(3, -1) == 2

    def test_non_numeric_string_rejected(self):
        result = _resolve_line_number(3, "abc")
        assert isinstance(result, dict) and not result["ok"]

    def test_out_of_range_rejected(self):
        result = _resolve_line_number(3, 4)
        assert isinstance(result, dict) and not result["ok"]
        result = _resolve_line_number(3, -4)
        assert isinstance(result, dict) and not result["ok"]


class TestResolveLineRange:
    def test_returns_absolute_tuple(self):
        assert _resolve_line_range(5, 1, 3) == (1, 3)

    def test_start_after_end_rejected(self):
        result = _resolve_line_range(5, 3, 1)
        assert isinstance(result, dict) and not result["ok"]


class TestClusterLinesToRanges:
    def test_fewer_lines_than_clusters_keeps_singletons(self):
        result = _cluster_lines_to_ranges([3, 7], 5)
        assert result == [
            {"start": 3, "end": 3, "match_count": 1},
            {"start": 7, "end": 7, "match_count": 1},
        ]

    def test_merges_smallest_gap_first(self):
        # Line lengths make the gap between lines 2 and 3 empty (adjacent) and the
        # gap between lines 0 and 2 heavy -- the adjacent pair merges first.
        lines = [BufferEntry(data="x", modified_at=0.0) for _ in range(4)]
        lines[1] = BufferEntry(data="123456789", modified_at=0.0)
        result = _cluster_lines_to_ranges([0, 2, 3], 2, lines)
        assert result == [
            {"start": 0, "end": 0, "match_count": 1},
            {"start": 2, "end": 3, "match_count": 2},
        ]

    def test_without_buffer_weights_all_gaps_are_zero(self):
        # Without buffer weights the leftmost neighboring pair merges first.
        # match_count counts the merged matches -- lines 0 and 2 -- not the
        # spanned range, which includes the unmatched line 1.
        result = _cluster_lines_to_ranges([0, 2, 3], 2)
        assert result == [
            {"start": 0, "end": 2, "match_count": 2},
            {"start": 3, "end": 3, "match_count": 1},
        ]
