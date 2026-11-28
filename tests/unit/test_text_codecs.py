"""Unit tests for make_json_codec — pure unit tests, no BufferManager dependency."""

from __future__ import annotations

import asyncio
import sys
import unittest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.utils.text_codecs import make_json_codec


class MockLine:
    def __init__(self, data: str):
        self.data = data


class MockBuffer:
    def __init__(self, lines: list[MockLine]):
        self.lines = lines

    def get_text(self) -> str:
        """Mirror the real Buffer: lines joined by newline, the last without it."""
        return "\n".join(line.data for line in self.lines)


class TestMakeJsonCodecUnit(unittest.TestCase):
    """Unit-test make_json_codec by calling the returned hook directly with mock objects."""

    def test_valid_json_calls_inner_with_parsed_json_and_patch(self):
        calls: list = []

        def inner(buf, old_json, new_json, patch):
            calls.append((old_json, new_json, list(patch)))
            return True

        old_buf = MockBuffer([MockLine('{"a": 1}')])
        new_buf = MockBuffer([MockLine('{"b": 2}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertTrue(result)
        self.assertEqual(len(calls), 1)
        old_json, new_json, patch_list = calls[0]
        self.assertEqual(old_json, {"a": 1})
        self.assertEqual(new_json, {"b": 2})
        self.assertTrue(any(p["op"] == "add" for p in patch_list))

    def test_invalid_new_text_rejected_before_inner_called(self):
        calls: list = []

        def inner(buf, old_json, new_json, patch):
            calls.append(1)
            return True

        old_buf = MockBuffer([MockLine('{"a": 1}')])
        new_buf = MockBuffer([MockLine("not json")])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertIsInstance(result, str)
        self.assertIn("not valid JSON", result)
        self.assertEqual(calls, [])

    def test_invalid_old_text_rejected_before_inner_called(self):
        def inner(buf, old_json, new_json, patch):
            return True

        old_buf = MockBuffer([MockLine("not json")])
        new_buf = MockBuffer([MockLine('{"a": 2}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertIsInstance(result, str)
        self.assertIn("not valid JSON", result)

    def test_inner_reject_string_propagates(self):
        def inner(buf, old_json, new_json, patch):
            return "nope"

        old_buf = MockBuffer([MockLine('{"a": 1}')])
        new_buf = MockBuffer([MockLine('{"a": 2}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertEqual(result, "nope")

    def test_inner_false_rejected(self):
        def inner(buf, old_json, new_json, patch):
            return False

        old_buf = MockBuffer([MockLine('{"a": 1}')])
        new_buf = MockBuffer([MockLine('{"a": 2}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertFalse(result)

    def test_empty_patch_when_identical(self):
        def inner(buf, old_json, new_json, patch):
            return list(patch) == []

        old_buf = MockBuffer([MockLine('{"a": 1}')])
        new_buf = MockBuffer([MockLine('{"a": 1}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertTrue(result)

    def test_patch_contains_remove_and_add_operations(self):
        def inner(buf, old_json, new_json, patch):
            ops = {p["op"] for p in patch}
            return "remove" in ops and "add" in ops

        old_buf = MockBuffer([MockLine('{"a": 1, "b": 2}')])
        new_buf = MockBuffer([MockLine('{"a": 1, "c": 3}')])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 1}))

        self.assertTrue(result)

    def test_replace_preserves_unrelated_keys(self):
        """A whole-document replace keeps the keys the new text does not touch."""
        def inner(buf, old_json, new_json, patch):
            return old_json == {"prefix": True, "keep": 2} and new_json == {"prefix": True, "keep": 2, "added": 1}

        old_buf = MockBuffer([MockLine("{"), MockLine('"prefix": true,'), MockLine('"keep": 2'), MockLine("}")])
        new_buf = MockBuffer([MockLine("{"), MockLine('"prefix": true,'), MockLine('"keep": 2,'), MockLine('"added": 1'), MockLine("}")])
        hook = make_json_codec(inner)
        result = asyncio.run(hook(None, old_buf, new_buf, {"start": 0, "end": 5}))

        self.assertTrue(result)
