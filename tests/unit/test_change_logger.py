"""Unit tests for ChangeLogger -- per-buffer change logging via [changelog] option buffers."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.text.change_logger import ChangeLogger

LOG_BUFFER = "changelog:entries"


@pytest.fixture
async def cl():
    return ChangeLogger()


@pytest.fixture
async def tracked(cl):
    """A plain buffer with a [changelog] option buffer pointing at LOG_BUFFER."""
    await cl.create_buffer("data", text="line1\n")
    config = json.dumps({"log_buffer": LOG_BUFFER})
    result = await cl.create_buffer("data[changelog]", text=config)
    assert result["ok"]
    return cl


class TestDocBuffer:
    async def test_doc_buffer_seeded(self, cl):
        assert cl.get_buffer("doc:changelog") is not None


class TestOptionGuard:
    async def test_rejects_invalid_json(self, cl):
        await cl.create_buffer("data", text="x\n")
        result = await cl.create_buffer("data[changelog]", text="not json")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]

    async def test_rejects_missing_log_buffer(self, cl):
        await cl.create_buffer("data", text="x\n")
        result = await cl.create_buffer("data[changelog]", text="{}")

        assert not result["ok"]
        assert "log_buffer" in result["error"]

    async def test_rejects_non_boolean_no_ops(self, cl):
        await cl.create_buffer("data", text="x\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "no_ops": "yes"})

        result = await cl.create_buffer("data[changelog]", text=config)

        assert not result["ok"]
        assert "no_ops must be a boolean" in result["error"]

    async def test_rejects_unknown_detail_level(self, cl):
        await cl.create_buffer("data", text="x\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "detail": "verbose"})

        result = await cl.create_buffer("data[changelog]", text=config)

        assert not result["ok"]
        assert "detail must be" in result["error"]

    async def test_valid_config_is_accepted(self, cl):
        await cl.create_buffer("data", text="x\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "no_ops": False, "detail": "brief"})

        result = await cl.create_buffer("data[changelog]", text=config)

        assert result["ok"]


class TestLogEntries:
    async def test_update_appends_brief_entry(self, tracked):
        await tracked.write_buffer("data", "line4\n")

        log = tracked.get_buffer(LOG_BUFFER)
        assert log is not None
        text = log.get_text()
        assert "data updated" in text
        assert "+1" in text

    async def test_identical_update_logs_nothing_without_no_ops(self, tracked):
        await tracked.write_buffer("data", "")

        assert tracked.get_buffer(LOG_BUFFER) is None

    async def test_no_ops_true_logs_identical_updates(self, cl):
        await cl.create_buffer("data", text="line1\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "no_ops": True})
        await cl.create_buffer("data[changelog]", text=config)

        await cl.write_buffer("data", "")

        log = cl.get_buffer(LOG_BUFFER)
        assert log is not None
        assert "+0" in log.get_text()

    async def test_opcodes_detail_appends_opcode_tokens(self, cl):
        await cl.create_buffer("data", text="line1\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "detail": "opcodes"})
        await cl.create_buffer("data[changelog]", text=config)

        await cl.write_buffer("data", "line4\n")

        text = cl.get_buffer(LOG_BUFFER).get_text()
        assert "opcodes:" in text
        assert "[insert," in text

    async def test_full_detail_appends_unified_diff(self, cl):
        await cl.create_buffer("data", text="line1\n")
        config = json.dumps({"log_buffer": LOG_BUFFER, "detail": "full"})
        await cl.create_buffer("data[changelog]", text=config)

        await cl.write_buffer("data", "line4\n")

        text = cl.get_buffer(LOG_BUFFER).get_text()
        assert "@@" in text
        assert "+line4" in text


class TestDropStopsLogging:
    async def test_dropped_changelog_stops_logging(self, tracked):
        await tracked.write_buffer("data", "line4\n")
        before = tracked.get_buffer(LOG_BUFFER).get_text()

        drop_result = await tracked.drop_buffer("data[changelog]")
        assert drop_result["ok"]

        await tracked.write_buffer("data", "line9\n")
        assert tracked.get_buffer(LOG_BUFFER).get_text() == before
