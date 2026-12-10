"""Unit tests for Logohr: per-channel log streams with severity filtering, alerting, and terminal mirroring."""

from __future__ import annotations

import json
import logging
import shutil
import uuid

import pytest
from unittest.mock import AsyncMock

from petekit.log.logohr import Logohr, _guard_log_option, _log_config
from petekit.text.buffer_manager import HookPoint


@pytest.fixture
def logohr():
    """A real Logohr with its own instance dir, cleaned up afterwards."""
    manager = Logohr(name=f"test-logohr-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


async def set_option(logohr: Logohr, channel: str, config: dict) -> None:
    """Overwrite the channel's [log] option buffer with the given config."""
    await logohr.create_buffer(f"log/{channel}[log]", text=json.dumps(config), overwrite=True)


class TestLogBuffers:
    async def test_first_log_creates_all_three_buffers(self, logohr):
        await logohr.log("croner", "info", "started")
        assert logohr.get_buffer("log/croner") is not None
        assert logohr.get_buffer("log/croner[log]") is not None
        assert logohr.get_buffer("log/croner[stream]") is not None
        assert logohr.is_stream_buffer("log/croner")

    async def test_entry_format_is_severity_prefixed(self, logohr):
        await logohr.log("croner", "error", "started")
        assert logohr.get_buffer("log/croner").get_text() == "ERROR: started\n"

    async def test_severity_normalized_case_insensitive(self, logohr):
        await logohr.log("croner", "Error", "careful")
        assert "ERROR: careful" in logohr.get_buffer("log/croner").get_text()

    async def test_unknown_severity_raises(self, logohr):
        with pytest.raises(ValueError):
            await logohr.log("croner", "fatal", "boom")

    async def test_second_log_appends(self, logohr):
        await logohr.log("croner", "error", "first")
        await logohr.log("croner", "error", "second")
        assert logohr.get_buffer("log/croner").get_text() == "ERROR: first\nERROR: second\n"

    async def test_channels_are_independent(self, logohr):
        await logohr.log("croner", "error", "croner entry")
        await logohr.log("mailer", "error", "mailer entry")
        assert logohr.get_buffer("log/croner").get_text() == "ERROR: croner entry\n"
        assert logohr.get_buffer("log/mailer").get_text() == "ERROR: mailer entry\n"


class TestSeverityFilter:
    async def test_threshold_drops_lower_severities(self, logohr):
        await logohr.log("croner", "error", "routine")  # creates the channel
        await set_option(logohr, "croner", {"severity": "warning"})
        await logohr.log("croner", "info", "during")
        await logohr.log("croner", "warning", "careful")
        await logohr.log("croner", "error", "broken")
        assert logohr.get_buffer("log/croner").get_text() == "ERROR: routine\nWARNING: careful\nERROR: broken\n"

    async def test_default_threshold_records_errors_only(self, logohr):
        await logohr.log("croner", "debug", "detail")
        await logohr.log("croner", "error", "broken")
        assert logohr.get_buffer("log/croner").get_text() == "ERROR: broken\n"

    async def test_filter_change_applies_immediately(self, logohr):
        await logohr.log("croner", "error", "before")
        await set_option(logohr, "croner", {"severity": "critical"})
        await logohr.log("croner", "error", "during")
        assert "before" in logohr.get_buffer("log/croner").get_text()
        assert "during" not in logohr.get_buffer("log/croner").get_text()


class TestAlert:
    async def test_alert_notifies_the_causing_thread(self, logohr, monkeypatch):
        # The default target is the thread that caused the entry.
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "thread-1")
        await logohr.log("croner", "info", "routine")  # creates the channel
        await set_option(logohr, "croner", {"alert": "error"})
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "info", "more routine")
        await logohr.log("croner", "error", "broken")
        logohr.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'croner': ERROR: broken", persistent_thread_id="thread-1"
        )

    async def test_configured_thread_overrides_the_default(self, logohr, monkeypatch):
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "thread-1")
        await logohr.log("croner", "info", "routine")
        await set_option(logohr, "croner", {"alert": "error", "thread": "mail"})
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "error", "broken")
        logohr.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'croner': ERROR: broken", persistent_thread_id="mail"
        )

    async def test_no_resolvable_thread_skips_the_alert(self, logohr):
        # Outside a running session there is no thread to notify -- the alert
        # is skipped instead of raising.
        await logohr.log("croner", "info", "routine")
        await set_option(logohr, "croner", {"alert": "error"})
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "error", "broken")
        logohr.notify_agent.assert_not_awaited()

    async def test_no_alert_below_threshold(self, logohr):
        await logohr.log("croner", "info", "routine")  # creates the channel
        await set_option(logohr, "croner", {"alert": "error"})
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "warning", "careful")
        logohr.notify_agent.assert_not_awaited()

    async def test_failed_delivery_is_contained(self, logohr, monkeypatch):
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "thread-1")
        await logohr.log("croner", "info", "routine")
        await set_option(logohr, "croner", {"alert": "error", "thread": "gone"})
        logohr.notify_agent = AsyncMock(side_effect=KeyError("No runner found"))
        await logohr.log("croner", "error", "broken")
        # The KeyError from the unknown thread did not propagate.


class TestTerminalMirror:
    async def test_terminal_true_mirrors_to_stdlib_logging(self, logohr, caplog):
        await logohr.log("croner", "error", "routine")  # creates the channel
        await set_option(logohr, "croner", {"terminal": True})
        with caplog.at_level(logging.DEBUG, logger="logohr.croner"):
            await logohr.log("croner", "error", "careful")
        assert any(
            rec.levelname == "ERROR" and "careful" in rec.getMessage()
            for rec in caplog.records
        )

    async def test_terminal_false_does_not_mirror(self, logohr, caplog):
        await logohr.log("croner", "error", "setup")  # creates the channel
        await set_option(logohr, "croner", {"terminal": False})
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="logohr.croner"):
            await logohr.log("croner", "error", "quiet")
        # The mirror logger stays silent -- the dropped-alert diagnostic may
        # echo the entry, but it is not a mirror.
        assert not any(rec.name == "logohr.croner" for rec in caplog.records)


class TestAlertTargetPrecedence:
    async def test_per_call_thread_wins(self, logohr, monkeypatch):
        await logohr.log("croner", "error", "setup")  # creates the channel
        await set_option(logohr, "croner", {"alert": "error", "thread": "channel-target"})
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "executing-thread")
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "error", "msg", thread="owner-1")
        logohr.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'croner': ERROR: msg", persistent_thread_id="owner-1"
        )

    async def test_channel_thread_is_the_fallback(self, logohr, monkeypatch):
        await logohr.log("croner", "error", "setup")  # creates the channel
        await set_option(logohr, "croner", {"alert": "error", "thread": "channel-target"})
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "executing-thread")
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "error", "msg")
        logohr.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'croner': ERROR: msg", persistent_thread_id="channel-target"
        )

    async def test_executing_thread_is_the_last_fallback(self, logohr, monkeypatch):
        monkeypatch.setattr(logohr, "get_current_thread_id", lambda: "executing-thread")
        logohr.notify_agent = AsyncMock()
        await logohr.log("croner", "error", "msg")
        logohr.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'croner': ERROR: msg", persistent_thread_id="executing-thread"
        )
