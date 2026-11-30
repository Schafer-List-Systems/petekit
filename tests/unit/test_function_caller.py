"""Unit tests for FunctionCaller: invocation results, exception logging, and alerting."""

from __future__ import annotations

import shutil
import uuid

import pytest
from unittest.mock import AsyncMock

from petekit.function.function_caller import FunctionCaller


@pytest.fixture
def fc():
    """A real FunctionCaller with its own instance dir, cleaned up afterwards."""
    manager = FunctionCaller(name=f"test-fc-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


async def register_raising(fc: FunctionCaller, name: str = "boom") -> None:
    async def raiser():
        raise ValueError("kaboom")

    # register_function keys the callable by its own name -- rename it to the
    # requested registration name.
    raiser.__name__ = name
    await fc.register_function(raiser)


class TestCallFunction:
    async def test_result_returned(self, fc):
        async def double(x):
            return x * 2

        await fc.register_function(double)
        result = await fc.call_function("double", {"x": 21})
        assert result == {"ok": True, "result": 42}

    async def test_async_function_is_awaited(self, fc):
        async def slow():
            return "done"

        await fc.register_function(slow)
        result = await fc.call_function("slow")
        assert result["ok"] and result["result"] == "done"

    async def test_unknown_function_returns_error(self, fc):
        result = await fc.call_function("missing")
        assert not result["ok"]
        assert "No function named" in result["error"]

    async def test_unknown_argument_rejected(self, fc):
        async def fn(x):
            return x

        await fc.register_function(fn)
        result = await fc.call_function("fn", {"y": 1})
        assert not result["ok"]
        assert "Unknown argument 'y'" in result["error"]

    async def test_missing_required_argument_rejected(self, fc):
        async def fn(x):
            return x

        await fc.register_function(fn)
        result = await fc.call_function("fn")
        assert not result["ok"]
        assert "Missing required argument 'x'" in result["error"]


class TestExceptionLogging:
    async def test_exception_is_logged_and_returned(self, fc, monkeypatch):
        # The alert default notifies the thread that caused the entry.
        monkeypatch.setattr(fc, "get_current_thread_id", lambda: "thread-1")
        await register_raising(fc, "boom")
        fc.notify_agent = AsyncMock()

        result = await fc.call_function("boom")

        # The exception is returned as a structured error, not propagated.
        assert not result["ok"]
        assert "ValueError: kaboom" in result["error"]
        # The log channel recorded the failure at error severity.
        log_text = fc.get_buffer("log/function_caller").get_text()
        assert "ERROR: Function 'boom' raised ValueError: kaboom" in log_text
        # The alert notified the causing agent in its own thread.
        fc.notify_agent.assert_awaited_once_with(
            "Log alert on channel 'function_caller': ERROR: Function 'boom' raised ValueError: kaboom",
            persistent_thread_id="thread-1",
        )

    async def test_exception_log_entry_is_single_line(self, fc):
        async def messy():
            raise ValueError("line1\nline2")

        await fc.register_function(messy)
        await fc.call_function("messy")
        log_text = fc.get_buffer("log/function_caller").get_text()
        # Newlines in the exception message are collapsed -- the stream stays
        # one entry per line.
        assert "line1 line2" in log_text
        assert "\nline" not in log_text

    async def test_successful_calls_are_not_recorded_at_error_severity(self, fc):
        async def fine():
            return "ok"

        await fc.register_function(fine)
        await fc.call_function("fine")
        # The info-level entry is dropped by the default severity filter --
        # the log channel records failures only.
        assert "ERROR" not in fc.get_buffer("log/function_caller").get_text()

    async def test_exception_does_not_propagate(self, fc):
        async def raiser():
            raise RuntimeError("crash")

        await fc.register_function(raiser)
        result = await fc.call_function("raiser")
        assert not result["ok"]
