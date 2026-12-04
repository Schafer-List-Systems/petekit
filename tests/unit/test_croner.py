"""Unit tests for the Croner's job config guards and the notify thread injection."""

from __future__ import annotations

import asyncio
import datetime
import json
import shutil
import time
import uuid

import pytest
from unittest.mock import AsyncMock

from petekit.text.croner import Croner


@pytest.fixture
def croner():
    manager = Croner(name=f"test-croner-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


async def my_action() -> str:
    """A no-op custom action -- the silent stand-in for the thread-ID injection."""
    return "fired"


class TestNotifyThreadInjection:
    """The action machinery injects the current thread ID at the top level of
    the action -- inject-when-absent, preserved on updates by other sessions."""

    async def test_creation_injects_the_current_thread(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        config = json.dumps({"action": {"name": "!notify"}, "date": "2027-06-01", "time": "18:00:00"})
        result = await croner.create_buffer("origin[event]", text=config)
        assert result["ok"]

        stored = json.loads(croner.get_buffer("origin[event]").get_text())
        assert stored["action"]["persistent_thread_id"] == "owner-1"

    async def test_update_preserves_the_injected_thread(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")
        await croner.create_buffer(
            "origin[event]", text=json.dumps({"action": {"name": "!notify"}, "date": "2027-06-01", "time": "18:00:00"})
        )

        # A different session updates the job config -- the injected thread
        # is preserved.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-2")
        await croner.write_buffer(
            "origin[event]",
            text=json.dumps({"action": {"name": "!notify"}, "date": "2027-07-01", "time": "18:00:00"}),
        )

        stored = json.loads(croner.get_buffer("origin[event]").get_text())
        assert stored["action"]["persistent_thread_id"] == "owner-1"


class TestJobGuards:
    async def test_event_without_action_rejected(self, croner):
        await croner.create_buffer("origin", text="data")

        result = await croner.create_buffer("origin[event]", text=json.dumps({"date": "2027-06-01", "time": "18:00:00"}))

        assert not result["ok"]
        assert "action is required" in result["error"]

    async def test_event_still_rejects_truly_unknown_fields(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        config = json.dumps({
            "action": {"name": "!notify"},
            "date": "2027-06-01",
            "time": "18:00:00",
            "bogus": 1,
        })
        result = await croner.create_buffer("origin[event]", text=config)

        assert not result["ok"]
        assert "bogus" in result["error"]


# -------------------------------------------------------------------------------------------------------------------- #
# Matrix coverage: 4 trigger types x action kinds x lifecycle. The mechanics under test were verified in
# the source: creation runs the guard (which injects the thread ID via the action machinery), the
# after-create hook starts the task, firing passes the action's own keys to custom actions and delivers
# !notify via notify_agent, and failures land on the croner's log channel instead of being swallowed.
# -------------------------------------------------------------------------------------------------------------------- #

TRIGGERS = ["timer", "alarm", "schedule", "event"]

# The task registry attribute per trigger type -- populated on creation, cleaned on drop.
TASK_REGISTRIES = {
    "timer": "_cron_timers",
    "alarm": "_cron_alarms",
    "schedule": "_cron_schedules",
    "event": "_cron_events",
}


def _trigger_config(trigger: str, action: dict, *, near: bool) -> dict:
    """Build a valid job config for the trigger type, carrying the action(s).

    near=True arms a trigger that fires within seconds; near=False arms one
    that stays dormant for the test's lifetime.
    """
    # The action(s) live under the `action` key -- a single action dict or a
    # list of them.
    config: dict = {"action": action}

    # Add the trigger-specific fields.
    if trigger == "timer":
        config["timer"] = 2 if near else 3600
    elif trigger == "alarm":
        target = datetime.datetime.now() + datetime.timedelta(seconds=5 if near else 3600)
        config["time"] = target.strftime("%H:%M:%S")
    elif trigger == "schedule":
        if near:
            config.update(second="*", minute="*", hour="*", day="*", month="*", weekday="*")
        else:
            config.update(second="0", minute="0", hour="3", day="*", month="*", weekday="*")
    elif trigger == "event":
        target = datetime.datetime.now() + datetime.timedelta(seconds=5 if near else 3600)
        config["date"] = target.strftime("%Y-%m-%d")
        config["time"] = target.strftime("%H:%M:%S")
    return config


async def _wait_until(predicate, timeout: float = 10.0) -> bool:
    """Poll the predicate until it turns true or the timeout elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


class TestCreationMatrix:
    """Every trigger type accepts a valid config for every action kind, and the
    action machinery injects the thread ID at the top level of the action."""

    @pytest.mark.parametrize("action_kind", ["!notify", "custom", "!touch", "!drop"])
    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_valid_config_accepted_with_thread_injection(self, croner, monkeypatch, trigger, action_kind):
        # Run inside a session so the machinery resolves and injects the thread ID.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")

        # Map the action kind onto its action dict.
        action = {
            "!notify": {"name": "!notify"},
            "custom": {"name": "my_action"},
            "!touch": {"name": "!touch"},
            "!drop": {"name": "!drop"},
        }[action_kind]
        config = _trigger_config(trigger, action, near=False)

        # Custom actions must be registered -- the verification resolves them
        # at creation time.
        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        # The config is accepted and the thread ID landed at the top level of the action.
        assert result["ok"], result
        stored = json.loads(croner.get_buffer(f"origin[{trigger}]").get_text())
        assert stored["action"]["persistent_thread_id"] == "owner-1"

    @pytest.mark.parametrize(("trigger", "config_override", "expected"), [
        ("timer", {"timer": -1}, "must be a positive number"),
        ("alarm", {"time": "not-a-time"}, "invalid time format"),
        ("schedule", {"hour": "x"}, "cannot parse or resolve schedule"),
        ("event", {"date": "2020-01-01", "time": "00:00:00"}, "is in the past"),
    ])
    async def test_invalid_trigger_fields_rejected(self, croner, monkeypatch, trigger, config_override, expected):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        config = _trigger_config(trigger, {"name": "!notify"}, near=False)
        config.update(config_override)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        assert not result["ok"]
        assert expected in result["error"]

    @pytest.mark.parametrize(("trigger", "config_override", "expected"), [
        ("timer", {"timer": None}, "missing from config"),
        ("alarm", {"time": None}, "invalid time format"),
        ("event", {"date": None}, "invalid date format"),
        ("event", {"time": None}, "invalid time format"),
        ("schedule", {"hour": None}, "missing one or more required fields"),
    ])
    async def test_null_field_value_rejected_cleanly(self, croner, trigger, config_override, expected):
        # Custom actions must be registered -- the verification resolves them
        # at creation time.
        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")

        # A custom action keeps the injection silent outside a session.
        config = _trigger_config(trigger, {"name": "my_action"}, near=False)
        config.update(config_override)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        # The guard rejects the null value with an error message -- it must
        # never crash with an uncaught TypeError from the datetime parsing.
        assert not result["ok"]
        assert expected in result["error"]

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_missing_trigger_field_rejected(self, croner, monkeypatch, trigger):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        # Remove the trigger's required field entirely.
        config = _trigger_config(trigger, {"name": "!notify"}, near=False)
        required = {"timer": "timer", "alarm": "time", "schedule": "hour", "event": "date"}[trigger]
        del config[required]
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        assert not result["ok"]


class TestUnknownFields:
    """Every trigger guard carries an unknown-fields allowlist; they must accept
    the `action` field -- whose interior is the action machinery's business --
    while still rejecting genuinely unknown keys."""

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_unknown_field_rejected_but_action_field_accepted(self, croner, monkeypatch, trigger):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")

        # A custom action gets the thread ID injected inside the action dict --
        # the job-level allowlist must not reject the action over it.
        config = _trigger_config(trigger, {"name": "my_action"}, near=False)
        config["bogus"] = 1
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        assert not result["ok"]
        assert "bogus" in result["error"]

    async def test_alarm_date_field_rejected(self, croner, monkeypatch):
        # The alarm fires daily at its wall-clock time; a point-in-time fire
        # is what [event] is for. The legacy date field is rejected loudly
        # instead of being silently ignored.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")

        config = _trigger_config("alarm", {"name": "my_action"}, near=False)
        config["date"] = "2027-06-01"
        result = await croner.create_buffer("origin[alarm]", text=json.dumps(config))

        assert not result["ok"]
        assert "date" in result["error"]


class TestFiring:
    """Near-term triggers actually invoke the action: custom functions receive
    the action's own keys as arguments, and !notify reaches notify_agent
    targeted at the thread ID the machinery injected at creation."""

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_custom_action_fires_with_buffer_name(self, croner, trigger):
        # Register a recording action and arm a near-term trigger. Nothing is
        # injected implicitly -- the config passes what the function needs.
        calls: list[str] = []

        async def my_action(buffer_name: str = "") -> str:
            calls.append(buffer_name)
            return "fired"

        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")

        config = _trigger_config(trigger, {"name": "my_action", "buffer_name": "origin"}, near=True)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))
        assert result["ok"], result

        # The action fires within seconds and receives the explicitly passed buffer name.
        assert await _wait_until(lambda: bool(calls))
        assert calls[0] == "origin"

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_notify_fires_to_the_injected_thread(self, croner, monkeypatch, trigger):
        # Run inside a session and intercept the delivery.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        notify = AsyncMock()
        monkeypatch.setattr(croner, "notify_agent", notify)

        await croner.create_buffer("origin", text="data")
        config = _trigger_config(trigger, {"name": "!notify"}, near=True)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))
        assert result["ok"], result

        # The notification is delivered to the conversation injected at creation.
        assert await _wait_until(lambda: notify.await_count > 0)
        assert notify.await_args.kwargs["persistent_thread_id"] == "owner-1"


class TestErrorRouting:
    """A raising custom action is never swallowed: the failure lands on the
    croner's log channel where the alert threshold reaches the owning agent."""

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_raising_action_logs_the_failure(self, croner, monkeypatch, trigger):
        log = AsyncMock()
        monkeypatch.setattr(croner, "log", log)

        async def bad_action() -> str:
            raise RuntimeError("boom")

        await croner.register_function(bad_action)
        await croner.create_buffer("origin", text="data")

        config = _trigger_config(trigger, {"name": "bad_action"}, near=True)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))
        assert result["ok"], result

        # The exception is caught and routed to the log channel -- never dropped.
        def failure_logged() -> bool:
            return any("raised" in str(c) or "failed" in str(c) for c in log.call_args_list)

        assert await _wait_until(failure_logged)


class TestOutsideSession:
    """Outside a running session the thread ID cannot be resolved: a !notify
    config is rejected, never silently delivered to a guessed target."""

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_notify_without_session_rejected(self, croner, trigger):
        await croner.create_buffer("origin", text="data")

        config = _trigger_config(trigger, {"name": "!notify"}, near=False)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))

        assert not result["ok"]
        assert "cannot determine current thread ID" in result["error"]


class TestDropCleansUp:
    """Dropping the trigger option buffer cancels and removes its scheduled task."""

    @pytest.mark.parametrize("trigger", TRIGGERS)
    async def test_drop_removes_the_task(self, croner, trigger):
        await croner.register_function(my_action)
        await croner.create_buffer("origin", text="data")

        # A dormant far-future trigger still holds a registered task.
        config = _trigger_config(trigger, {"name": "my_action"}, near=False)
        result = await croner.create_buffer(f"origin[{trigger}]", text=json.dumps(config))
        assert result["ok"], result

        registry = getattr(croner, TASK_REGISTRIES[trigger])
        assert "origin" in registry

        drop_result = await croner.drop_buffer(f"origin[{trigger}]")
        assert drop_result["ok"], drop_result
        assert "origin" not in registry


class TestRearmCancelsStaleTask:
    """Editing a trigger option buffer rearms by cancelling the sleeping task --
    the stale task must not fire at its old deadline, and must not duplicate
    the job by rearming itself."""

    async def test_edited_timer_does_not_fire_at_the_stale_time(self, croner):
        # A repeating timer with a short period is edited to a long period:
        # the orphaned stale task would fire within the old period.
        fires = []

        async def count_action():
            fires.append("fired")
            return "fired"

        await croner.register_function(count_action)
        await croner.create_buffer("origin", text="data")
        await croner.create_buffer(
            "origin[timer]",
            text='{"action": {"name": "count_action"}, "timer": 0.3, "repeat": true}',
        )
        await asyncio.sleep(0.5)
        fires.clear()

        await croner.create_buffer(
            "origin[timer]",
            text='{"action": {"name": "count_action"}, "timer": 10, "repeat": true}',
            overwrite=True,
        )
        await asyncio.sleep(1.0)
        assert fires == []
