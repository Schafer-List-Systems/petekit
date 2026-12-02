"""Unit tests for the Croner's job config guards and the notify thread injection."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid

import pytest

from petekit.text.croner import Croner


@pytest.fixture
def croner():
    manager = Croner(name=f"test-croner-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


class TestNotifyThreadInjection:
    """The generic action machinery injects the current thread ID into a
    !notify job's action_config -- inject-when-absent, preserved on updates
    by other sessions."""

    async def test_creation_injects_the_current_thread(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        config = json.dumps({"name": "!notify", "date": "2027-06-01", "time": "18:00:00"})
        result = await croner.create_buffer("origin[event]", text=config)
        assert result["ok"]

        stored = json.loads(croner.get_buffer("origin[event]").get_text())
        assert stored["action_config"]["persistent_thread_id"] == "owner-1"

    async def test_update_preserves_the_injected_thread(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")
        await croner.create_buffer(
            "origin[event]", text=json.dumps({"name": "!notify", "date": "2027-06-01", "time": "18:00:00"})
        )

        # A different session updates the job config -- the injected thread
        # is preserved.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-2")
        await croner.write_buffer(
            "origin[event]",
            text=json.dumps({"name": "!notify", "date": "2027-07-01", "time": "18:00:00"}),
        )

        stored = json.loads(croner.get_buffer("origin[event]").get_text())
        assert stored["action_config"]["persistent_thread_id"] == "owner-1"


class TestJobGuards:
    async def test_event_without_name_rejected(self, croner):
        await croner.create_buffer("origin", text="data")

        result = await croner.create_buffer("origin[event]", text=json.dumps({"date": "2027-06-01", "time": "18:00:00"}))

        assert not result["ok"]
        assert "name is required" in result["error"]

    async def test_event_still_rejects_truly_unknown_fields(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await croner.create_buffer("origin", text="data")

        config = json.dumps({
            "name": "!notify",
            "date": "2027-06-01",
            "time": "18:00:00",
            "bogus": 1,
        })
        result = await croner.create_buffer("origin[event]", text=config)

        assert not result["ok"]
        assert "bogus" in result["error"]


class TestRearmCancelsStaleTask:
    """Editing a trigger option buffer rearms by cancelling the sleeping task --
    the stale task must not fire at its old deadline, and must not duplicate
    the job by rearming itself."""

    async def test_edited_timer_does_not_fire_at_the_stale_time(self, croner):
        # A repeating timer with a short period is edited to a long period:
        # the orphaned stale task would fire within the old period.
        fires = []

        async def count_action(buffer_name):
            fires.append("fired")
            return "fired"

        await croner.register_function(count_action)
        await croner.create_buffer("origin", text="data")
        await croner.create_buffer(
            "origin[timer]",
            text='{"name": "count_action", "timer": 0.3, "repeat": true, "kwargs": {}}',
        )
        await asyncio.sleep(0.5)
        fires.clear()

        await croner.create_buffer(
            "origin[timer]",
            text='{"name": "count_action", "timer": 10, "repeat": true, "kwargs": {}}',
            overwrite=True,
        )
        await asyncio.sleep(1.0)
        assert fires == []
