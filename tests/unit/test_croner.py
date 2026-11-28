"""Unit tests for the Croner's job ownership capture."""

from __future__ import annotations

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


async def create_alarm(croner: Croner, time: str = "08:00:00") -> dict:
    """Create the origin buffer and an [alarm] job option on it."""
    await croner.create_buffer("origin", text="data")
    return await croner.create_buffer(
        "origin[alarm]", text=json.dumps({"time": time, "action": "!touch"})
    )


class TestJobOwnership:
    async def test_creation_captures_the_owner(self, croner, monkeypatch):
        # The writer's session is captured at creation -- agents cannot
        # determine their own thread id.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        result = await create_alarm(croner)
        assert result["ok"]
        config = json.loads(croner.get_buffer("origin[alarm]").get_text())
        assert config["thread"] == "owner-1"

    async def test_update_preserves_the_owner(self, croner, monkeypatch):
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-1")
        await create_alarm(croner)

        # A different session updates the job config without the thread key --
        # the original owner is preserved.
        monkeypatch.setattr(croner, "get_current_thread_id", lambda: "owner-2")
        await croner.write_buffer(
            "origin[alarm]", text=json.dumps({"time": "09:00:00", "action": "!touch"})
        )

        config = json.loads(croner.get_buffer("origin[alarm]").get_text())
        assert config["thread"] == "owner-1"

    async def test_no_session_leaves_the_owner_absent(self, croner):
        # Outside a running session there is no owner -- the capture stays
        # absent instead of failing the creation.
        result = await create_alarm(croner)
        assert result["ok"]
        config = json.loads(croner.get_buffer("origin[alarm]").get_text())
        assert "thread" not in config
