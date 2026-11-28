"""Unit tests for SmartBufferManager -- buffer hooks via [before/after_*] option buffers."""

from __future__ import annotations

import json
import sys
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.text.smart_buffer_manager import SmartBufferManager

DOC_BUFFER = "doc:buffer_hooks"


@pytest.fixture
def sbm():
    return SmartBufferManager()


class TestConstruction:
    def test_doc_buffer_seeded(self, sbm):
        assert sbm.get_buffer(DOC_BUFFER) is not None


class TestGuard:
    async def test_malformed_json_rejected(self, sbm):
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text="{broken")

        assert not result["ok"]
        assert "malformed JSON" in result["error"]

    async def test_unregistered_function_rejected(self, sbm):
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"no_such_fn": {}}))

        assert not result["ok"]
        assert "not registered" in result["error"]

    async def test_notify_without_thread_id_rejected_outside_session(self, sbm):
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"!notify": {}}))

        assert not result["ok"]


class TestNotifyReaction:
    async def test_notify_with_explicit_thread_accepted(self, sbm):
        await sbm.create_buffer("data", text="v1\n")
        config = json.dumps({"!notify": {"persistent_thread_id": "t1"}})

        result = await sbm.create_buffer("data[after_update]", text=config)

        assert result["ok"]

    async def test_notify_fires_on_origin_update(self, sbm):
        sbm.notify_agent = AsyncMock()
        await sbm.create_buffer("data", text="v1\n")
        config = json.dumps({"!notify": {"persistent_thread_id": "t1"}})
        await sbm.create_buffer("data[after_update]", text=config)

        await sbm.edit_buffer("data", old_string="v1", new_string="v2")

        sbm.notify_agent.assert_awaited_once()
        prompt = sbm.notify_agent.await_args.kwargs.get(
            "persistent_thread_id", sbm.notify_agent.await_args.args
        )
        assert prompt is not None

    async def test_notify_skips_unchanged_content(self, sbm):
        sbm.notify_agent = AsyncMock()
        await sbm.create_buffer("data", text="v1\n")
        config = json.dumps({"!notify": {"persistent_thread_id": "t1"}})
        await sbm.create_buffer("data[after_update]", text=config)

        # An empty write changes no content -- the notification is skipped.
        await sbm.write_buffer("data", "")

        sbm.notify_agent.assert_not_awaited()


class TestTouchReaction:
    async def test_touch_config_without_buffer_rejected(self, sbm):
        await sbm.create_buffer("source", text="s\n")

        result = await sbm.create_buffer("source[after_update]", text=json.dumps({"!touch": {}}))

        assert not result["ok"]
        assert "'buffer'" in result["error"]

    async def test_touch_fires_target_hooks_without_changing_content(self, sbm):
        captured: list = []

        async def record(bm, old_text: str, new_text: str, args: dict) -> None:
            captured.append((old_text, new_text))

        await sbm.create_function("record", record)
        await sbm.create_buffer("target", text="t1\n")
        await sbm.create_buffer("target[after_update]", text=json.dumps({"record": {}}))
        await sbm.create_buffer("source", text="s1\n")
        await sbm.create_buffer("source[after_update]", text=json.dumps({"!touch": {"buffer": "target"}}))

        await sbm.edit_buffer("source", old_string="s1", new_string="s2")

        # The touch fired the target's update hooks with unchanged content.
        assert len(captured) == 1
        assert captured[0] == ("t1\n", "t1\n")
        assert sbm.get_buffer("target").get_text() == "t1\n"


class TestCustomFunctionReaction:
    async def test_registered_function_fires_on_update(self, sbm):
        captured: list = []

        async def record(bm, old_text: str, new_text: str, args: dict) -> None:
            captured.append((old_text, new_text))

        create_result = await sbm.create_function("record", record)
        assert create_result["ok"]
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"record": {}}))
        assert result["ok"]

        await sbm.edit_buffer("data", old_string="v1", new_string="v2")

        assert len(captured) == 1
        assert "v1" in captured[0][0]
        assert "v2" in captured[0][1]

    async def test_drop_option_buffer_unregisters_reaction(self, sbm):
        captured: list = []

        async def record(bm, old_text: str, new_text: str, args: dict) -> None:
            captured.append((old_text, new_text))

        await sbm.create_function("record", record)
        await sbm.create_buffer("data", text="v1\n")
        await sbm.create_buffer("data[after_update]", text=json.dumps({"record": {}}))

        await sbm.drop_buffer("data[after_update]")
        await sbm.edit_buffer("data", old_string="v1", new_string="v3")

        assert captured == []
