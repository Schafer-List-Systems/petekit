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
        # The verification resolves custom functions at creation time --
        # an unregistered name is rejected before the config can arm.
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"action": {"name": "no_such_fn"}}))

        assert not result["ok"]
        assert "No function named 'no_such_fn'" in result["error"]

    async def test_missing_action_rejected(self, sbm):
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"unrelated": {}}))

        assert not result["ok"]
        assert "action is required" in result["error"]

    async def test_notify_without_thread_id_rejected_outside_session(self, sbm):
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"action": {"name": "!notify"}}))

        assert not result["ok"]


class TestNotifyReaction:
    async def test_notify_with_explicit_thread_accepted(self, sbm):
        await sbm.create_buffer("data", text="v1\n")
        config = json.dumps({"action": {"name": "!notify", "persistent_thread_id": "t1"}})

        result = await sbm.create_buffer("data[after_update]", text=config)

        assert result["ok"]

    async def test_notify_fires_on_origin_update(self, sbm):
        sbm.notify_agent = AsyncMock()
        await sbm.create_buffer("data", text="v1\n")
        config = json.dumps({"action": {"name": "!notify", "persistent_thread_id": "t1"}})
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
        config = json.dumps({"action": {"name": "!notify", "persistent_thread_id": "t1"}})
        await sbm.create_buffer("data[after_update]", text=config)

        # An empty write changes no content -- the notification is skipped.
        await sbm.write_buffer("data", "")

        sbm.notify_agent.assert_not_awaited()


class TestTouchReaction:
    async def test_touch_config_without_buffer_accepted(self, sbm):
        # The target buffer is optional -- it defaults to the origin, the
        # buffer the reaction hangs on.
        await sbm.create_buffer("source", text="s\n")

        result = await sbm.create_buffer("source[after_update]", text=json.dumps({"action": {"name": "!touch"}}))

        assert result["ok"], result

    async def test_touch_fires_target_hooks_without_changing_content(self, sbm):
        captured: list = []

        async def record(old_text: str, new_text: str) -> None:
            captured.append((old_text, new_text))

        await sbm.create_function("record", record)
        await sbm.create_buffer("target", text="t1\n")
        await sbm.create_buffer("target[after_update]", text=json.dumps({"action": {"name": "record"}}))
        await sbm.create_buffer("source", text="s1\n")
        await sbm.create_buffer("source[after_update]", text=json.dumps({"action": {"name": "!touch", "buffer": "target"}}))

        await sbm.edit_buffer("source", old_string="s1", new_string="s2")

        # The touch fired the target's update hooks with unchanged content.
        assert len(captured) == 1
        assert captured[0] == ("t1\n", "t1\n")
        assert sbm.get_buffer("target").get_text() == "t1\n"

    async def test_touch_list_fires_multiple_targets(self, sbm):
        captured: list = []

        async def record(buffer_name: str) -> None:
            captured.append(buffer_name)

        await sbm.create_function("record", record)
        for name in ("target_a", "target_b"):
            await sbm.create_buffer(name, text="x\n")
            await sbm.create_buffer(f"{name}[after_update]", text=json.dumps({"action": {"name": "record", "buffer_name": name}}))
        await sbm.create_buffer("source", text="s1\n")
        await sbm.create_buffer(
            "source[after_update]",
            text=json.dumps({"action": [{"name": "!touch", "buffer": "target_a"}, {"name": "!touch", "buffer": "target_b"}]}),
        )

        await sbm.edit_buffer("source", old_string="s1", new_string="s2")

        assert captured == ["target_a", "target_b"]


class TestCustomFunctionReaction:
    async def test_before_update_rejection_blocks(self, sbm):
        async def guard(old_text: str, new_text: str):
            if "bad" in new_text:
                return "no bad words"
            return None

        await sbm.create_function("guard", guard)
        await sbm.create_buffer("data", text="v1\n")
        await sbm.create_buffer("data[before_update]", text=json.dumps({"action": {"name": "guard"}}))

        result = await sbm.edit_buffer("data", old_string="v1", new_string="bad v2")

        assert not result["ok"]
        assert "no bad words" in result["error"]

    async def test_before_update_false_rejects(self, sbm):
        # The hook contract: any return that is neither None nor True is a
        # rejection -- False denies the operation with "False" as the error.
        async def guard(old_text: str, new_text: str):
            return False

        await sbm.create_function("guard", guard)
        await sbm.create_buffer("data", text="v1\n")
        await sbm.create_buffer("data[before_update]", text=json.dumps({"action": {"name": "guard"}}))

        result = await sbm.edit_buffer("data", old_string="v1", new_string="v2")

        assert not result["ok"]
        assert result["error"] == "False"

    async def test_before_update_true_allows(self, sbm):
        async def guard(old_text: str, new_text: str):
            return True

        await sbm.create_function("guard", guard)
        await sbm.create_buffer("data", text="v1\n")
        await sbm.create_buffer("data[before_update]", text=json.dumps({"action": {"name": "guard"}}))

        result = await sbm.edit_buffer("data", old_string="v1", new_string="v2")

        assert result["ok"]

    async def test_registered_function_fires_on_update(self, sbm):
        captured: list = []

        async def record(old_text: str, new_text: str) -> None:
            captured.append((old_text, new_text))

        create_result = await sbm.create_function("record", record)
        assert create_result["ok"]
        await sbm.create_buffer("data", text="v1\n")

        result = await sbm.create_buffer("data[after_update]", text=json.dumps({"action": {"name": "record"}}))
        assert result["ok"]

        await sbm.edit_buffer("data", old_string="v1", new_string="v2")

        assert len(captured) == 1
        assert "v1" in captured[0][0]
        assert "v2" in captured[0][1]

    async def test_drop_option_buffer_unregisters_reaction(self, sbm):
        captured: list = []

        async def record(old_text: str, new_text: str) -> None:
            captured.append((old_text, new_text))

        await sbm.create_function("record", record)
        await sbm.create_buffer("data", text="v1\n")
        await sbm.create_buffer("data[after_update]", text=json.dumps({"action": {"name": "record"}}))

        await sbm.drop_buffer("data[after_update]")
        await sbm.edit_buffer("data", old_string="v1", new_string="v3")

        assert captured == []
