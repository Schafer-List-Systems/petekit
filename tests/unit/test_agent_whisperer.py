"""Unit tests for AgentWhisperer -- config-guarded automatic message augmentation."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.productivity.agent_whisperer import AgentWhisperer

SCOPE = "whisperer"
DOC_BUFFER = "doc:whisperer"


def _config_buffer_name(tag: str) -> str:
    return f"{SCOPE}:{tag}:config"


def _stub_message(text: str = "base text", tags: list | None = None, role: str = "user"):
    """A minimal Message double: content parts carry _json_dict like ContentPart."""
    part = SimpleNamespace(type="text", _json_dict={"text": text})
    return SimpleNamespace(tags=tags or [], role=role, content=[part], raw_dict={})


@pytest.fixture
def whisperer():
    return AgentWhisperer()


class TestConstruction:
    def test_doc_buffer_seeded(self, whisperer):
        assert whisperer.get_buffer(DOC_BUFFER) is not None

    def test_no_whisperers_registered_initially(self, whisperer):
        assert whisperer._whisperers == set()


class TestConfigGuard:
    async def test_invalid_json_rejected(self, whisperer):
        result = await whisperer.create_buffer(_config_buffer_name("t"), text="not json")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]

    async def test_missing_action_rejected(self, whisperer):
        result = await whisperer.create_buffer(_config_buffer_name("t"), text="{}")

        assert not result["ok"]
        assert "missing required field 'action'" in result["error"]

    async def test_unknown_function_action_rejected(self, whisperer):
        result = await whisperer.create_buffer(_config_buffer_name("t"), text=json.dumps({"action": "no_such_fn"}))

        assert not result["ok"]
        assert "not registered" in result["error"]

    async def test_non_list_roles_rejected(self, whisperer):
        config = json.dumps({"action": "<doc:whisperer", "filter": {"roles": "user"}})

        result = await whisperer.create_buffer(_config_buffer_name("t"), text=config)

        assert not result["ok"]
        assert "must be a list" in result["error"]

    async def test_non_int_max_chars_rejected(self, whisperer):
        config = json.dumps({"action": "<doc:whisperer", "max_chars": "many"})

        result = await whisperer.create_buffer(_config_buffer_name("t"), text=config)

        assert not result["ok"]
        assert "max_chars must be an int" in result["error"]


class TestTagLifecycle:
    async def test_config_creation_registers_tag(self, whisperer):
        config = json.dumps({"action": "<doc:whisperer"})
        tag = "memory"

        result = await whisperer.create_buffer(_config_buffer_name(tag), text=config)

        assert result["ok"]
        assert tag in whisperer._whisperers

    async def test_config_drop_unregisters_tag(self, whisperer):
        await whisperer.create_buffer(_config_buffer_name("memory"), text=json.dumps({"action": "<doc:whisperer"}))

        await whisperer.drop_buffer(_config_buffer_name("memory"))

        assert "memory" not in whisperer._whisperers

    async def test_builtin_action_registration(self, whisperer):
        async def hint(msg_dict, action_config):
            return "hint text"

        whisperer.register_built_in_action("my_hint", hint)

        hook = whisperer._built_in_actions["my_hint"]
        assert hook is hint
