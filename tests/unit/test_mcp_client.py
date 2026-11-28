"""Unit tests for MCPClient -- config guardrails for MCP server connections."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.function.mcp_client import MCPClient

DOC_BUFFER = "doc:mcp_client"


def _config_buffer(name: str) -> str:
    return f"mcp:{name}:config"


@pytest.fixture
def client():
    return MCPClient()


class TestConstruction:
    def test_doc_buffer_seeded(self, client):
        assert client.get_buffer(DOC_BUFFER) is not None

    def test_no_connections_initially(self, client):
        assert client._connections == {}


class TestConfigGuard:
    async def test_invalid_json_rejected(self, client):
        result = await client.create_buffer(_config_buffer("srv"), text="{broken")

        assert not result["ok"]
        assert "config" in result["error"].lower()

    async def test_url_and_command_rejected_together(self, client):
        config = json.dumps({
            "url": "http://localhost:9000",
            "command": "server.sh",
            "args": [],
            "active": False,
        })

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert not result["ok"]
        assert "not both" in result["error"]

    async def test_neither_url_nor_command_rejected(self, client):
        result = await client.create_buffer(_config_buffer("srv"), text=json.dumps({"active": False}))

        assert not result["ok"]
        assert "either 'url' or 'command'" in result["error"]

    async def test_empty_url_rejected(self, client):
        config = json.dumps({"url": "   ", "active": False})

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert not result["ok"]
        assert "non-empty 'url'" in result["error"]

    async def test_command_without_args_rejected(self, client):
        config = json.dumps({"command": "server.sh", "active": False})

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert not result["ok"]
        assert "'args' list" in result["error"]

    async def test_non_string_args_rejected(self, client):
        config = json.dumps({"command": "server.sh", "args": [1, 2], "active": False})

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert not result["ok"]
        assert "list of strings" in result["error"]

    async def test_missing_active_rejected(self, client):
        config = json.dumps({"url": "http://localhost:9000"})

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert not result["ok"]
        assert "boolean 'active'" in result["error"]


class TestConfigAccepted:
    async def test_inactive_url_config_accepted(self, client):
        config = json.dumps({"url": "http://localhost:9000", "active": False})

        result = await client.create_buffer(_config_buffer("srv"), text=config)

        assert result["ok"]
        assert client.get_buffer(_config_buffer("srv")) is not None
        # Inactive configs never connect.
        assert client._connections == {}

    async def test_inactive_command_config_accepted(self, client):
        config = json.dumps({"command": "server.sh", "args": ["--port", "9000"], "active": False})

        result = await client.create_buffer(_config_buffer("stdio"), text=config)

        assert result["ok"]
        assert client._connections == {}
