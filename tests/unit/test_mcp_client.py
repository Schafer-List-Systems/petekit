"""Unit tests for MCPClient -- headers support, connection teardown, and config guardrails."""

from __future__ import annotations

import json
from unittest import mock

import pytest

import petekit.function.mcp_client as mcp_module
from petekit.function import MCPClient
from petekit.function.mcp_client import (
    _close_mcp_client,
    _config_buffer_name,
    _ConnectionContext,
)


@pytest.fixture
async def client():
    instance = MCPClient(persistent=False)
    yield instance
    instance._watchdog.stop()


async def _set_config(instance: MCPClient, name: str, config: dict) -> dict:
    """Create or overwrite a config buffer with the given JSON dict."""
    return await instance.create_buffer(
        _config_buffer_name(name),
        text=json.dumps(config, indent=2),
        overwrite=True,
    )


class TestConfigValidation:
    async def test_valid_url_config_accepted(self, client):
        result = await _set_config(client, "srv", {"url": "http://localhost:3000", "active": False})
        assert result["ok"], result.get("error")

    async def test_valid_headers_accepted(self, client):
        config = {
            "url": "http://localhost:3000",
            "headers": {"Authorization": "Bearer tok", "X-Custom": "v"},
            "active": False,
        }
        result = await _set_config(client, "srv", config)
        assert result["ok"], result.get("error")

    async def test_empty_headers_object_accepted(self, client):
        config = {"url": "http://localhost:3000", "headers": {}, "active": False}
        result = await _set_config(client, "srv", config)
        assert result["ok"], result.get("error")

    async def test_headers_not_object_rejected(self, client):
        config = {"url": "http://localhost:3000", "headers": "Bearer tok", "active": False}
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert "headers" in result["error"]

    async def test_headers_non_string_values_rejected(self, client):
        config = {"url": "http://localhost:3000", "headers": {"X-Count": 5}, "active": False}
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert "headers" in result["error"]

    async def test_headers_with_command_rejected(self, client):
        config = {
            "command": "python",
            "args": ["-m", "server"],
            "headers": {"Authorization": "Bearer tok"},
            "active": False,
        }
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert result["error"] == "config 'headers' is only valid with 'url'"

    async def test_verify_ssl_non_boolean_rejected(self, client):
        config = {"url": "https://localhost:3000", "verify_ssl": "no", "active": False}
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert "verify_ssl" in result["error"]
        assert "boolean" in result["error"]

    async def test_mode_legacy_accepted(self, client):
        config = {"url": "https://localhost:3000", "mode": "legacy", "active": False}
        result = await _set_config(client, "srv", config)
        assert result["ok"]

    async def test_mode_unknown_rejected(self, client):
        config = {"url": "https://localhost:3000", "mode": "bogus", "active": False}
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert "mode" in result["error"]

    async def test_verify_ssl_with_command_rejected(self, client):
        config = {
            "command": "python",
            "args": ["-m", "server"],
            "verify_ssl": False,
            "active": False,
        }
        result = await _set_config(client, "srv", config)
        assert not result["ok"]
        assert result["error"] == "config 'verify_ssl' is only valid with 'url'"

    async def test_verify_ssl_false_accepted(self, client):
        config = {"url": "https://localhost:3000", "verify_ssl": False, "active": False}
        result = await _set_config(client, "srv", config)
        assert result["ok"], result.get("error")


class TestReconnectOnHeadersChange:
    async def test_headers_change_triggers_reconnect(self, client, monkeypatch):
        """Rewriting only the headers on an active connection closes and reopens it."""
        opened: list[dict] = []
        closed: list[str] = []

        async def fake_open(mcp_client, name, config):
            opened.append(dict(config))
            # Store a minimal fake context so close paths have something to pop.
            mcp_client._connections[name] = _ConnectionContext(
                client=mock.Mock(),
                session=mock.Mock(),
            )

        async def fake_close(mcp_client, name):
            closed.append(name)
            mcp_client._connections.pop(name, None)

        monkeypatch.setattr(mcp_module, "_open_mcp_client", fake_open)
        monkeypatch.setattr(mcp_module, "_close_mcp_client", fake_close)

        result = await _set_config(client, "srv", {
            "url": "http://localhost:3000",
            "active": True,
        })
        assert result["ok"], result.get("error")
        assert len(opened) == 1

        # Rewrite the same config with different headers — must reconnect.
        result = await _set_config(client, "srv", {
            "url": "http://localhost:3000",
            "headers": {"Authorization": "Bearer new-token"},
            "active": True,
        })
        assert result["ok"], result.get("error")
        assert closed == ["srv"]
        assert len(opened) == 2
        assert opened[1]["headers"] == {"Authorization": "Bearer new-token"}

    async def test_same_headers_do_not_reconnect(self, client, monkeypatch):
        """Rewriting a config with identical content must not reopen the connection."""
        calls: list[str] = []

        async def fake_open(mcp_client, name, config):
            calls.append("open")
            mcp_client._connections[name] = _ConnectionContext(
                client=mock.Mock(),
                session=mock.Mock(),
            )

        async def fake_close(mcp_client, name):
            calls.append("close")
            mcp_client._connections.pop(name, None)

        monkeypatch.setattr(mcp_module, "_open_mcp_client", fake_open)
        monkeypatch.setattr(mcp_module, "_close_mcp_client", fake_close)

        config = {
            "url": "http://localhost:3000",
            "headers": {"Authorization": "Bearer tok"},
            "active": True,
        }
        result = await _set_config(client, "srv", config)
        assert result["ok"], result.get("error")
        result = await _set_config(client, "srv", dict(config))
        assert result["ok"], result.get("error")
        assert calls == ["open"]


class TestReconnectOnVerifySslChange:
    async def test_verify_ssl_change_triggers_reconnect(self, client, monkeypatch):
        """Rewriting only verify_ssl on an active connection closes and reopens it."""
        calls: list[str] = []

        async def fake_open(mcp_client, name, config):
            calls.append(f"open:{config.get('verify_ssl', True)}")
            mcp_client._connections[name] = _ConnectionContext(
                client=mock.Mock(),
                session=mock.Mock(),
            )

        async def fake_close(mcp_client, name):
            calls.append("close")
            mcp_client._connections.pop(name, None)

        monkeypatch.setattr(mcp_module, "_open_mcp_client", fake_open)
        monkeypatch.setattr(mcp_module, "_close_mcp_client", fake_close)

        result = await _set_config(client, "srv", {
            "url": "http://localhost:3000",
            "active": True,
        })
        assert result["ok"], result.get("error")
        assert calls == ["open:True"]

        # Flip verify_ssl to false — must reconnect with the new value.
        calls.clear()
        result = await _set_config(client, "srv", {
            "url": "http://localhost:3000",
            "verify_ssl": False,
            "active": True,
        })
        assert result["ok"], result.get("error")
        assert calls == ["close", "open:False"]

    async def test_same_verify_ssl_does_not_reconnect(self, client, monkeypatch):
        """Rewriting a config with an unchanged verify_ssl must not reopen the connection."""
        calls: list[str] = []

        async def fake_open(mcp_client, name, config):
            calls.append("open")
            mcp_client._connections[name] = _ConnectionContext(
                client=mock.Mock(),
                session=mock.Mock(),
            )

        async def fake_close(mcp_client, name):
            calls.append("close")
            mcp_client._connections.pop(name, None)

        monkeypatch.setattr(mcp_module, "_open_mcp_client", fake_open)
        monkeypatch.setattr(mcp_module, "_close_mcp_client", fake_close)

        config = {
            "url": "http://localhost:3000",
            "verify_ssl": False,
            "active": True,
        }
        result = await _set_config(client, "srv", config)
        assert result["ok"], result.get("error")
        result = await _set_config(client, "srv", dict(config))
        assert result["ok"], result.get("error")
        assert calls == ["open"]


class TestCloseMcpClient:
    async def test_close_unknown_name_does_not_raise(self, client):
        """The old code referenced an undefined ctx and raised NameError on teardown."""
        # Should not raise, even though no connection or status buffer exists.
        await _close_mcp_client(client, "nonexistent")

    async def test_close_pops_registry_entry(self, client, monkeypatch):
        ctx = _ConnectionContext(
            client=mock.Mock(),
            session=mock.Mock(),
        )
        client._connections["srv"] = ctx

        async def fake_exit(connection_ctx):
            pass

        monkeypatch.setattr(mcp_module, "_exit_connection_context", fake_exit)

        await _close_mcp_client(client, "srv")
        assert "srv" not in client._connections

    async def test_close_exits_http_client(self, client):
        """The custom HTTP client is exited during teardown."""
        exited = []

        class FakeHttpClient:
            async def __aexit__(self, exc_type, exc, tb):
                exited.append("http")

        class FakeClient:
            async def __aexit__(self, exc_type, exc, tb):
                exited.append("mcp")

        ctx = _ConnectionContext(client=FakeClient(), session=mock.Mock(), http_client=FakeHttpClient())

        await mcp_module._exit_connection_context(ctx)
        assert exited == ["mcp", "http"]


class TestDocBuffer:
    async def test_doc_buffer_mentions_headers(self, client):
        doc = client.get_buffer("doc:mcp_client")
        assert doc is not None
        assert "headers" in doc.get_text()
        assert "Authorization" in doc.get_text()

    async def test_doc_buffer_mentions_verify_ssl(self, client):
        doc = client.get_buffer("doc:mcp_client")
        assert doc is not None
        assert "verify_ssl" in doc.get_text()
        assert "self-signed" in doc.get_text()


class TestConstruction:
    def test_doc_buffer_seeded(self, client):
        assert client.get_buffer("doc:mcp_client") is not None

    def test_no_connections_initially(self, client):
        assert client._connections == {}


class TestConfigGuard:
    async def test_invalid_json_rejected(self, client):
        result = await client.create_buffer(_config_buffer_name("srv"), text="{broken")

        assert not result["ok"]
        assert "config" in result["error"].lower()

    async def test_url_and_command_rejected_together(self, client):
        config = json.dumps({
            "url": "http://localhost:9000",
            "command": "server.sh",
            "args": [],
            "active": False,
        })

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert not result["ok"]
        assert "not both" in result["error"]

    async def test_neither_url_nor_command_rejected(self, client):
        result = await client.create_buffer(_config_buffer_name("srv"), text=json.dumps({"active": False}))

        assert not result["ok"]
        assert "either 'url' or 'command'" in result["error"]

    async def test_empty_url_rejected(self, client):
        config = json.dumps({"url": "   ", "active": False})

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert not result["ok"]
        assert "non-empty 'url'" in result["error"]

    async def test_command_without_args_rejected(self, client):
        config = json.dumps({"command": "server.sh", "active": False})

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert not result["ok"]
        assert "'args' list" in result["error"]

    async def test_non_string_args_rejected(self, client):
        config = json.dumps({"command": "server.sh", "args": [1, 2], "active": False})

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert not result["ok"]
        assert "list of strings" in result["error"]

    async def test_missing_active_rejected(self, client):
        config = json.dumps({"url": "http://localhost:9000"})

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert not result["ok"]
        assert "boolean 'active'" in result["error"]


class TestConfigAccepted:
    async def test_inactive_url_config_accepted(self, client):
        config = json.dumps({"url": "http://localhost:9000", "active": False})

        result = await client.create_buffer(_config_buffer_name("srv"), text=config)

        assert result["ok"]
        assert client.get_buffer(_config_buffer_name("srv")) is not None
        # Inactive configs never connect.
        assert client._connections == {}

    async def test_inactive_command_config_accepted(self, client):
        config = json.dumps({"command": "server.sh", "args": ["--port", "9000"], "active": False})

        result = await client.create_buffer(_config_buffer_name("stdio"), text=config)

        assert result["ok"]
        assert client._connections == {}
