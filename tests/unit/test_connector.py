"""Unit tests for Connector -- long standing TCP/IP sockets via stream buffers."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.stream.connector import Connector

STATUS_BUFFER = "system:status:network:connections"


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    """Poll the predicate until it holds or the timeout expires."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise TimeoutError("condition not met in time")
        await asyncio.sleep(0.01)


@pytest.fixture
async def echo_server():
    """A TCP server that echoes one received line back and then closes the connection."""
    received: list[bytes] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        data = await reader.readline()
        received.append(data)
        writer.write(data)
        await writer.drain()
        writer.close()  # Close our side -- wait_closed() waits for handler cleanup.

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    yield port, received

    server.close()
    await server.wait_closed()


@pytest.fixture
async def connector():
    c = Connector()
    yield c
    # Tear down any connection the test left open.
    for name in list(c.connections):
        await c.disconnect(name)


class TestConnect:
    async def test_connect_provisions_stream_buffers(self, echo_server, connector):
        port, _ = echo_server

        result = await connector.connect("srv", "127.0.0.1", port)

        assert result["ok"]
        assert result["in_buffer"] == "stream:in:srv"
        assert result["out_buffer"] == "stream:out:srv"
        assert connector.get_buffer("stream:in:srv") is not None
        assert connector.get_buffer("stream:out:srv") is not None

    async def test_connect_updates_status_buffer(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)

        records = json.loads(connector.get_buffer(STATUS_BUFFER).get_text())
        assert [r["name"] for r in records] == ["srv"]
        assert records[0]["host"] == "127.0.0.1"
        assert records[0]["port"] == port

    async def test_duplicate_connection_name_is_error(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        result = await connector.connect("srv", "127.0.0.1", port)

        assert not result["ok"]
        assert "already exists" in result["error"]

    async def test_connect_failure_cleans_up_buffers(self, connector):
        # Port 1 on localhost refuses connections.
        with pytest.raises(OSError):
            await connector.connect("dead", "127.0.0.1", 1)

        assert connector.get_buffer("stream:in:dead") is None
        assert connector.get_buffer("stream:out:dead") is None


class TestSendAndReceive:
    async def test_out_buffer_write_forwards_to_socket(self, echo_server, connector):
        port, received = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        await connector.write_buffer("stream:out:srv", "hello\n")

        await _wait_until(lambda: received)
        assert received[0] == b"hello\n"

    async def test_socket_data_lands_in_in_buffer(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        await connector.write_buffer("stream:out:srv", "ping\n")

        # The server echoes the line back; the read loop writes it into the in buffer.
        await _wait_until(
            lambda: "ping" in connector.get_buffer("stream:in:srv").get_text()
        )


class TestDisconnect:
    async def test_disconnect_drops_stream_buffers_by_default(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        result = await connector.disconnect("srv")

        assert result["ok"]
        assert result["dropped_buffers"] is True
        assert connector.get_buffer("stream:in:srv") is None
        assert connector.get_buffer("stream:out:srv") is None
        assert "srv" not in connector.connections

    async def test_disconnect_keeps_buffers_on_request(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        result = await connector.disconnect("srv", drop_buffers=False)

        assert result["ok"]
        assert result["dropped_buffers"] is False
        assert connector.get_buffer("stream:in:srv") is not None
        assert connector.get_buffer("stream:out:srv") is not None

    async def test_disconnect_updates_status_buffer(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        await connector.disconnect("srv")

        assert connector.get_buffer(STATUS_BUFFER).get_text().strip() == "[]"

    async def test_disconnect_unknown_is_error(self, connector):
        result = await connector.disconnect("missing")

        assert not result["ok"]
        assert "No connection named" in result["error"]


class TestClosedConnection:
    async def test_send_on_closed_connection_disconnects_and_raises(self, echo_server, connector):
        port, _ = echo_server

        await connector.connect("srv", "127.0.0.1", port)
        # The echo server closes after one line -- wait for the remote EOF to register.
        await connector.write_buffer("stream:out:srv", "ping\n")
        handle = connector.connections["srv"]
        await _wait_until(lambda: handle.closed)

        with pytest.raises(ConnectionError):
            await connector._connection_send_hook("srv", "again")

        # The failed send tore the connection down and cleaned the buffers.
        assert "srv" not in connector.connections
        assert connector.get_buffer("stream:in:srv") is None
        assert connector.get_buffer("stream:out:srv") is None

    async def test_send_unknown_connection_raises_key_error(self, connector):
        with pytest.raises(KeyError):
            await connector._connection_send_hook("missing", "x")
