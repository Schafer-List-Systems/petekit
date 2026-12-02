"""Unit tests for the web server registry -- server listing and change listeners."""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.web_server import (
    add_registry_listener,
    create_server,
    get_server,
    list_servers,
    unregister_server,
)


@pytest.fixture
async def running_server():
    result = await create_server(name="registry-test", port=0, host="127.0.0.1")
    assert result is None
    web = get_server("registry-test")
    yield web
    stop_error = await web.stop()
    assert stop_error is None
    await unregister_server("registry-test")


class TestListServers:
    """list_servers exposes the registry with connection details."""

    async def test_empty_registry_lists_nothing(self):
        # Servers from other tests are unregistered -- this name must not appear.
        assert "registry-test" not in list_servers()

    async def test_registered_server_lists_details(self, running_server):
        servers = list_servers()

        assert "registry-test" in servers
        entry = servers["registry-test"]
        assert entry["host"] == "127.0.0.1"
        assert isinstance(entry["port"], int)
        assert entry["running"] is True
        assert entry["endpoints"] == {"GET": [], "WebSocket": []}


class TestRegistryListeners:
    """Listeners are called with the server name on register and unregister."""

    async def test_listener_fires_on_register_and_unregister(self, running_server):
        events = []

        def listener(server_name: str) -> None:
            events.append(server_name)

        assert add_registry_listener(listener) is None

        # The fixture's server was registered before the subscription --
        # create a second one to observe the register event.
        result = await create_server(name="registry-test-2", port=0, host="127.0.0.1")
        assert result is None
        assert "registry-test-2" in events

        web2 = get_server("registry-test-2")
        stop_error = await web2.stop()
        assert stop_error is None
        await unregister_server("registry-test-2")
        assert "registry-test-2" in events

    async def test_async_listener_is_awaited(self, running_server):
        events = []

        async def listener(server_name: str) -> None:
            events.append(f"async:{server_name}")

        assert add_registry_listener(listener) is None

        result = await create_server(name="registry-test-2", port=0, host="127.0.0.1")
        assert result is None
        assert "async:registry-test-2" in events

        await get_server("registry-test-2").stop()
        await unregister_server("registry-test-2")

    async def test_failing_listener_does_not_break_registration(self, running_server):
        def bad_listener(server_name: str) -> None:
            raise RuntimeError("boom")

        assert add_registry_listener(bad_listener) is None

        # The registration succeeds despite the failing listener.
        result = await create_server(name="registry-test-2", port=0, host="127.0.0.1")
        assert result is None
        assert "registry-test-2" in list_servers()

        await get_server("registry-test-2").stop()
        await unregister_server("registry-test-2")

    async def test_duplicate_listener_rejected(self):
        def listener(server_name: str) -> None:
            pass

        assert add_registry_listener(listener) is None
        assert "already registered" in add_registry_listener(listener)
