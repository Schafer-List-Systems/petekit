"""Unit tests for Dashboarder -- card validation and the dashboard server lifecycle."""

from __future__ import annotations

import json
import sys

import httpx
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.dashboarder import Dashboarder
from petekit.connectivity.web_server import create_server, get_server, unregister_server

CARD_TEMPLATE = "doc:dashboarder:card.html"


@pytest.fixture
def dashboarder():
    return Dashboarder()


@pytest.fixture
async def origin(dashboarder):
    """A content buffer for the card option buffers to attach to."""
    await dashboarder.create_buffer("data", text="content")
    return "data"


class TestConstruction:
    def test_doc_buffers_seeded(self, dashboarder):
        assert dashboarder.get_buffer("doc:dashboarder") is not None
        assert dashboarder.get_buffer("doc:dashboarder:main.html") is not None
        assert dashboarder.get_buffer("doc:dashboarder:card.html") is not None

    def test_no_dashboards_initially(self, dashboarder):
        assert dashboarder._dashboards == {}


class TestCardGuard:
    async def test_invalid_json_rejected(self, dashboarder, origin):
        result = await dashboarder.create_buffer("data[dashboard-card]", text="{broken")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]

    async def test_missing_id_rejected(self, dashboarder, origin):
        config = json.dumps({"template": CARD_TEMPLATE})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "'id' is required" in result["error"]

    async def test_missing_template_rejected(self, dashboarder, origin):
        config = json.dumps({"id": "card1"})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "'template' is required" in result["error"]

    async def test_empty_id_rejected(self, dashboarder, origin):
        config = json.dumps({"id": "", "template": CARD_TEMPLATE})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "non-empty string" in result["error"]

    async def test_servers_must_be_list(self, dashboarder, origin):
        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE, "servers": "main"})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "'servers' must be a list" in result["error"]

    async def test_unknown_server_rejected(self, dashboarder, origin):
        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE, "servers": ["main"]})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "does not exist" in result["error"]

    async def test_on_click_must_be_list(self, dashboarder, origin):
        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE, "on_click": "bark"})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert not result["ok"]
        assert "'on_click' must be a list" in result["error"]


class TestCardRegistration:
    async def test_valid_card_accepted(self, dashboarder):
        await dashboarder.create_buffer("data", text="42")

        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE})
        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert result["ok"]

    async def test_valid_card_with_empty_servers_accepted(self, dashboarder):
        await dashboarder.create_buffer("data", text="42")
        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE, "servers": []})

        result = await dashboarder.create_buffer("data[dashboard-card]", text=config)

        assert result["ok"]

    async def test_card_drop_succeeds(self, dashboarder):
        await dashboarder.create_buffer("data", text="42")
        config = json.dumps({"id": "card1", "template": CARD_TEMPLATE})
        await dashboarder.create_buffer("data[dashboard-card]", text=config)

        result = await dashboarder.drop_buffer("data[dashboard-card]")

        assert result["ok"]

    async def test_dropping_origin_removes_card(self, dashboarder, origin):
        """The content buffer is the root: dropping it tears the card down with it."""
        card_config = json.dumps({"id": "card1", "template": CARD_TEMPLATE})
        await dashboarder.create_buffer("data[dashboard-card]", text=card_config)

        result = await dashboarder.drop_buffer("data")

        assert result["ok"]
        assert dashboarder.get_buffer("data") is None
        assert dashboarder.get_buffer("data[dashboard-card]") is None


class TestDashboardServerLifecycle:
    """The [dashboard] option buffer mounts a real page on a live web server.

    The server is FastAPI + uvicorn in this process, on an ephemeral port --
    the full mount / serve / unmount lifecycle runs for real.
    """

    @pytest.fixture
    async def running_server(self):
        result = await create_server(name="dash-test", port=0, host="127.0.0.1")
        assert result is None
        web = get_server("dash-test")
        port = web.config.server.servers[0].sockets[0].getsockname()[1]
        yield port
        stop_error = await web.stop()
        assert stop_error is None
        await unregister_server("dash-test")

    async def test_dashboard_serves_page(self, dashboarder, running_server):
        port = running_server
        await dashboarder.create_buffer("main-page", text="<p>my template</p>")
        config = json.dumps({"id": "main", "server": "dash-test", "path": "/dash/main", "title": "Test"})

        result = await dashboarder.create_buffer("main-page[dashboard]", text=config)
        assert result["ok"]

        # The async client keeps the event loop free -- the server lives in this loop.
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{port}/dash/main")
        assert response.status_code == 200
        assert "my template" in response.text

    async def test_drop_unmounts_page(self, dashboarder, running_server):
        port = running_server
        await dashboarder.create_buffer("main-page", text="<p>my template</p>")
        config = json.dumps({"id": "main", "server": "dash-test", "path": "/dash/main", "title": "Test"})
        await dashboarder.create_buffer("main-page[dashboard]", text=config)

        drop_result = await dashboarder.drop_buffer("main-page[dashboard]")
        assert drop_result["ok"]
        assert "main" not in dashboarder._dashboards

        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{port}/dash/main")
        assert response.status_code != 200

    async def test_card_can_reference_running_dashboard(self, dashboarder, running_server):
        port = running_server
        await dashboarder.create_buffer("main-page", text="<p>my template</p>")
        server_config = json.dumps({"id": "main", "server": "dash-test", "path": "/dash/main", "title": "Test"})
        await dashboarder.create_buffer("main-page[dashboard]", text=server_config)

        card_config = json.dumps({"id": "card1", "template": CARD_TEMPLATE, "servers": ["main"]})
        result = await dashboarder.create_buffer("main-page[dashboard-card]", text=card_config)

        assert result["ok"]
