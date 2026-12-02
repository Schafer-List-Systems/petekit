"""Unit tests for Dashboarder -- card validation, per-dashboard card namespaces, and the dashboard server lifecycle."""

from __future__ import annotations

import json
import sys

import httpx
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

import petekit.connectivity.dashboarder as dashboarder_module
from petekit.connectivity.dashboarder import Dashboard, Dashboarder, _seed_dashboard_cards, _ws_message_handler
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


class TestCardNamespaces:
    """Card IDs are namespaced per dashboard: a duplicate within one dashboard
    is rejected, while the same ID on different dashboards routes each click
    to its own dashboard's card."""

    @staticmethod
    def _card_config(on_click: dict | None = None, servers: list[str] | None = None) -> str:
        config: dict = {"id": "same-card", "template": CARD_TEMPLATE}
        if servers is not None:
            config["servers"] = servers
        if on_click is not None:
            config["on_click"] = [on_click]
        return json.dumps(config)

    @staticmethod
    async def _two_dashboards(dashboarder) -> None:
        """Two fake running dashboards -- the registry machinery never touches the web server."""
        dashboarder._dashboards["dash1"] = Dashboard(id="dash1", path="/d1", title="", config={}, clients=set())
        dashboarder._dashboards["dash2"] = Dashboard(id="dash2", path="/d2", title="", config={}, clients=set())

    async def test_duplicate_card_id_on_same_dashboard_rejected(self, dashboarder, origin):
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")

        first = await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        second = await dashboarder.create_buffer("other[dashboard-card]", text=self._card_config(servers=["dash1"]))

        assert first["ok"]
        assert not second["ok"]
        assert "already used on dashboard 'dash1'" in second["error"]

    async def test_same_card_id_on_different_dashboards_accepted(self, dashboarder, origin):
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")

        first = await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        second = await dashboarder.create_buffer("other[dashboard-card]", text=self._card_config(servers=["dash2"]))

        assert first["ok"]
        assert second["ok"]
        assert dashboarder._dashboards["dash1"].cards["same-card"].option_buffer_name == "data[dashboard-card]"
        assert dashboarder._dashboards["dash2"].cards["same-card"].option_buffer_name == "other[dashboard-card]"

    async def test_click_routes_to_the_receiving_dashboards_card(self, dashboarder, origin):
        """A click resolves within the receiving dashboard's namespace -- the same
        card ID on another dashboard never interferes, and a first-match scan
        cannot swallow the click."""
        fired = []

        async def action_one() -> str:
            fired.append("action_one")
            return "ok"

        async def action_two() -> str:
            fired.append("action_two")
            return "ok"

        await dashboarder.register_function(action_one)
        await dashboarder.register_function(action_two)
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")

        # dash1's card carries no on_click -- the old scan would have matched it
        # first and swallowed the click aimed at dash2's card.
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        await dashboarder.create_buffer(
            "other[dashboard-card]", text=self._card_config(on_click={"name": "action_two"}, servers=["dash2"])
        )

        fired.clear()
        await _ws_message_handler(dashboarder, dashboarder._dashboards["dash2"], {"event": "click_card", "id": "same-card"})
        assert fired == ["action_two"]

        fired.clear()
        await _ws_message_handler(dashboarder, dashboarder._dashboards["dash1"], {"event": "click_card", "id": "same-card"})
        assert fired == []

    async def test_click_for_unknown_card_is_ignored(self, dashboarder, origin):
        await self._two_dashboards(dashboarder)

        # No cards registered -- the click resolves to nothing without raising.
        await _ws_message_handler(dashboarder, dashboarder._dashboards["dash1"], {"event": "click_card", "id": "nope"})

    async def test_card_drop_removes_registration(self, dashboarder, origin):
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1", "dash2"]))
        assert "same-card" in dashboarder._dashboards["dash1"].cards

        await dashboarder.drop_buffer("data[dashboard-card]")

        assert "same-card" not in dashboarder._dashboards["dash1"].cards
        assert "same-card" not in dashboarder._dashboards["dash2"].cards

    async def test_dropping_one_card_keeps_the_same_id_card_of_another_dashboard(self, dashboarder, origin):
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        await dashboarder.create_buffer("other[dashboard-card]", text=self._card_config(servers=["dash2"]))

        await dashboarder.drop_buffer("data[dashboard-card]")

        assert "same-card" not in dashboarder._dashboards["dash1"].cards
        assert dashboarder._dashboards["dash2"].cards["same-card"].option_buffer_name == "other[dashboard-card]"

    async def test_dashboard_mount_seeds_registry_from_existing_cards(self, dashboarder, origin):
        """A dashboard mounted after its cards picks them up in one scan."""
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))

        # A fresh registry -- the in-memory state of a newly mounted dashboard.
        fresh = Dashboard(id="dash1", path="/d1", title="", config={}, clients=set())
        await _seed_dashboard_cards(dashboarder, fresh)

        assert fresh.cards["same-card"].option_buffer_name == "data[dashboard-card]"

    async def test_seeding_clash_keeps_first_and_routes_logohr_error(self, dashboarder, origin, monkeypatch):
        """A card ID claimed twice on one dashboard keeps the first registration
        and routes a Logohr error naming the clash."""
        routed = []

        async def fake_log(channel, level, message, thread=None):
            routed.append((channel, level, message))

        monkeypatch.setattr(dashboarder, "log", fake_log)
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))

        # A second same-ID card written without hooks -- the inconsistent state
        # a historical store can hold.
        dashboarder._create_buffer("other[dashboard-card]", text=self._card_config(servers=["dash1"]))

        fresh = Dashboard(id="dash1", path="/d1", title="", config={}, clients=set())
        await _seed_dashboard_cards(dashboarder, fresh)

        assert fresh.cards["same-card"].option_buffer_name == "data[dashboard-card]"
        assert len(routed) == 1
        channel, level, message = routed[0]
        assert channel == "option_buffer_manager"
        assert level == "error"
        assert "clashes with" in message

    async def test_card_update_servers_change_reconciles_and_broadcasts(self, dashboarder, origin, monkeypatch):
        """Growing and shrinking the servers list moves the registration and
        announces remove_card/create_card to the affected dashboards."""
        events = []

        async def fake_broadcast(db, event, dashboard_id):
            events.append((dashboard_id, event["event"], event.get("id")))

        monkeypatch.setattr(dashboarder_module, "_broadcast_to_dashboard", fake_broadcast)
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        events.clear()

        grown = json.dumps({"id": "same-card", "template": CARD_TEMPLATE, "servers": ["dash1", "dash2"]})
        result = await dashboarder.create_buffer("data[dashboard-card]", text=grown, overwrite=True)

        assert result["ok"]
        assert "same-card" in dashboarder._dashboards["dash2"].cards
        assert events == [("dash2", "remove_card", "same-card"), ("dash2", "create_card", "same-card")]

        events.clear()
        shrunk = json.dumps({"id": "same-card", "template": CARD_TEMPLATE, "servers": ["dash1"]})
        result = await dashboarder.create_buffer("data[dashboard-card]", text=shrunk, overwrite=True)

        assert result["ok"]
        assert "same-card" not in dashboarder._dashboards["dash2"].cards
        assert "same-card" in dashboarder._dashboards["dash1"].cards
        assert events == [("dash2", "remove_card", "same-card")]

    async def test_card_update_id_change_reconciles(self, dashboarder, origin, monkeypatch):
        """Changing the card ID re-registers under the new ID and announces the
        replacement on the dashboards that kept the card."""
        events = []

        async def fake_broadcast(db, event, dashboard_id):
            events.append((dashboard_id, event["event"], event.get("id")))

        monkeypatch.setattr(dashboarder_module, "_broadcast_to_dashboard", fake_broadcast)
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        events.clear()

        renamed = json.dumps({"id": "renamed-card", "template": CARD_TEMPLATE, "servers": ["dash1"]})
        result = await dashboarder.create_buffer("data[dashboard-card]", text=renamed, overwrite=True)

        assert result["ok"]
        assert "same-card" not in dashboarder._dashboards["dash1"].cards
        assert "renamed-card" in dashboarder._dashboards["dash1"].cards
        assert ("dash1", "remove_card", "same-card") in events
        assert ("dash1", "create_card", "renamed-card") in events

    async def test_card_update_rejects_duplicate_id(self, dashboarder, origin):
        """An update may not claim a card ID another card already holds on the
        target dashboard."""
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("other", text="other")
        await dashboarder.create_buffer("data[dashboard-card]", text=self._card_config(servers=["dash1"]))
        await dashboarder.create_buffer(
            "other[dashboard-card]",
            text=json.dumps({"id": "other-card", "template": CARD_TEMPLATE, "servers": ["dash1"]}),
        )

        claimed = json.dumps({"id": "same-card", "template": CARD_TEMPLATE, "servers": ["dash1"]})
        result = await dashboarder.create_buffer("other[dashboard-card]", text=claimed, overwrite=True)

        assert not result["ok"]
        assert "already used on dashboard 'dash1'" in result["error"]

    async def test_template_change_migrates_the_drop_guard(self, dashboarder, origin, tmp_path):
        """Moving the card to another template moves the hooks: the old template
        becomes droppable while the new one is guarded."""
        await self._two_dashboards(dashboarder)
        await dashboarder.create_buffer("tmpl1", text="<template></template>")
        await dashboarder.create_buffer("tmpl2", text="<template></template>")

        initial = json.dumps({"id": "same-card", "template": "tmpl1", "servers": ["dash1"]})
        await dashboarder.create_buffer("data[dashboard-card]", text=initial)

        moved = json.dumps({"id": "same-card", "template": "tmpl2", "servers": ["dash1"]})
        result = await dashboarder.create_buffer("data[dashboard-card]", text=moved, overwrite=True)
        assert result["ok"]

        # The old template is no longer guarded -- dropping it succeeds.
        dropped = await dashboarder.drop_buffer("tmpl1")
        assert dropped["ok"]

        # The new template is guarded while the card uses it.
        blocked = await dashboarder.drop_buffer("tmpl2")
        assert not blocked["ok"]


class TestDashboardServersBuffer:
    """The Dashboarder publishes the web server registry as a system buffer."""

    async def test_buffer_lists_newly_registered_servers(self, dashboarder):
        # The listing buffer is a derived mirror of the registry: a server
        # registration appears without agent action, an unregistration disappears.
        buffer = dashboarder.get_buffer("sys/dashboard_servers.json")
        servers = json.loads(buffer.get_text())
        assert isinstance(servers, list)
        assert all(set(entry) == {"name", "host", "port"} for entry in servers)

        result = await create_server(name="srv-list-test", port=0, host="127.0.0.1")
        assert result is None

        servers = json.loads(dashboarder.get_buffer("sys/dashboard_servers.json").get_text())
        entry = next(entry for entry in servers if entry["name"] == "srv-list-test")
        assert entry["host"] == "127.0.0.1"
        assert isinstance(entry["port"], int)

        web = get_server("srv-list-test")
        stop_error = await web.stop()
        assert stop_error is None
        await unregister_server("srv-list-test")

        servers = json.loads(dashboarder.get_buffer("sys/dashboard_servers.json").get_text())
        assert all(entry["name"] != "srv-list-test" for entry in servers)

    async def test_doc_names_the_listing_buffer(self, dashboarder):
        doc = dashboarder.get_buffer("doc:dashboarder").get_text()
        assert "sys/dashboard_servers.json" in doc
