"""Unit tests for IMAPer -- connection lifecycle against a fake imapclient.

The IMAP protocol itself is imapclient's job; the fake doubles the client
boundary so the IMAPer's own logic -- config handling, connect/login, the
reconnect-on-credential-change diff, and the tree buffer -- is what's tested.
"""

from __future__ import annotations

import json
import sys
from unittest.mock import AsyncMock

import imapclient
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.imaper import IMAPer

DOC_BUFFER = "doc/imap"
STATUS_BUFFER = "email:status"
CONFIG_BUFFER = "email:config"
TREE_BUFFER = "email:tree"


class FakeIMAPClient:
    """imapclient double: records connections, serves a canned mailbox list."""

    instances: list["FakeIMAPClient"] = []
    fail_init = False

    def __init__(self, host=None, port=None, use_uid=True, ssl=True, timeout=None):
        if FakeIMAPClient.fail_init:
            raise ConnectionRefusedError("connection refused")
        self.init_kwargs = {"host": host, "port": port, "ssl": ssl}
        self.login_kwargs = None
        self.logged_out = False
        FakeIMAPClient.instances.append(self)

    def login(self, username, password):
        self.login_kwargs = (username, password)
        if password == "wrong":
            raise imapclient.exceptions.IMAPClientError("LOGIN failed")
        return "OK"

    def list_folders(self):
        return [((b"\\HasNoChildren",), b".", "INBOX")]

    def logout(self):
        self.logged_out = True


@pytest.fixture
def fake_client(monkeypatch):
    """Replace imapclient.IMAPClient and reset the double between tests."""
    FakeIMAPClient.instances = []
    FakeIMAPClient.fail_init = False
    monkeypatch.setattr("imapclient.IMAPClient", FakeIMAPClient)
    return FakeIMAPClient


@pytest.fixture
def imaper():
    return IMAPer()


def _config_text(host: str, password: str = "secret") -> str:
    return json.dumps({"imap": {"host": host, "port": 993, "username": "user", "password": password}})


class TestConstruction:
    def test_doc_buffer_seeded(self, imaper):
        assert imaper.get_buffer(DOC_BUFFER) is not None

    def test_status_buffer_seeded(self, imaper):
        assert imaper.get_buffer(STATUS_BUFFER).get_text() == "{}"


class TestStatusDropGuard:
    async def test_status_buffer_cannot_be_dropped(self, imaper):
        result = await imaper.drop_buffer(STATUS_BUFFER)

        assert not result["ok"]
        assert "cannot be dropped" in result["error"]
        assert imaper.get_buffer(STATUS_BUFFER) is not None


class TestConfigGuard:
    async def test_invalid_json_config_rejected(self, imaper):
        result = await imaper.create_buffer(CONFIG_BUFFER, text="{broken json")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]


class TestTreeRefresh:
    async def test_tree_read_triggers_mailbox_refresh(self, imaper, monkeypatch):
        mock = AsyncMock()
        monkeypatch.setattr(imaper, "_refresh_imap_mailbox_list", mock)

        # Creating the tree buffer already fires the refresh via AFTER_CREATE.
        await imaper.create_buffer(TREE_BUFFER, text="{}")
        mock.reset_mock()

        await imaper.read_buffer(TREE_BUFFER, raw=True, show_line_numbers=False)

        mock.assert_awaited_once()


class TestConnectionLifecycle:
    async def test_config_creation_connects_and_populates_tree(self, imaper, fake_client):
        result = await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("test.example"))

        assert result["ok"]
        client = FakeIMAPClient.instances[-1]
        assert client.init_kwargs["host"] == "test.example"
        assert client.init_kwargs["ssl"] is True  # SSL is hardcoded -- no agent choice
        assert client.login_kwargs == ("user", "secret")
        tree = imaper.get_buffer(TREE_BUFFER)
        assert tree is not None
        assert "INBOX" in tree.get_text()

    async def test_connection_failure_leaves_no_connection(self, imaper, fake_client):
        FakeIMAPClient.fail_init = True

        result = await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("test.example"))

        assert imaper._imap_connection is None

    async def test_login_failure_leaves_no_connection(self, imaper, fake_client):
        result = await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("test.example", password="wrong"))

        assert imaper._imap_connection is None

    async def test_credential_change_reconnects(self, imaper, fake_client):
        await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("host-one.example"))
        first = FakeIMAPClient.instances[-1]

        result = await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("host-two.example"), overwrite=True)

        assert result["ok"]
        assert first.logged_out is True
        assert len(FakeIMAPClient.instances) == 2
        assert FakeIMAPClient.instances[-1].init_kwargs["host"] == "host-two.example"

    async def test_unchanged_credentials_keep_connection(self, imaper, fake_client):
        await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("test.example"))
        first = FakeIMAPClient.instances[-1]

        # The same config again -- no disconnect, no second connection.
        await imaper.create_buffer(CONFIG_BUFFER, text=_config_text("test.example"), overwrite=True)

        assert len(FakeIMAPClient.instances) == 1
        assert first.logged_out is False
