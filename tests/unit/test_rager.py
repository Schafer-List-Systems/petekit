"""Unit tests for RAGer -- index configuration lifecycle via rag: config buffers."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.productivity.rager import RAGer, _embed_via_api


class FakeResponse:
    """Minimal stand-in for requests.Response with status, text, and a JSON body."""

    def __init__(self, status_code: int, body: str, json_body: dict | None = None):
        self.status_code = status_code
        self.text = body
        self._json_body = json_body

    def json(self) -> dict:
        if self._json_body is None:
            raise json.JSONDecodeError("Expecting value", self.text, 0)
        return self._json_body


class TestEmbedViaApiErrorSurfacing:
    """_embed_via_api surfaces the server's own error message -- a non-2xx
    response or an undecodable body must not degrade into an unreadable
    JSON decoding error."""

    def test_500_body_is_surfaced(self, monkeypatch):
        monkeypatch.setattr(
            "petekit.productivity.rager.requests.post",
            lambda *a, **k: FakeResponse(500, "model 'nope' does not exist"),
        )
        result = _embed_via_api("http://x/embed", "nope", "text")
        assert not result["ok"]
        assert "embedding API returned 500" in result["error"]
        assert "model 'nope' does not exist" in result["error"]

    def test_202_with_embedding_accepted(self, monkeypatch):
        monkeypatch.setattr(
            "petekit.productivity.rager.requests.post",
            lambda *a, **k: FakeResponse(202, '{"data": [{"embedding": [0.1, 0.2]}]}', json_body={"data": [{"embedding": [0.1, 0.2]}]}),
        )
        result = _embed_via_api("http://x/embed", "m", "text")
        assert result["ok"] is True
        assert result["vector"] == [0.1, 0.2]

    def test_200_invalid_json_body_surfaced(self, monkeypatch):
        monkeypatch.setattr(
            "petekit.productivity.rager.requests.post",
            lambda *a, **k: FakeResponse(200, "<html>oops</html>"),
        )
        result = _embed_via_api("http://x/embed", "m", "text")
        assert not result["ok"]
        assert "invalid JSON" in result["error"]
        assert "<html>oops</html>" in result["error"]

    def test_500_non_2xx_checked_before_parsing(self, monkeypatch):
        # A 500 with a JSON body must surface the status error, not a
        # "no 'data' array" complaint about the error body.
        monkeypatch.setattr(
            "petekit.productivity.rager.requests.post",
            lambda *a, **k: FakeResponse(500, '{"error": "config mishap"}', json_body={"error": "config mishap"}),
        )
        result = _embed_via_api("http://x/embed", "m", "text")
        assert not result["ok"]
        assert "embedding API returned 500" in result["error"]

DOC_BUFFER = "doc:rager"


def _valid_config() -> str:
    return json.dumps({
        "embedding": {"via": "api", "model": "test-model"},
        "buffer_pattern": "docs:*",
    })


def _config(pattern: str) -> str:
    return json.dumps({
        "embedding": {"via": "api", "model": "test-model"},
        "buffer_pattern": pattern,
    })


def _config_buffer(index: str) -> str:
    return f"rag:{index}:config"


@pytest.fixture
def fake_embed(monkeypatch):
    """Pin the embedding probe to a fixed 3-dim vector -- no external API."""
    monkeypatch.setattr(
        "petekit.productivity.rager._embed",
        lambda rager, index, text: {"ok": True, "vector": [0.1, 0.2, 0.3]},
    )


@pytest.fixture
def rager(fake_embed):
    return RAGer()


class TestConstruction:
    def test_doc_buffer_seeded(self, rager):
        assert rager.get_buffer(DOC_BUFFER) is not None

    def test_no_indexes_initially(self, rager):
        assert rager._rag_indexes == {}


class TestConfigGuard:
    async def test_invalid_json_rejected(self, rager):
        result = await rager.create_buffer(_config_buffer("ix"), text="{malformed")

        assert not result["ok"]
        assert "config buffer" in result["error"]

    async def test_missing_embedding_rejected(self, rager):
        result = await rager.create_buffer(_config_buffer("ix"), text=json.dumps({"buffer_pattern": "docs:*"}))

        assert not result["ok"]
        assert "embedding" in result["error"]

    async def test_invalid_via_rejected(self, rager):
        config = json.dumps({"embedding": {"via": "smoke-signal", "model": "m"}, "buffer_pattern": "docs:*"})

        result = await rager.create_buffer(_config_buffer("ix"), text=config)

        assert not result["ok"]
        assert "'api' or 'mcp'" in result["error"]

    async def test_missing_model_rejected(self, rager):
        config = json.dumps({"embedding": {"via": "api"}, "buffer_pattern": "docs:*"})

        result = await rager.create_buffer(_config_buffer("ix"), text=config)

        assert not result["ok"]
        assert "embedding.model" in result["error"]

    async def test_missing_buffer_pattern_rejected(self, rager):
        config = json.dumps({"embedding": {"via": "api", "model": "m"}})

        result = await rager.create_buffer(_config_buffer("ix"), text=config)

        assert not result["ok"]
        assert "buffer_pattern" in result["error"]


class TestIndexLifecycle:
    async def test_valid_config_registers_index(self, rager):
        result = await rager.create_buffer(_config_buffer("ix"), text=_valid_config())

        assert result["ok"]
        assert "ix" in rager._rag_indexes

    async def test_duplicate_index_rejected(self, rager):
        await rager.create_buffer(_config_buffer("ix"), text=_valid_config())

        result = await rager.create_buffer(_config_buffer("ix"), text=_valid_config())

        assert not result["ok"]

    async def test_drop_config_removes_index(self, rager):
        await rager.create_buffer(_config_buffer("ix"), text=_valid_config())

        result = await rager.drop_buffer(_config_buffer("ix"))

        assert result["ok"]
        assert "ix" not in rager._rag_indexes


class TestIndexStatus:
    async def test_creation_writes_empty_status(self, rager, fake_embed):
        await rager.create_buffer(_config_buffer("ix"), text=_config("docs:.*"))

        status = rager.get_buffer("rag:ix:status")
        assert status is not None
        obj = json.loads(status.get_text())
        assert obj["buffers"] == 0
        assert obj["chunks"] == 0
        assert obj["view_queries"] == 0

    async def test_status_tracks_indexed_buffers(self, rager, fake_embed):
        await rager.create_buffer(_config_buffer("ix"), text=_config("docs:.*"))

        await rager.create_buffer("docs:x", text="content x")
        await rager.create_buffer("docs:y", text="content y")

        obj = json.loads(rager.get_buffer("rag:ix:status").get_text())
        assert obj["buffers"] == 2
        assert obj["chunks"] == 2

        await rager.drop_buffer("docs:x")
        obj = json.loads(rager.get_buffer("rag:ix:status").get_text())
        assert obj["buffers"] == 1

    async def test_index_never_indexes_own_buffers(self, rager, fake_embed):
        """The wildcard pattern would match the index's own buffers -- the guard
        must keep them out, or the status write feeds back into the index."""
        await rager.create_buffer(_config_buffer("ix"), text=_config(".*"))

        labels = set(rager._rag_indexes["ix"].labels_to_ids.keys())
        assert all(not label.startswith("rag:ix:") for label in labels)

    async def test_status_dropped_with_index(self, rager, fake_embed):
        await rager.create_buffer(_config_buffer("ix"), text=_config("docs:.*"))

        await rager.drop_buffer(_config_buffer("ix"))

        assert rager.get_buffer("rag:ix:status") is None
