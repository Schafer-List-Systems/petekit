"""Unit tests for WhisperRAGer -- the !query_rag built-in whisperer action."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from peteos import agentic_object, AgenticObject
from petekit.text.buffer_manager import BufferManager
from petekit.productivity.whisper_rager import WhisperRAGer


@pytest.fixture
def fake_embed(monkeypatch):
    """Pin the embedding probe to a fixed 3-dim vector -- no external API."""
    monkeypatch.setattr(
        "petekit.productivity.rager._embed",
        lambda rager, index, text: {"ok": True, "vector": [0.1, 0.2, 0.3]},
    )


@pytest.fixture
async def wr(fake_embed):
    return WhisperRAGer()


def _action(wr):
    return wr._built_in_actions["query_rag"]


class TestConstruction:
    def test_doc_buffer_seeded(self, wr):
        assert wr.get_buffer("doc/whisper_rager") is not None

    def test_query_rag_action_registered(self, wr):
        assert "query_rag" in wr._built_in_actions


class TestQueryRagAction:
    async def test_missing_index_returns_none(self, wr):
        action = _action(wr)

        result = await action({"content": [{"type": "text", "text": "question"}]}, {})

        assert result is None

    async def test_empty_query_text_returns_empty_string(self, wr):
        action = _action(wr)

        result = await action({"content": [{"type": "text", "text": ""}]}, {"index": "ix"})

        assert result == ""

    async def test_unconfigured_index_returns_none(self, wr):
        action = _action(wr)

        result = await action(
            {"content": [{"type": "text", "text": "question"}]},
            {"index": "no_such_index"},
        )

        assert result is None

    async def test_configured_empty_index_returns_none(self, wr):
        config = json.dumps({
            "embedding": {"via": "api", "model": "test-model"},
            "buffer_pattern": "docs:*",
        })
        await wr.create_buffer("rag:ix:config", text=config)
        action = _action(wr)

        result = await action(
            {"content": [{"type": "text", "text": "question"}]},
            {"index": "ix"},
        )

        # The empty index yields no matches -- nothing to inject.
        assert result is None
