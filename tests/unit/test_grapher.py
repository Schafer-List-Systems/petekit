"""Unit tests for Grapher -- directed graphs of nodes stored as [node] option buffers."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.graph.grapher import Grapher, get_node, get_predecessors, get_successors


@pytest.fixture
def grapher():
    return Grapher()


@pytest.fixture
async def two_nodes(grapher):
    """Origin buffers a and b, with a[node] declaring an edge a -> b."""
    await grapher.create_buffer("a", text="node a")
    await grapher.create_buffer("b", text="node b")
    config = json.dumps({"successors": {"b": "label a-to-b"}})
    result = await grapher.create_buffer("a[node]", text=config)
    assert result["ok"]
    return grapher


class TestConstruction:
    def test_doc_buffer_seeded(self, grapher):
        assert grapher.get_buffer("doc/graph") is not None


class TestNodeRegistration:
    async def test_create_registers_node_with_successor(self, two_nodes):
        assert get_node(two_nodes, "a") is not None
        assert get_successors(two_nodes, "a") == {"b"}
        # The successor is a pending placeholder until its own node buffer exists.
        assert get_node(two_nodes, "b").pending is True
        assert get_predecessors(two_nodes, "b") == {"a"}

    async def test_creating_target_node_clears_pending(self, two_nodes):
        await two_nodes.create_buffer("b[node]", text="{}")

        assert get_node(two_nodes, "b").pending is False
        assert get_successors(two_nodes, "b") == set()

    async def test_missing_node_lookups_return_none(self, grapher):
        assert get_node(grapher, "missing") is None
        assert get_predecessors(grapher, "missing") is None
        assert get_successors(grapher, "missing") is None

    async def test_node_without_successors(self, grapher):
        await grapher.create_buffer("solo", text="node solo")

        result = await grapher.create_buffer("solo[node]", text="{}")

        assert result["ok"]
        assert get_successors(grapher, "solo") == set()
        assert get_predecessors(grapher, "solo") == set()


class TestGuards:
    async def test_invalid_json_rejected(self, grapher):
        await grapher.create_buffer("a", text="node a")

        result = await grapher.create_buffer("a[node]", text="not json")

        assert not result["ok"]
        assert "invalid JSON" in result["error"]

    async def test_successors_must_be_dict(self, grapher):
        await grapher.create_buffer("a", text="node a")

        result = await grapher.create_buffer("a[node]", text=json.dumps({"successors": ["b"]}))

        assert not result["ok"]
        assert "must be a dict" in result["error"]

    async def test_unknown_successor_origin_rejected(self, grapher):
        await grapher.create_buffer("a", text="node a")

        result = await grapher.create_buffer("a[node]", text=json.dumps({"successors": {"missing": "label"}}))

        assert not result["ok"]
        assert "unknown origin buffer 'missing'" in result["error"]


class TestEdgeReconciliation:
    async def test_update_removes_and_adds_edges(self, two_nodes):
        await two_nodes.create_buffer("c", text="node c")

        new_config = json.dumps({"successors": {"c": "label a-to-c"}})
        result = await two_nodes.edit_buffer("a[node]", old_string='"b"', new_string='"c"')

        assert result["ok"]
        assert get_successors(two_nodes, "a") == {"c"}
        assert get_predecessors(two_nodes, "c") == {"a"}
        # The removed edge is unlinked on both sides.
        assert get_predecessors(two_nodes, "b") == set()

    async def test_drop_unlinks_both_sides(self, two_nodes):
        await two_nodes.create_buffer("b[node]", text="{}")

        result = await two_nodes.drop_buffer("a[node]")

        assert result["ok"]
        assert get_node(two_nodes, "a") is None
        # b keeps its own node but loses the incoming edge from a.
        assert get_node(two_nodes, "b") is not None
        assert get_predecessors(two_nodes, "b") == set()
