"""Unit tests for PetriNetor -- places, transitions, and automatic token flow."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.graph.petri import PetriNetor, transition_can_fire


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise TimeoutError("condition not met in time")
        await asyncio.sleep(0.02)


def _tokens(petri, place: str) -> int:
    return json.loads(petri.get_buffer(f"{place}[node][petri]").get_text())["tokens"]


async def _build_net_skeleton(petri):
    """Origin buffers and grapher nodes for src -> t1 -> dst."""
    await petri.create_buffer("src", text="place src")
    await petri.create_buffer("t1", text="transition t1")
    await petri.create_buffer("dst", text="place dst")
    await petri.create_buffer("src[node]", text=json.dumps({"successors": {"t1": ""}}))
    await petri.create_buffer("t1[node]", text=json.dumps({"successors": {"dst": ""}}))
    await petri.create_buffer("dst[node]", text="{}")


async def _build_place(petri, name: str, tokens: int) -> None:
    result = await petri.create_buffer(
        f"{name}[node][petri]",
        text=json.dumps({"type": "place", "tokens": tokens}),
    )
    assert result["ok"]


@pytest.fixture
def petri():
    return PetriNetor()


class TestPlaceValidation:
    async def test_missing_tokens_rejected(self, petri):
        await _build_net_skeleton(petri)

        result = await petri.create_buffer("src[node][petri]", text=json.dumps({"type": "place"}))

        assert not result["ok"]
        assert "tokens" in result["error"]

    async def test_non_integer_tokens_rejected(self, petri):
        await _build_net_skeleton(petri)

        result = await petri.create_buffer("src[node][petri]", text=json.dumps({"type": "place", "tokens": "two"}))

        assert not result["ok"]
        assert "tokens" in result["error"]

    async def test_missing_type_rejected(self, petri):
        await _build_net_skeleton(petri)

        result = await petri.create_buffer("src[node][petri]", text=json.dumps({"tokens": 1}))

        assert not result["ok"]

    async def test_valid_place_accepted(self, petri):
        await _build_net_skeleton(petri)

        result = await petri.create_buffer("src[node][petri]", text=json.dumps({"type": "place", "tokens": 2}))

        assert result["ok"]


class TestTransitionValidation:
    async def test_transition_before_places_rejected(self, petri):
        # The predecessor place has no petri config yet -- the transition cannot validate.
        await _build_net_skeleton(petri)

        result = await petri.create_buffer(
            "t1[node][petri]",
            text=json.dumps({"type": "transition", "consume": {"src": 1}, "produce": {"dst": 1}}),
        )

        assert not result["ok"]

    async def test_consume_must_reference_predecessors(self, petri):
        await _build_net_skeleton(petri)
        await _build_place(petri, "src", 2)
        await _build_place(petri, "dst", 0)

        result = await petri.create_buffer(
            "t1[node][petri]",
            text=json.dumps({"type": "transition", "consume": {"dst": 1}}),
        )

        assert not result["ok"]
        assert "not a registered predecessor" in result["error"]

    async def test_produce_must_reference_successors(self, petri):
        await _build_net_skeleton(petri)
        await _build_place(petri, "src", 2)
        await _build_place(petri, "dst", 0)

        result = await petri.create_buffer(
            "t1[node][petri]",
            text=json.dumps({"type": "transition", "consume": {"src": 1}, "produce": {"src": 1}}),
        )

        assert not result["ok"]
        assert "not a registered successor" in result["error"]

    async def test_valid_transition_accepted(self, petri):
        await _build_net_skeleton(petri)
        await _build_place(petri, "src", 2)
        await _build_place(petri, "dst", 0)

        result = await petri.create_buffer(
            "t1[node][petri]",
            text=json.dumps({"type": "transition", "consume": {"src": 1}, "produce": {"dst": 1}}),
        )

        assert result["ok"]


class TestTokenFlow:
    async def test_eligible_transition_fires_until_drained(self, petri):
        await _build_net_skeleton(petri)
        await _build_place(petri, "src", 2)
        await _build_place(petri, "dst", 0)

        result = await petri.create_buffer(
            "t1[node][petri]",
            text=json.dumps({"type": "transition", "consume": {"src": 1}, "produce": {"dst": 1}}),
        )
        assert result["ok"]

        # The transition re-activates while eligible: two firings drain src and fill dst.
        await _wait_until(lambda: _tokens(petri, "dst") == 2)
        assert _tokens(petri, "src") == 0
        assert transition_can_fire(petri, "t1") is False

    async def test_can_fire_unknown_node_is_error(self, petri):
        assert "not a registered transition" in transition_can_fire(petri, "missing")
