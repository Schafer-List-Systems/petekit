"""Kahn's algorithm -- order nodes so every node follows its declared dependencies."""

from __future__ import annotations

from typing import Any

from peteos.utils import get_logger

_logger = get_logger(__name__)


def kahn_order_dependencies(
    nodes: dict[str, dict[str, Any]],
    edges: dict[str, set[str]],
    tag: str,
) -> list[tuple[str, dict[str, Any]]]:
    """Order the nodes so every node follows its declared dependencies.

    Returns (name, meta) pairs in emission order -- a node is emitted once
    every dependency in its edge set has been emitted. Equal-timestamp ties
    resolve oldest first, reading the ``created_at`` key from each node's
    meta -- the caller's meta must carry it. An edge to a name outside the
    node set can never be satisfied and drains its holder last, with a loud
    log tagged by ``tag``.
    """
    # Count each node's outstanding dependencies and index who waits on whom --
    # emitting a node then decrements its waiters in constant time.
    in_degree = {name: len(deps) for name, deps in edges.items()}
    dependents: dict[str, list[str]] = {}
    for name, deps in edges.items():
        for dep in deps:
            dependents.setdefault(dep, []).append(name)

    # Seed the ready pool -- dependency-free nodes are available immediately.
    ready_pool = [name for name, count in in_degree.items() if count == 0]
    ordered: list[tuple[str, dict[str, Any]]] = []

    # Emit wave by wave -- each wave takes every currently ready node, oldest first, and unlocks the next one.
    while ready_pool:
        ready_pool.sort(key=lambda name: nodes[name]["created_at"])
        wave = ready_pool
        ready_pool = []

        # Emit the wave -- every emission decrements its waiters, and a counter hitting zero joins the next wave.
        for name in wave:
            del in_degree[name]
            ordered.append((name, nodes[name]))
            for dependent in dependents.get(name, []):
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    ready_pool.append(dependent)

    # Drain unsatisfiable remainders last, oldest first -- stale edges and declared cycles can never become ready.
    pending = sorted(in_degree, key=lambda name: nodes[name]["created_at"])
    if pending:
        _logger.warning(
            f"[{tag}] dependency drain: {len(pending)} nodes with "
            f"unsatisfiable or cyclic dependencies emitted last: {pending[:10]}"
        )
        for name in pending:
            ordered.append((name, nodes[name]))

    return ordered
