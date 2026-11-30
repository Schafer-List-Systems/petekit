#!/usr/bin/env python3
"""Resolve the canonical base order for the petekit class hierarchy.

Nodes: the AgenticObject subclasses of the petekit package.
Precedence: a class precedes the classes that inherit from it.

Kahn's algorithm resolves the order: the most derived classes first, then
their bases, such that every class appears before the classes that inherit
from it -- matching the MRO convention.
"""

import collections
import sys

sys.path.insert(0, ".")

from peteos import AgenticObject
import petekit


def collect_classes() -> dict[str, type]:
    """Collect every AgenticObject subclass reachable from the petekit package."""
    classes: dict[str, type] = {}

    def walk(cls: type) -> None:
        if cls.__name__ in classes:
            return
        classes[cls.__name__] = cls
        for base in cls.__bases__:
            walk(base)

    for name in dir(petekit):
        obj = getattr(petekit, name)
        if isinstance(obj, type) and issubclass(obj, AgenticObject):
            walk(obj)
    return classes


def resolve_order(classes: dict[str, type]) -> list[str]:
    """Run Kahn's algorithm over the inheritance precedence graph.

    Each class precedes the classes that inherit from it: the precedence
    edges point from the subclass to its bases. Nodes with no incoming
    edges (the most derived classes) come first; each resolved class then
    unlocks the classes it inherits from.
    """
    # The precedence edges: subclass -> its direct bases.
    successors: dict[str, set[str]] = {}
    for name, cls in classes.items():
        successors[name] = {base.__name__ for base in cls.__bases__}

    # The in-degree: the number of subclasses per class.
    in_degree = {name: 0 for name in classes}
    for bases in successors.values():
        for base in bases:
            in_degree[base] += 1

    # Kahn's algorithm: peel classes with no subclasses.
    queue = collections.deque(
        sorted(name for name, degree in in_degree.items() if degree == 0)
    )
    order: list[str] = []
    while queue:
        name = queue.popleft()
        order.append(name)
        for base in classes[name].__bases__:
            in_degree[base.__name__] -= 1
            if in_degree[base.__name__] == 0:
                queue.append(base.__name__)

    # A circular dependency would leave classes unresolved.
    if len(order) != len(classes):
        unresolved = sorted(set(classes) - set(order))
        raise RuntimeError(f"circular inheritance dependencies: {unresolved}")
    return order


def main() -> None:
    classes = collect_classes()
    order = resolve_order(classes)
    print("Resolved base order:")
    for name in order:
        print(f"  {name}")


if __name__ == "__main__":
    main()
