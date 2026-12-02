"""Cardinal-grid types and deterministic geometry helpers."""

from __future__ import annotations

from typing import Iterable, List, Tuple


Cell = Tuple[int, int]
DirectedEdge = Tuple[Cell, Cell]


def in_bounds(cell: Cell, size: int) -> bool:
    """Return whether ``cell`` belongs to a square ``size`` by ``size`` grid."""

    return 0 <= cell[0] < size and 0 <= cell[1] < size


def cell_list(cells: Iterable[Cell]) -> List[List[int]]:
    """Convert immutable cells to a JSON-friendly representation."""

    return [[int(cell[0]), int(cell[1])] for cell in cells]


def edge_payload(edge: DirectedEdge) -> List[List[int]]:
    """Convert one directed edge to a JSON-friendly representation."""

    return cell_list(edge)


def manhattan(left: Cell, right: Cell) -> float:
    return float(abs(left[0] - right[0]) + abs(left[1] - right[1]))


def cardinal_neighbors(cell: Cell, size: int) -> Tuple[Cell, ...]:
    """Return in-bounds four-connected neighbors in deterministic order."""

    x, y = cell
    result = []
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        neighbor = (x + dx, y + dy)
        if in_bounds(neighbor, size):
            result.append(neighbor)
    return tuple(result)


def incident_directed_edges(cell: Cell, size: int) -> Tuple[DirectedEdge, ...]:
    """Return every incoming and outgoing edge incident to ``cell``.

    A learned obstacle is a blocked *cell*, rather than only a rejected
    approach direction.  Removing both directions makes every agent's graph
    agree that the cell cannot be traversed from any side.
    """

    edges = []
    for neighbor in cardinal_neighbors(cell, size):
        edges.append((cell, neighbor))
        edges.append((neighbor, cell))
    return tuple(edges)


def is_cardinal_edge(edge: DirectedEdge, size: int) -> bool:
    source, target = edge
    return in_bounds(source, size) and target in cardinal_neighbors(source, size)


__all__ = [
    "Cell",
    "DirectedEdge",
    "cardinal_neighbors",
    "cell_list",
    "edge_payload",
    "in_bounds",
    "incident_directed_edges",
    "is_cardinal_edge",
    "manhattan",
]
