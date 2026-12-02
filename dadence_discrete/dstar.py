"""Incremental, obstacle-blind D* Lite on a complete cardinal grid."""

from __future__ import annotations

import heapq
import math
from typing import Dict, Iterable, List, Mapping, Tuple

from .grid import Cell, DirectedEdge, cardinal_neighbors, in_bounds, manhattan


EPS = 1e-9
INF = float("inf")


class _PriorityQueue:
    """Lazy-invalidated lexicographic priority queue."""

    def __init__(self) -> None:
        self.heap: List[Tuple[float, float, int, Cell]] = []
        self.current: Dict[Cell, Tuple[float, float, int]] = {}
        self.counter = 0

    def put(self, cell: Cell, key: Tuple[float, float]) -> None:
        self.counter += 1
        item = (float(key[0]), float(key[1]), self.counter)
        self.current[cell] = item
        heapq.heappush(self.heap, (item[0], item[1], item[2], cell))

    def remove(self, cell: Cell) -> None:
        self.current.pop(cell, None)

    def _discard_stale(self) -> None:
        while self.heap:
            key1, key2, version, cell = self.heap[0]
            if self.current.get(cell) == (key1, key2, version):
                return
            heapq.heappop(self.heap)

    def top_key(self) -> Tuple[float, float]:
        self._discard_stale()
        if not self.heap:
            return (INF, INF)
        return (self.heap[0][0], self.heap[0][1])

    def pop(self) -> Tuple[Tuple[float, float], Cell]:
        self._discard_stale()
        if not self.heap:
            raise KeyError("priority queue is empty")
        key1, key2, version, cell = heapq.heappop(self.heap)
        if self.current.get(cell) == (key1, key2, version):
            del self.current[cell]
        return (key1, key2), cell


class DStarLite:
    """Incremental directed-cost D* Lite over the complete grid graph.

    The constructor intentionally receives no obstacle cells.  Every edge
    begins with unit cost; the collision-controller memory supplies later
    private or shared cost updates.
    """

    def __init__(self, size: int, start: Cell, goal: Cell) -> None:
        if size < 1:
            raise ValueError("D* Lite grid size must be positive")
        for name, cell in (("start", start), ("goal", goal)):
            if not in_bounds(cell, size):
                raise ValueError(f"D* Lite {name} is outside the grid: {cell}")

        self.size = int(size)
        self.start = start
        self.last_start = start
        self.goal = goal
        self.km = 0.0
        self.cells = tuple(
            (x, y) for x in range(self.size) for y in range(self.size)
        )
        self.g = {cell: INF for cell in self.cells}
        self.rhs = {cell: INF for cell in self.cells}
        self.rhs[self.goal] = 0.0
        self.cost_overrides: Dict[DirectedEdge, float] = {}
        self.queue = _PriorityQueue()
        self.queue.put(self.goal, self.calculate_key(self.goal))
        self.expansions = 0
        self.compute_calls = 0
        self.compute_shortest_path()

    def neighbors(self, cell: Cell) -> Tuple[Cell, ...]:
        return cardinal_neighbors(cell, self.size)

    def cost(self, source: Cell, target: Cell) -> float:
        if target not in self.neighbors(source):
            return INF
        return self.cost_overrides.get((source, target), 1.0)

    def calculate_key(self, cell: Cell) -> Tuple[float, float]:
        value = min(self.g[cell], self.rhs[cell])
        return (value + manhattan(self.start, cell) + self.km, value)

    def update_vertex(self, cell: Cell) -> None:
        if cell != self.goal:
            self.rhs[cell] = min(
                (
                    self.cost(cell, neighbor) + self.g[neighbor]
                    for neighbor in self.neighbors(cell)
                ),
                default=INF,
            )
        self.queue.remove(cell)
        if not math.isclose(
            self.g[cell],
            self.rhs[cell],
            rel_tol=0.0,
            abs_tol=EPS,
        ):
            self.queue.put(cell, self.calculate_key(cell))

    def compute_shortest_path(self) -> int:
        before = self.expansions
        self.compute_calls += 1
        while (
            self.queue.top_key() < self.calculate_key(self.start)
            or not math.isclose(
                self.rhs[self.start],
                self.g[self.start],
                rel_tol=0.0,
                abs_tol=EPS,
            )
        ):
            old_key, cell = self.queue.pop()
            new_key = self.calculate_key(cell)
            if old_key < new_key:
                self.queue.put(cell, new_key)
            elif self.g[cell] > self.rhs[cell]:
                self.g[cell] = self.rhs[cell]
                for predecessor in self.neighbors(cell):
                    self.update_vertex(predecessor)
            else:
                self.g[cell] = INF
                self.update_vertex(cell)
                for predecessor in self.neighbors(cell):
                    self.update_vertex(predecessor)
            self.expansions += 1
        return self.expansions - before

    def set_edge_cost(self, source: Cell, target: Cell, cost: float) -> None:
        if target not in self.neighbors(source):
            raise ValueError(f"Not a cardinal grid edge: {source}->{target}")
        if not (math.isclose(cost, 1.0, abs_tol=EPS) or cost == INF):
            raise ValueError("Only unit-cost or blocked edges are supported")
        if math.isclose(cost, 1.0, abs_tol=EPS):
            self.cost_overrides.pop((source, target), None)
        else:
            self.cost_overrides[(source, target)] = INF
        self.update_vertex(source)

    def apply_edge_updates(
        self,
        updates: Iterable[Tuple[Cell, Cell, float]],
    ) -> int:
        for source, target, cost in updates:
            self.set_edge_cost(source, target, cost)
        return self.compute_shortest_path()

    def move_start(self, new_start: Cell) -> int:
        if new_start not in self.g:
            raise ValueError(f"D* Lite start is outside the grid: {new_start}")
        if new_start != self.start:
            self.km += manhattan(self.last_start, new_start)
            self.last_start = new_start
            self.start = new_start
        return self.compute_shortest_path()

    @property
    def path_cost(self) -> float:
        return float(self.g[self.start])

    def next_step(self) -> Cell | None:
        if self.start == self.goal:
            return None
        candidates = []
        for neighbor in self.neighbors(self.start):
            total = self.cost(self.start, neighbor) + self.g[neighbor]
            candidates.append((total, -neighbor[0], -neighbor[1], neighbor))
        best = min(candidates, default=(INF, 0, 0, self.start))
        if math.isinf(best[0]):
            return None
        return best[3]

    def path(self, max_length: int | None = None) -> List[Cell]:
        limit = max_length or len(self.cells) + 1
        result = [self.start]
        current = self.start
        seen = {current}
        for _ in range(limit):
            if current == self.goal:
                return result
            candidates = []
            for neighbor in self.neighbors(current):
                total = self.cost(current, neighbor) + self.g[neighbor]
                candidates.append((total, -neighbor[0], -neighbor[1], neighbor))
            best = min(candidates, default=(INF, 0, 0, current))
            if math.isinf(best[0]) or best[3] in seen:
                return result
            current = best[3]
            result.append(current)
            seen.add(current)
        return result


def bfs_distance(
    size: int,
    start: Cell,
    goal: Cell,
    blocked_edges: Mapping[DirectedEdge, float] | None = None,
    obstacle_cells: frozenset[Cell] | None = None,
) -> float:
    """Reference shortest distance for tests and map validation only."""

    blocked_edges = blocked_edges or {}
    obstacle_cells = obstacle_cells or frozenset()
    if start in obstacle_cells or goal in obstacle_cells:
        return INF
    queue = [(start, 0)]
    visited = {start}
    for cell, distance in queue:
        if cell == goal:
            return float(distance)
        for neighbor in cardinal_neighbors(cell, size):
            if neighbor in obstacle_cells:
                continue
            if math.isinf(blocked_edges.get((cell, neighbor), 1.0)):
                continue
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))
    return INF


__all__ = ["DStarLite", "EPS", "INF", "bfs_distance"]
