"""Deterministic map-to-waypoint planning for continuous demonstrations.

The occupancy map is a two-dimensional array indexed as ``free_mask[y, x]``;
truthy cells are free and false cells are obstacles.  Planning first finds a
shortest four-connected cell path.  It then removes unnecessary cell centers
only when the straight segment retains conservative clearance for a circular
agent.

This module proposes waypoints only.  CollisionGAT remains responsible for
validating every nontrivial continuous action before it is committed; a lone
mover with no attainable obstacle sender is analytically source-free.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

import numpy as np


Cell = tuple[int, int]
Point = tuple[float, float]

# Fixed order makes equal-length shortest-path choices reproducible.
_CARDINAL_OFFSETS: tuple[Cell, ...] = (
    (0, 1),
    (1, 0),
    (-1, 0),
    (0, -1),
)


class NoWaypointPathError(ValueError):
    """Raised when no route with the requested disc clearance exists."""


def _free_array(free_mask: object) -> np.ndarray:
    free = np.asarray(free_mask, dtype=bool)
    if free.ndim != 2 or free.shape[0] == 0 or free.shape[1] == 0:
        raise ValueError("free_mask must be a nonempty two-dimensional array")
    return free


def _cell(value: Sequence[int], *, name: str) -> Cell:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    x, y = value
    if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
        raise ValueError(f"{name} coordinates must be integers")
    if int(x) != x or int(y) != y:
        raise ValueError(f"{name} coordinates must be integers")
    return int(x), int(y)


def _validate_endpoint(free: np.ndarray, cell: Cell, *, name: str) -> None:
    x, y = cell
    height, width = free.shape
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"{name} {cell} lies outside the occupancy map")
    if not bool(free[y, x]):
        raise ValueError(f"{name} {cell} is an obstacle cell")


def cell_center(cell: Sequence[int]) -> Point:
    """Return the continuous center of an ``(x, y)`` unit grid cell."""

    x, y = _cell(cell, name="cell")
    return float(x) + 0.5, float(y) + 0.5


def cardinal_shortest_path(
    free_mask: object,
    start_cell: Sequence[int],
    goal_cell: Sequence[int],
) -> list[Cell]:
    """Return one deterministic shortest four-connected free-cell path."""

    free = _free_array(free_mask)
    start = _cell(start_cell, name="start_cell")
    goal = _cell(goal_cell, name="goal_cell")
    _validate_endpoint(free, start, name="start_cell")
    _validate_endpoint(free, goal, name="goal_cell")
    if start == goal:
        return [start]

    def heuristic(cell: Cell) -> int:
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    # The insertion counter resolves every remaining heap tie deterministically.
    frontier: list[tuple[int, int, int, Cell]] = []
    insertion_order = 0
    heapq.heappush(frontier, (heuristic(start), 0, insertion_order, start))
    cost: dict[Cell, int] = {start: 0}
    predecessor: dict[Cell, Cell | None] = {start: None}
    height, width = free.shape

    while frontier:
        _, queued_cost, _, current = heapq.heappop(frontier)
        if queued_cost != cost[current]:
            continue
        if current == goal:
            break

        for dx, dy in _CARDINAL_OFFSETS:
            neighbor = current[0] + dx, current[1] + dy
            x, y = neighbor
            if not (0 <= x < width and 0 <= y < height and bool(free[y, x])):
                continue
            candidate_cost = queued_cost + 1
            if candidate_cost >= cost.get(neighbor, math.inf):
                continue
            cost[neighbor] = candidate_cost
            predecessor[neighbor] = current
            insertion_order += 1
            heapq.heappush(
                frontier,
                (
                    candidate_cost + heuristic(neighbor),
                    candidate_cost,
                    insertion_order,
                    neighbor,
                ),
            )

    if goal not in predecessor:
        raise NoWaypointPathError(
            f"no four-connected free-cell path from {start} to {goal}"
        )

    reversed_path: list[Cell] = []
    current: Cell | None = goal
    while current is not None:
        reversed_path.append(current)
        current = predecessor[current]
    return list(reversed(reversed_path))


def _segment_intersects_closed_box(
    start: np.ndarray,
    end: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> bool:
    """Closed segment versus closed axis-aligned box using the slab test."""

    direction = end - start
    t_min = 0.0
    t_max = 1.0
    epsilon = 1e-12
    for axis in range(2):
        if abs(float(direction[axis])) <= epsilon:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        first = float((lower[axis] - start[axis]) / direction[axis])
        second = float((upper[axis] - start[axis]) / direction[axis])
        t_min = max(t_min, min(first, second))
        t_max = min(t_max, max(first, second))
        if t_min > t_max:
            return False
    return True


def segment_has_disc_clearance(
    free_mask: object,
    start: Sequence[float],
    end: Sequence[float],
    radius: float,
    *,
    safety_margin: float = 1e-9,
) -> bool:
    """Return whether a disc center may traverse a segment conservatively.

    Each obstacle cell is expanded by ``radius + safety_margin`` in both axes.
    This square expansion is conservative at corners for a circular mover.  The
    world boundary is treated the same way, so the complete disc stays inside
    the map.
    """

    free = _free_array(free_mask)
    start_point = np.asarray(start, dtype=float)
    end_point = np.asarray(end, dtype=float)
    if start_point.shape != (2,) or end_point.shape != (2,):
        raise ValueError("start and end must each contain two coordinates")
    radius_value = float(radius)
    margin_value = float(safety_margin)
    if not math.isfinite(radius_value) or radius_value < 0.0:
        raise ValueError("radius must be finite and nonnegative")
    if not math.isfinite(margin_value) or margin_value < 0.0:
        raise ValueError("safety_margin must be finite and nonnegative")
    clearance = radius_value + margin_value

    height, width = free.shape
    world_lower = np.asarray((clearance, clearance), dtype=float)
    world_upper = np.asarray(
        (float(width) - clearance, float(height) - clearance),
        dtype=float,
    )
    if np.any(start_point < world_lower) or np.any(start_point > world_upper):
        return False
    if np.any(end_point < world_lower) or np.any(end_point > world_upper):
        return False

    for y, x in np.argwhere(~free):
        lower = np.asarray((float(x), float(y)), dtype=float) - clearance
        upper = np.asarray((float(x + 1), float(y + 1)), dtype=float) + clearance
        if _segment_intersects_closed_box(start_point, end_point, lower, upper):
            return False
    return True


def plan_smoothed_waypoints(
    free_mask: object,
    start_cell: Sequence[int],
    goal_cell: Sequence[int],
    radius: float,
) -> list[Point]:
    """Plan safe continuous waypoints, including start and goal centers.

    The returned polyline is deterministic.  Greedy smoothing chooses the
    farthest later cell center visible with conservative disc clearance from
    each accepted waypoint.  It never introduces a segment that crosses an
    expanded obstacle cell.
    """

    free = _free_array(free_mask)
    cell_path = cardinal_shortest_path(free, start_cell, goal_cell)
    centers = [cell_center(cell) for cell in cell_path]
    if len(centers) == 1:
        if not segment_has_disc_clearance(free, centers[0], centers[0], radius):
            raise NoWaypointPathError(
                "the requested disc does not fit at the start/goal center"
            )
        return centers

    waypoints = [centers[0]]
    anchor_index = 0
    while anchor_index < len(centers) - 1:
        candidate_index = len(centers) - 1
        while candidate_index > anchor_index:
            if segment_has_disc_clearance(
                free,
                centers[anchor_index],
                centers[candidate_index],
                radius,
            ):
                break
            candidate_index -= 1
        if candidate_index == anchor_index:
            raise NoWaypointPathError(
                "a four-connected cell route exists, but the requested disc "
                "does not have clearance along it"
            )
        waypoints.append(centers[candidate_index])
        anchor_index = candidate_index
    return waypoints


__all__ = [
    "Cell",
    "NoWaypointPathError",
    "Point",
    "cardinal_shortest_path",
    "cell_center",
    "plan_smoothed_waypoints",
    "segment_has_disc_clearance",
]
