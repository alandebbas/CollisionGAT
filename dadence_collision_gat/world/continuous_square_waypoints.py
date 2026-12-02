"""Deterministic continuous waypoints around axis-aligned square obstacles.

The planner is deliberately independent of CollisionGAT and the benchmark
runtime.  It searches a four-connected continuous lattice, treating the mover
as a disc, and then greedily removes lattice points only when the replacement
segment remains collision-clear.  Equal-cost A* choices and smoothing choices
are resolved in a fixed order, so identical inputs produce identical routes.

Obstacle clearance uses the Euclidean distance between the mover's center
segment and each closed square.  Thus square corners retain the correct rounded
clearance boundary for a circular agent; the squares are not approximated by
axis-expanded boxes.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


Point = tuple[float, float]
GridNode = tuple[int, int]

# Fixed neighbor order and insertion-order heap ties make A* reproducible.
_CARDINAL_OFFSETS: tuple[GridNode, ...] = (
    (0, 1),
    (1, 0),
    (-1, 0),
    (0, -1),
)
_EPS = 1.0e-12


class NoSquareWaypointPathError(ValueError):
    """Raised when the requested lattice contains no collision-clear route."""


@dataclass(frozen=True, slots=True)
class SquareObstacle:
    """One closed axis-aligned square in continuous ``(x, y)`` coordinates."""

    center: Point
    half_size: float

    def __post_init__(self) -> None:
        center = _point(self.center, name="obstacle center")
        half_size = float(self.half_size)
        if not math.isfinite(half_size) or half_size < 0.0:
            raise ValueError("obstacle half_size must be finite and nonnegative")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "half_size", half_size)


ObstacleInput = SquareObstacle | Mapping[str, object]


def _point(value: Sequence[float], *, name: str) -> Point:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError(f"{name} coordinates must be finite")
    return x, y


def _square(value: ObstacleInput) -> SquareObstacle:
    if isinstance(value, SquareObstacle):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("obstacles must be SquareObstacle values or mappings")
    try:
        center = value["center"]
        half_size = value["half_size"]
    except KeyError as error:
        raise ValueError(
            "obstacle mappings require 'center' and 'half_size'"
        ) from error
    if not isinstance(center, Sequence):
        raise ValueError("obstacle center must be a coordinate sequence")
    return SquareObstacle(
        center=_point(center, name="obstacle center"),
        half_size=float(half_size),
    )


def _point_box_distance(
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    outside = np.maximum(np.maximum(lower - point, point - upper), 0.0)
    return float(np.linalg.norm(outside))


def _point_segment_distance(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    direction = end - start
    squared_length = float(np.dot(direction, direction))
    if squared_length <= _EPS:
        return float(np.linalg.norm(point - start))
    parameter = float(np.dot(point - start, direction)) / squared_length
    parameter = min(1.0, max(0.0, parameter))
    closest = start + parameter * direction
    return float(np.linalg.norm(point - closest))


def _segment_intersects_closed_box(
    start: np.ndarray,
    end: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> bool:
    """Return whether one closed segment intersects one closed AABB."""

    direction = end - start
    minimum_parameter = 0.0
    maximum_parameter = 1.0
    for axis in range(2):
        if abs(float(direction[axis])) <= _EPS:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        first = float((lower[axis] - start[axis]) / direction[axis])
        second = float((upper[axis] - start[axis]) / direction[axis])
        minimum_parameter = max(minimum_parameter, min(first, second))
        maximum_parameter = min(maximum_parameter, max(first, second))
        if minimum_parameter > maximum_parameter:
            return False
    return True


def minimum_segment_square_distance(
    start: Sequence[float],
    end: Sequence[float],
    obstacle: ObstacleInput,
) -> float:
    """Return the exact distance between a segment and a closed square."""

    start_array = np.asarray(_point(start, name="segment start"), dtype=float)
    end_array = np.asarray(_point(end, name="segment end"), dtype=float)
    square = _square(obstacle)
    center = np.asarray(square.center, dtype=float)
    lower = center - square.half_size
    upper = center + square.half_size
    if _segment_intersects_closed_box(start_array, end_array, lower, upper):
        return 0.0

    distances = [
        _point_box_distance(start_array, lower, upper),
        _point_box_distance(end_array, lower, upper),
    ]
    for x in (lower[0], upper[0]):
        for y in (lower[1], upper[1]):
            corner = np.asarray((x, y), dtype=float)
            distances.append(
                _point_segment_distance(corner, start_array, end_array)
            )
    return min(distances)


def segment_has_square_clearance(
    start: Sequence[float],
    end: Sequence[float],
    obstacles: Sequence[ObstacleInput],
    agent_radius: float,
    world_size: float,
    *,
    safety_margin: float = 1.0e-6,
) -> bool:
    """Return whether a circular mover may traverse a segment safely.

    The full disc must remain inside the square world.  Touching an obstacle's
    closed collision boundary is rejected.  ``safety_margin`` makes planned
    segments strictly clear despite floating-point roundoff.
    """

    start_point = _point(start, name="segment start")
    end_point = _point(end, name="segment end")
    radius = float(agent_radius)
    side = float(world_size)
    margin = float(safety_margin)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("agent_radius must be finite and nonnegative")
    if not math.isfinite(side) or side <= 0.0:
        raise ValueError("world_size must be finite and positive")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("safety_margin must be finite and nonnegative")

    required = radius + margin
    for point in (start_point, end_point):
        if not (
            required <= point[0] <= side - required
            and required <= point[1] <= side - required
        ):
            return False
    return all(
        minimum_segment_square_distance(start_point, end_point, obstacle)
        > required
        for obstacle in obstacles
    )


def _aligned_node(point: Point, resolution: float, *, name: str) -> GridNode:
    indices = tuple(int(round(coordinate / resolution)) for coordinate in point)
    reconstructed = tuple(index * resolution for index in indices)
    if any(
        not math.isclose(
            coordinate,
            lattice_coordinate,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for coordinate, lattice_coordinate in zip(point, reconstructed)
    ):
        raise ValueError(
            f"{name} must align with grid_resolution={resolution:g}"
        )
    return indices[0], indices[1]


def _node_point(node: GridNode, resolution: float) -> Point:
    return node[0] * resolution, node[1] * resolution


def plan_square_obstacle_waypoints(
    start: Sequence[float],
    goal: Sequence[float],
    obstacles: Sequence[ObstacleInput],
    agent_radius: float,
    world_size: float,
    *,
    grid_resolution: float = 0.5,
    safety_margin: float = 1.0e-6,
) -> list[Point]:
    """Plan deterministic collision-clear continuous waypoints.

    ``start`` and ``goal`` must lie on the requested lattice.  Existing 25x25
    synthetic scenarios use half-cell centers and therefore align with the
    default ``0.5`` resolution.  The returned list always includes the exact
    start and goal, and every consecutive segment passes
    :func:`segment_has_square_clearance`.
    """

    start_point = _point(start, name="start")
    goal_point = _point(goal, name="goal")
    squares = tuple(_square(obstacle) for obstacle in obstacles)
    radius = float(agent_radius)
    side = float(world_size)
    resolution = float(grid_resolution)
    margin = float(safety_margin)
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("grid_resolution must be finite and positive")

    start_node = _aligned_node(start_point, resolution, name="start")
    goal_node = _aligned_node(goal_point, resolution, name="goal")
    if not segment_has_square_clearance(
        start_point,
        start_point,
        squares,
        radius,
        side,
        safety_margin=margin,
    ):
        raise ValueError("start does not have circular-agent clearance")
    if not segment_has_square_clearance(
        goal_point,
        goal_point,
        squares,
        radius,
        side,
        safety_margin=margin,
    ):
        raise ValueError("goal does not have circular-agent clearance")
    if start_node == goal_node:
        return [start_point]
    if segment_has_square_clearance(
        start_point,
        goal_point,
        squares,
        radius,
        side,
        safety_margin=margin,
    ):
        return [start_point, goal_point]

    minimum_index = int(math.ceil((radius + margin) / resolution))
    maximum_index = int(math.floor((side - radius - margin) / resolution))

    def node_is_in_world(node: GridNode) -> bool:
        return (
            minimum_index <= node[0] <= maximum_index
            and minimum_index <= node[1] <= maximum_index
        )

    def edge_is_clear(left: GridNode, right: GridNode) -> bool:
        return segment_has_square_clearance(
            _node_point(left, resolution),
            _node_point(right, resolution),
            squares,
            radius,
            side,
            safety_margin=margin,
        )

    def heuristic(node: GridNode) -> int:
        return abs(node[0] - goal_node[0]) + abs(node[1] - goal_node[1])

    frontier: list[tuple[int, int, int, GridNode]] = []
    insertion_order = 0
    heapq.heappush(frontier, (heuristic(start_node), 0, 0, start_node))
    cost: dict[GridNode, int] = {start_node: 0}
    predecessor: dict[GridNode, GridNode | None] = {start_node: None}

    while frontier:
        _, queued_cost, _, current = heapq.heappop(frontier)
        if queued_cost != cost[current]:
            continue
        if current == goal_node:
            break
        for dx, dy in _CARDINAL_OFFSETS:
            neighbor = current[0] + dx, current[1] + dy
            if not node_is_in_world(neighbor) or not edge_is_clear(
                current,
                neighbor,
            ):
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

    if goal_node not in predecessor:
        raise NoSquareWaypointPathError(
            f"no collision-clear lattice path from {start_point} to "
            f"{goal_point}"
        )

    reversed_nodes: list[GridNode] = []
    current: GridNode | None = goal_node
    while current is not None:
        reversed_nodes.append(current)
        current = predecessor[current]
    raw_points = [
        _node_point(node, resolution) for node in reversed(reversed_nodes)
    ]

    waypoints = [raw_points[0]]
    anchor_index = 0
    while anchor_index < len(raw_points) - 1:
        candidate_index = len(raw_points) - 1
        while candidate_index > anchor_index + 1:
            if segment_has_square_clearance(
                raw_points[anchor_index],
                raw_points[candidate_index],
                squares,
                radius,
                side,
                safety_margin=margin,
            ):
                break
            candidate_index -= 1
        next_point = raw_points[candidate_index]
        if not segment_has_square_clearance(
            raw_points[anchor_index],
            next_point,
            squares,
            radius,
            side,
            safety_margin=margin,
        ):
            raise AssertionError("A* produced a segment without clearance")
        waypoints.append(next_point)
        anchor_index = candidate_index

    return waypoints


__all__ = [
    "NoSquareWaypointPathError",
    "SquareObstacle",
    "minimum_segment_square_distance",
    "plan_square_obstacle_waypoints",
    "segment_has_square_clearance",
]
