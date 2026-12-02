"""Deterministic deployment-matched exact-swept data generation.

Each generated world is the indivisible split unit.  Several proposal types
are derived from that world so near-duplicate nominal, repair, wait, merge,
crossing, and obstacle-entry graphs can never leak across data splits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..world.continuous_square_waypoints import (
    NoSquareWaypointPathError,
    plan_square_obstacle_waypoints,
)
from .contracts import (
    DATASET_CONTRACT_ID,
    GENERATOR_VERSION,
    GRAPH_CONTRACT_ID,
    SPLIT_VERSION,
    VIEW_AGENT,
    VIEW_OBSTACLE,
)
from .graph import (
    GraphSample,
    Mover,
    ProposalScene,
    SquareSender,
    build_graph,
    exact_swept_labels,
    validate_scene,
)


SPLITS = ("train", "validation", "calibration", "test")
VARIANTS = (
    "route_nominal",
    "route_speed_repair",
    "route_turn_repair",
    "mixed_wait",
    "shared_goal_merge",
    "crossing",
    "obstacle_probe",
    "dense_wall_context",
    "parallel_convoy",
    "mixed_safe_neighborhood",
)
AGENT_RADIUS = 0.22
MAXIMUM_STEP = 1.20


@dataclass(frozen=True)
class SplitFractions:
    train: float = 0.70
    validation: float = 0.10
    calibration: float = 0.10
    test: float = 0.10

    def validate(self) -> None:
        values = asdict(self)
        if any(float(value) < 0.0 for value in values.values()):
            raise ValueError("split fractions must be nonnegative")
        if not math.isclose(sum(values.values()), 1.0, abs_tol=1.0e-12):
            raise ValueError("split fractions must sum to one")


@dataclass(frozen=True)
class DatasetConfig:
    world_groups: int = 1200
    proposals_per_group: int = len(VARIANTS)
    data_seed: int = 20_260_804
    split_seed: int = 73_051
    fractions: SplitFractions = SplitFractions()


@dataclass
class DatasetBundle:
    graphs: dict[str, list[GraphSample]]
    manifest: dict[str, object]

    def assert_group_disjoint(self) -> None:
        owner: dict[str, str] = {}
        for split, graphs in self.graphs.items():
            for graph in graphs:
                previous = owner.setdefault(graph.group_id, split)
                if previous != split:
                    raise ValueError(
                        f"group leakage: {graph.group_id} in {previous} and {split}"
                    )


@dataclass(frozen=True)
class _World:
    group_id: str
    seed: int
    world_size: float
    starts: tuple[tuple[float, float], ...]
    goals: tuple[tuple[float, float], ...]
    assigned_goal_indices: tuple[int, ...]
    obstacles: tuple[SquareSender, ...]
    routes: tuple[tuple[tuple[float, float], ...], ...]
    layout_type: str


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF


def _point_square_distance(
    point: Sequence[float], center: Sequence[float], half_size: float
) -> float:
    delta = np.maximum(
        np.abs(np.asarray(point, dtype=float) - np.asarray(center, dtype=float))
        - float(half_size),
        0.0,
    )
    return float(np.linalg.norm(delta))


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return np.zeros(2, dtype=float) if norm <= 1.0e-12 else vector / norm


def _rotate(vector: np.ndarray, degrees: float) -> np.ndarray:
    radians = math.radians(float(degrees))
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.asarray(
        (
            cosine * vector[0] - sine * vector[1],
            sine * vector[0] + cosine * vector[1],
        ),
        dtype=float,
    )


def _bounded_endpoint(
    current: Sequence[float],
    direction: np.ndarray,
    step: float,
    world_size: float,
    radius: float = AGENT_RADIUS,
) -> tuple[float, float]:
    point = np.asarray(current, dtype=float)
    direction = _unit(np.asarray(direction, dtype=float))
    maximum = float(max(0.0, step))
    for axis in range(2):
        if direction[axis] > 1.0e-12:
            maximum = min(maximum, (world_size - radius - point[axis]) / direction[axis])
        elif direction[axis] < -1.0e-12:
            maximum = min(maximum, (radius - point[axis]) / direction[axis])
    endpoint = point + max(0.0, maximum) * direction
    return float(endpoint[0]), float(endpoint[1])


def _side_start(
    rng: random.Random,
    side: str,
    world_size: float,
) -> tuple[float, float]:
    low, high = 2, int(world_size) - 3
    lattice_offset = 0.5 if world_size <= 25.0 else 0.0
    along = rng.randint(low, high) + lattice_offset
    depth = rng.choice((1.5, 2.5, 3.5)) if lattice_offset else rng.choice((2.0, 3.0, 4.0))
    if side == "left":
        return depth, along
    if side == "right":
        return world_size - depth, along
    if side == "top":
        return along, depth
    if side == "bottom":
        return along, world_size - depth
    raise ValueError(side)


def _sample_starts(
    rng: random.Random,
    count: int,
    world_size: float,
) -> tuple[tuple[float, float], ...]:
    sides = ("left", "right", "top", "bottom")
    starts: list[tuple[float, float]] = []
    for index in range(count):
        for attempt in range(1000):
            side = sides[(index + attempt // 50) % len(sides)]
            candidate = _side_start(rng, side, world_size)
            if all(math.dist(candidate, other) > 2.0 * AGENT_RADIUS + 0.08 for other in starts):
                starts.append(candidate)
                break
        else:
            raise RuntimeError("could not place deployment-scale starts")
    return tuple(starts)


def _sample_goals(
    rng: random.Random,
    count: int,
    starts: Sequence[tuple[float, float]],
    world_size: float,
) -> tuple[tuple[float, float], ...]:
    margin = 0.22 * world_size
    lattice_offset = 0.5 if world_size <= 25.0 else 0.0
    candidates = [
        (x + lattice_offset, y + lattice_offset)
        for y in range(int(margin), int(world_size - margin))
        for x in range(int(margin), int(world_size - margin))
    ]
    rng.shuffle(candidates)
    goals: list[tuple[float, float]] = []
    for candidate in candidates:
        if all(math.dist(candidate, start) >= 5.0 for start in starts) and all(
            math.dist(candidate, other) >= 5.0 for other in goals
        ):
            goals.append(candidate)
            if len(goals) == count:
                return tuple(goals)
    raise RuntimeError("could not place separated shared goals")


def _valid_obstacle(
    center: tuple[float, float],
    half_size: float,
    world_size: float,
    starts: Sequence[tuple[float, float]],
    goals: Sequence[tuple[float, float]],
    existing: Sequence[SquareSender],
) -> bool:
    if any(
        coordinate - half_size < 0.5
        or coordinate + half_size > world_size - 0.5
        for coordinate in center
    ):
        return False
    if any(
        _point_square_distance(start, center, half_size)
        <= AGENT_RADIUS + 0.10
        for start in starts
    ):
        return False
    # Leave an open neighborhood around each shared target.  This permits the
    # near-arrival merge distribution without creating invalid current states.
    if any(_point_square_distance(goal, center, half_size) <= 1.75 for goal in goals):
        return False
    return all(
        abs(center[0] - other.center[0])
        > half_size + other.half_size + 0.25
        or abs(center[1] - other.center[1])
        > half_size + other.half_size + 0.25
        for other in existing
    )


def _sample_obstacles(
    rng: random.Random,
    count: int,
    world_size: float,
    starts: Sequence[tuple[float, float]],
    goals: Sequence[tuple[float, float]],
) -> tuple[SquareSender, ...]:
    obstacles: list[SquareSender] = []
    for obstacle_id in range(count):
        for _ in range(5000):
            center = (
                rng.randint(4, int(world_size) - 5) + 0.5,
                rng.randint(4, int(world_size) - 5) + 0.5,
            )
            half_size = rng.choice((0.65, 0.75, 0.85, 0.95))
            if _valid_obstacle(
                center, half_size, world_size, starts, goals, obstacles
            ):
                obstacles.append(
                    SquareSender(1000 + obstacle_id, center, half_size)
                )
                break
        else:
            raise RuntimeError("could not place deployment-scale squares")
    return tuple(obstacles)


def _sample_dense_cell_obstacles(
    rng: random.Random,
    world_size: float,
    starts: Sequence[tuple[float, float]],
    goals: Sequence[tuple[float, float]],
) -> tuple[SquareSender, ...]:
    """Generate adjacent unit-cell wall clusters like the Div1 PNG maps."""

    if world_size < 40.0:
        raise ValueError("dense cell walls are reserved for 50x50 worlds")
    occupied: set[tuple[int, int]] = set()

    def admissible(cell: tuple[int, int]) -> bool:
        center = (cell[0] + 0.5, cell[1] + 0.5)
        if not (
            2 <= cell[0] < int(world_size) - 2
            and 2 <= cell[1] < int(world_size) - 2
        ):
            return False
        if any(
            _point_square_distance(start, center, 0.5)
            <= AGENT_RADIUS + 0.10
            for start in starts
        ):
            return False
        return not any(
            _point_square_distance(goal, center, 0.5) <= 1.75
            for goal in goals
        )

    # Five to seven one-cell-thick walls.  Each has a deterministic doorway;
    # additional goal-clearance skips can widen that doorway but cannot create
    # invalid starts or targets.
    wall_count = rng.randint(5, 7)
    for wall_index in range(wall_count):
        vertical = wall_index % 2 == 0
        fixed = rng.randint(7, int(world_size) - 8)
        length = rng.randint(10, 18)
        first = rng.randint(4, int(world_size) - length - 4)
        gap_width = rng.choice((2, 3))
        gap_first = first + rng.randint(3, length - gap_width - 3)
        thickness = 2 if wall_index % 3 == 0 else 1
        for along in range(first, first + length):
            if gap_first <= along < gap_first + gap_width:
                continue
            for offset in range(thickness):
                cell = (
                    (fixed + offset, along)
                    if vertical
                    else (along, fixed + offset)
                )
                if admissible(cell):
                    occupied.add(cell)

    # Extend short wall ends by a deterministic random walk until the layout
    # has enough adjacent cells to expose deployment-scale local graph sizes.
    target = rng.randint(58, 88)
    frontier = list(sorted(occupied))
    rng.shuffle(frontier)
    attempts = 0
    while len(occupied) < target and frontier and attempts < 20_000:
        attempts += 1
        anchor = frontier[attempts % len(frontier)]
        dx, dy = rng.choice(((1, 0), (-1, 0), (0, 1), (0, -1)))
        cell = anchor[0] + dx, anchor[1] + dy
        if cell in occupied or not admissible(cell):
            continue
        occupied.add(cell)
        frontier.append(cell)
    if len(occupied) < 40:
        raise RuntimeError("could not generate a sufficiently dense cell layout")
    return tuple(
        SquareSender(1000 + index, (x + 0.5, y + 0.5), 0.5)
        for index, (x, y) in enumerate(
            sorted(occupied, key=lambda item: (item[1], item[0]))
        )
    )


def _build_world(index: int, config: DatasetConfig) -> _World:
    group_id = f"deployment-world-{index:06d}"
    seed = _stable_seed(GENERATOR_VERSION, config.data_seed, group_id)
    world_size = 25.0 if index % 2 == 0 else 50.0
    agent_count = 7 + index % 7
    goal_count = 1 + index % 3
    for layout_attempt in range(100):
        rng = random.Random(seed + layout_attempt * 1_000_003)
        starts = _sample_starts(rng, agent_count, world_size)
        goals = _sample_goals(rng, goal_count, starts, world_size)
        if world_size == 50.0:
            obstacles = _sample_dense_cell_obstacles(
                rng, world_size, starts, goals
            )
            layout_type = "dense_adjacent_grid_cells"
        else:
            obstacles = _sample_obstacles(
                rng,
                rng.randint(4, 8),
                world_size,
                starts,
                goals,
            )
            layout_type = "separated_continuous_squares"
        assigned = tuple(
            (index + agent_id) % goal_count
            for agent_id in range(agent_count)
        )
        routes: list[tuple[tuple[float, float], ...]] = []
        try:
            for agent_id, start in enumerate(starts):
                route = plan_square_obstacle_waypoints(
                    start,
                    goals[assigned[agent_id]],
                    [
                        {"center": sender.center, "half_size": sender.half_size}
                        for sender in obstacles
                    ],
                    AGENT_RADIUS,
                    world_size,
                    # The 50x50 distribution uses a unit lattice to avoid a
                    # needless fourfold search-state increase.  Starts and
                    # goals above are aligned to this resolution; exact
                    # continuous clearance is still checked for every edge
                    # and every smoothed segment.
                    grid_resolution=0.5 if world_size == 25.0 else 1.0,
                )
                routes.append(tuple((float(x), float(y)) for x, y in route))
        except NoSquareWaypointPathError:
            continue
        return _World(
            group_id=group_id,
            seed=seed,
            world_size=world_size,
            starts=starts,
            goals=goals,
            assigned_goal_indices=assigned,
            obstacles=obstacles,
            routes=tuple(routes),
            layout_type=layout_type,
        )
    raise RuntimeError(f"could not construct routable world {group_id}")


def _point_back_along_route(
    route: Sequence[tuple[float, float]],
    distance_from_goal: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return a point on a route and its next forward waypoint."""

    if len(route) < 2:
        return route[0], route[0]
    remaining = float(distance_from_goal)
    for index in range(len(route) - 2, -1, -1):
        start = np.asarray(route[index], dtype=float)
        end = np.asarray(route[index + 1], dtype=float)
        length = float(np.linalg.norm(end - start))
        if remaining <= length:
            point = end - remaining * _unit(end - start)
            return (float(point[0]), float(point[1])), route[index + 1]
        remaining -= length
    return route[0], route[1]


def _nominal_movers(world: _World, rng: random.Random) -> tuple[Mover, ...]:
    """Sample a synchronized late-route snapshot, where merges actually occur."""

    by_goal: dict[int, list[int]] = {}
    for agent_id, goal_index in enumerate(world.assigned_goal_indices):
        by_goal.setdefault(goal_index, []).append(agent_id)
    for spacing_attempt in range(30):
        spacing = 0.62 + 0.04 * spacing_attempt
        positions_and_targets: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        for agent_ids in by_goal.values():
            for ordinal, agent_id in enumerate(agent_ids):
                distance_from_goal = 0.75 + spacing * ordinal
                positions_and_targets[agent_id] = _point_back_along_route(
                    world.routes[agent_id], distance_from_goal
                )
        currents = [positions_and_targets[index][0] for index in range(len(world.starts))]
        if all(
            math.dist(currents[first], currents[second])
            > 2.0 * AGENT_RADIUS + 0.04
            for first in range(len(currents))
            for second in range(first + 1, len(currents))
        ):
            break
    else:
        # This is a deterministic, valid fallback for unusual converged route
        # geometries.  Other variants still provide explicit merge examples.
        positions_and_targets = {
            agent_id: (
                world.starts[agent_id],
                world.routes[agent_id][1]
                if len(world.routes[agent_id]) > 1
                else world.routes[agent_id][0],
            )
            for agent_id in range(len(world.starts))
        }

    movers: list[Mover] = []
    for agent_id in range(len(world.starts)):
        current, target = positions_and_targets[agent_id]
        direction = _unit(np.asarray(target) - np.asarray(current))
        step = min(rng.uniform(0.40, MAXIMUM_STEP), math.dist(current, target))
        movers.append(
            Mover(
                agent_id,
                current,
                _bounded_endpoint(current, direction, step, world.world_size),
                AGENT_RADIUS,
            )
        )
    return tuple(movers)


def _route_speed_repair(
    nominal: Sequence[Mover], index: int
) -> tuple[Mover, ...]:
    output: list[Mover] = []
    for mover in nominal:
        current = np.asarray(mover.current)
        displacement = np.asarray(mover.declared) - current
        scale = 0.25 if (mover.agent_id + index) % 3 == 0 else 0.75
        declared = current + scale * displacement
        output.append(
            Mover(
                mover.agent_id,
                mover.current,
                (float(declared[0]), float(declared[1])),
                mover.radius,
            )
        )
    return tuple(output)


def _route_turn_repair(
    world: _World, nominal: Sequence[Mover], index: int
) -> tuple[Mover, ...]:
    output: list[Mover] = []
    selected = {index % len(nominal), (index + 3) % len(nominal)}
    for mover in nominal:
        displacement = np.asarray(mover.declared) - np.asarray(mover.current)
        step = float(np.linalg.norm(displacement))
        direction = _unit(displacement)
        if mover.agent_id in selected:
            sign = -1.0 if (mover.agent_id + index) % 2 else 1.0
            direction = _rotate(direction, sign * (30.0 + 15.0 * (index % 3)))
        output.append(
            Mover(
                mover.agent_id,
                mover.current,
                _bounded_endpoint(
                    mover.current, direction, step, world.world_size, mover.radius
                ),
                mover.radius,
            )
        )
    return tuple(output)


def _mixed_wait(
    nominal: Sequence[Mover], index: int
) -> tuple[Mover, ...]:
    return tuple(
        Mover(
            mover.agent_id,
            mover.current,
            mover.current
            if (mover.agent_id + index) % 3 == 0
            else mover.declared,
            mover.radius,
        )
        for mover in nominal
    )


def _shared_goal_merge(world: _World) -> tuple[Mover, ...]:
    movers: list[Mover | None] = [None] * len(world.starts)
    for goal_index, goal in enumerate(world.goals):
        agent_ids = [
            agent_id
            for agent_id, assigned in enumerate(world.assigned_goal_indices)
            if assigned == goal_index
        ]
        count = len(agent_ids)
        ring = max(1.20, (2.0 * AGENT_RADIUS + 0.08) / (2.0 * math.sin(math.pi / count)))
        for ordinal, agent_id in enumerate(agent_ids):
            angle = 2.0 * math.pi * ordinal / count + 0.17 * goal_index
            current = np.asarray(goal) + ring * np.asarray((math.cos(angle), math.sin(angle)))
            direction = _unit(np.asarray(goal) - current)
            step = min(MAXIMUM_STEP, ring)
            declared = current + step * direction
            movers[agent_id] = Mover(
                agent_id,
                (float(current[0]), float(current[1])),
                (float(declared[0]), float(declared[1])),
                AGENT_RADIUS,
            )
    if any(mover is None for mover in movers):
        raise AssertionError("shared-goal construction omitted an agent")
    return tuple(mover for mover in movers if mover is not None)


def _crossing(world: _World, nominal: Sequence[Mover]) -> tuple[Mover, ...]:
    """Inject a crossing only where all four initial discs remain valid."""

    base_offsets = (
        np.asarray((-0.70, 0.0)),
        np.asarray((0.70, 0.0)),
        np.asarray((0.0, -0.70)),
        np.asarray((0.0, 0.70)),
    )
    base_directions = (
        np.asarray((1.0, 0.0)),
        np.asarray((-1.0, 0.0)),
        np.asarray((0.0, 1.0)),
        np.asarray((0.0, -1.0)),
    )
    retained_currents = [
        np.asarray(mover.current, dtype=float) for mover in nominal[4:]
    ]
    for goal in world.goals:
        center = np.asarray(goal, dtype=float)
        for angle in (0.0, 22.5, 45.0, 67.5):
            offsets = tuple(_rotate(offset, angle) for offset in base_offsets)
            directions = tuple(
                _rotate(direction, angle) for direction in base_directions
            )
            currents = [center + offset for offset in offsets]
            declared = [
                current + MAXIMUM_STEP * direction
                for current, direction in zip(currents, directions)
            ]
            points_in_world = all(
                AGENT_RADIUS <= coordinate <= world.world_size - AGENT_RADIUS
                for point in (*currents, *declared)
                for coordinate in point
            )
            obstacle_clear = all(
                _point_square_distance(
                    current, sender.center, sender.half_size
                )
                > AGENT_RADIUS + 1.0e-9
                for current in currents
                for sender in world.obstacles
            )
            retained_clear = all(
                float(np.linalg.norm(current - retained))
                > 2.0 * AGENT_RADIUS + 1.0e-9
                for current in currents
                for retained in retained_currents
            )
            if not (points_in_world and obstacle_clear and retained_clear):
                continue
            output = list(nominal)
            for agent_id in range(4):
                output[agent_id] = Mover(
                    agent_id,
                    (float(currents[agent_id][0]), float(currents[agent_id][1])),
                    (float(declared[agent_id][0]), float(declared[agent_id][1])),
                    AGENT_RADIUS,
                )
            return tuple(output)
    raise RuntimeError("could not construct an initially valid crossing proposal")


def _obstacle_probe(world: _World, nominal: Sequence[Mover]) -> tuple[Mover, ...]:
    directions = (
        (np.asarray((-1.0, 0.0)), np.asarray((1.0, 0.0))),
        (np.asarray((1.0, 0.0)), np.asarray((-1.0, 0.0))),
        (np.asarray((0.0, -1.0)), np.asarray((0.0, 1.0))),
        (np.asarray((0.0, 1.0)), np.asarray((0.0, -1.0))),
    )
    other_currents = [
        np.asarray(mover.current, dtype=float) for mover in nominal[1:]
    ]
    for sender in world.obstacles:
        center = np.asarray(sender.center, dtype=float)
        for outward, inward in directions:
            current = center + outward * (
                sender.half_size + AGENT_RADIUS + 0.30
            )
            declared = current + inward * 0.75
            if not all(
                AGENT_RADIUS <= coordinate <= world.world_size - AGENT_RADIUS
                for coordinate in (*current, *declared)
            ):
                continue
            if any(
                _point_square_distance(
                    current,
                    obstacle.center,
                    obstacle.half_size,
                )
                <= AGENT_RADIUS + 1.0e-9
                for obstacle in world.obstacles
            ):
                continue
            if any(
                float(np.linalg.norm(current - other))
                <= 2.0 * AGENT_RADIUS + 1.0e-9
                for other in other_currents
            ):
                continue
            output = list(nominal)
            output[0] = Mover(
                0,
                (float(current[0]), float(current[1])),
                (float(declared[0]), float(declared[1])),
                AGENT_RADIUS,
            )
            return tuple(output)
    raise RuntimeError("could not construct obstacle-entry proposal")


def _dense_wall_context(
    world: _World,
    nominal: Sequence[Mover],
) -> tuple[Mover, ...]:
    """Place valid receivers along distinct wall faces in dense 50x50 maps.

    The resulting graph deliberately matches the number of obstacle senders
    observed in the locked Div1 deployment runs.  This is a training-only
    proposal augmentation; it does not use any evaluation map.
    """

    if world.layout_type != "dense_adjacent_grid_cells":
        return _obstacle_probe(world, nominal)

    step = 0.75
    attainable_distance = step + AGENT_RADIUS
    directions = (
        np.asarray((-1.0, 0.0)),
        np.asarray((1.0, 0.0)),
        np.asarray((0.0, -1.0)),
        np.asarray((0.0, 1.0)),
    )
    candidates: list[tuple[tuple[float, float], frozenset[int], np.ndarray]] = []
    seen: set[tuple[float, float]] = set()
    for sender in world.obstacles:
        center = np.asarray(sender.center, dtype=float)
        for outward in directions:
            # Half a free cell separates the receiver center from the wall
            # face: clear at the current state, attainable in one 0.75 step.
            point = center + outward * (sender.half_size + 0.50)
            current = (float(point[0]), float(point[1]))
            key = (round(current[0], 8), round(current[1], 8))
            if key in seen:
                continue
            if not all(
                AGENT_RADIUS <= coordinate <= world.world_size - AGENT_RADIUS
                for coordinate in current
            ):
                continue
            if any(
                _point_square_distance(
                    current, obstacle.center, obstacle.half_size
                )
                <= AGENT_RADIUS + 1.0e-9
                for obstacle in world.obstacles
            ):
                continue
            local_ids = frozenset(
                obstacle.obstacle_id
                for obstacle in world.obstacles
                if _point_square_distance(
                    current, obstacle.center, obstacle.half_size
                )
                <= attainable_distance + 1.0e-9
            )
            if not local_ids:
                continue
            seen.add(key)
            candidates.append((current, local_ids, -outward))

    selected: list[tuple[tuple[float, float], frozenset[int], np.ndarray]] = []
    selected_ids: set[int] = set()
    remaining = list(candidates)
    for _ in nominal:
        feasible = [
            candidate
            for candidate in remaining
            if len(selected_ids | set(candidate[1])) <= 46
            and all(
                math.dist(candidate[0], previous[0])
                > 2.0 * AGENT_RADIUS + 1.0e-9
                for previous in selected
            )
        ]
        if not feasible:
            raise RuntimeError("could not place dense-wall receivers")
        if len(selected_ids) < 12:
            chosen = max(
                feasible,
                key=lambda candidate: (
                    len(set(candidate[1]) - selected_ids),
                    len(candidate[1]),
                    -candidate[0][1],
                    -candidate[0][0],
                ),
            )
        else:
            chosen = min(
                feasible,
                key=lambda candidate: (
                    len(set(candidate[1]) - selected_ids),
                    -len(set(candidate[1]) & selected_ids),
                    candidate[0][1],
                    candidate[0][0],
                ),
            )
        selected.append(chosen)
        selected_ids.update(chosen[1])
        remaining.remove(chosen)

    if not 12 <= len(selected_ids) <= 46:
        raise RuntimeError(
            "dense-wall proposal did not meet the 12--46 sender contract: "
            f"selected {len(selected_ids)}"
        )

    movers: list[Mover] = []
    for agent_id, (current, _, inward) in enumerate(selected):
        # Mix positive and negative wall-context examples without changing the
        # raw-seven contract: toward-wall, tangent, and away declarations.
        direction = (
            inward
            if agent_id % 3 == 0
            else _rotate(inward, 90.0)
            if agent_id % 3 == 1
            else -inward
        )
        movers.append(
            Mover(
                agent_id,
                current,
                _bounded_endpoint(current, direction, step, world.world_size),
                AGENT_RADIUS,
            )
        )
    return tuple(movers)


def _local_sender_ids(
    world: _World,
    movers: Sequence[Mover],
) -> set[int]:
    """Return the union-local obstacle senders under graph contract v2."""

    return {
        sender.obstacle_id
        for sender in world.obstacles
        if any(
            _point_square_distance(
                mover.current, sender.center, sender.half_size
            )
            <= math.dist(mover.current, mover.declared)
            + mover.radius
            + 1.0e-9
            for mover in movers
        )
    }


def _is_exact_safe_negative(
    world: _World,
    movers: Sequence[Mover],
) -> bool:
    labels = exact_swept_labels(movers, world.obstacles)
    return not bool(labels["all"].any())


def _parallel_convoy(
    world: _World,
    nominal: Sequence[Mover],
) -> tuple[Mover, ...]:
    """Build a close formation with one shared, exactly safe displacement."""

    agent_count = len(nominal)
    step = 0.65
    column_options = tuple(
        dict.fromkeys(
            (
                min(4, agent_count),
                min(3, agent_count),
                min(5, agent_count),
            )
        )
    )
    directions = (
        np.asarray((-1.0, 0.0)),
        np.asarray((1.0, 0.0)),
        np.asarray((0.0, -1.0)),
        np.asarray((0.0, 1.0)),
    )
    for sender in world.obstacles:
        center = np.asarray(sender.center, dtype=float)
        for outward in directions:
            tangent = _rotate(outward, 90.0)
            for columns in column_options:
                for sign in (-1.0, 1.0):
                    movers: list[Mover] = []
                    for agent_id in range(agent_count):
                        row, column = divmod(agent_id, columns)
                        current_array = (
                            center
                            + outward * (sender.half_size + 0.50 + row)
                            + tangent * (column - 0.5 * (columns - 1))
                        )
                        current = (
                            float(current_array[0]),
                            float(current_array[1]),
                        )
                        declared_array = current_array + sign * step * tangent
                        movers.append(
                            Mover(
                                agent_id,
                                current,
                                (
                                    float(declared_array[0]),
                                    float(declared_array[1]),
                                ),
                                AGENT_RADIUS,
                            )
                        )
                    proposal = tuple(movers)
                    if not all(
                        AGENT_RADIUS
                        <= coordinate
                        <= world.world_size - AGENT_RADIUS
                        for mover in proposal
                        for point in (mover.current, mover.declared)
                        for coordinate in point
                    ):
                        continue
                    if not _is_exact_safe_negative(world, proposal):
                        continue
                    if _local_sender_ids(world, proposal):
                        return proposal
    raise RuntimeError(
        "could not construct a collision-free convoy with obstacle context"
    )


def _mixed_safe_neighborhood(
    world: _World,
    convoy: Sequence[Mover],
) -> tuple[Mover, ...]:
    """Hold the rear formation column while the remaining agents move safely."""

    displacement = np.asarray(convoy[0].declared) - np.asarray(convoy[0].current)
    direction = _unit(displacement)
    projections = [
        float(np.dot(np.asarray(mover.current, dtype=float), direction))
        for mover in convoy
    ]
    rear = min(projections)
    output = tuple(
        Mover(
            mover.agent_id,
            mover.current,
            mover.current
            if projection <= rear + 1.0e-9
            else mover.declared,
            mover.radius,
        )
        for mover, projection in zip(convoy, projections)
    )
    moving = [mover.current != mover.declared for mover in output]
    if not any(moving) or all(moving):
        raise RuntimeError("mixed safe neighborhood requires movers and waiters")
    if not _is_exact_safe_negative(world, output):
        raise RuntimeError("mixed safe neighborhood is not an exact negative")
    if not _local_sender_ids(world, output):
        raise RuntimeError("mixed safe neighborhood lost obstacle context")
    return output


def _scenes_for_world(
    world: _World, proposals_per_group: int
) -> tuple[ProposalScene, ...]:
    rng = random.Random(_stable_seed(GENERATOR_VERSION, world.seed, "proposals"))
    nominal = _nominal_movers(world, rng)
    crossing = _crossing(world, nominal)
    convoy = _parallel_convoy(world, nominal)
    movers_by_variant = {
        "route_nominal": nominal,
        "route_speed_repair": _route_speed_repair(nominal, world.seed),
        "route_turn_repair": _route_turn_repair(world, nominal, world.seed),
        # Mixed waits are derived from a conflict-rich joint proposal, just as
        # the deployed selective fallback changes only warned movers to holds.
        "mixed_wait": _mixed_wait(crossing, world.seed),
        "shared_goal_merge": _shared_goal_merge(world),
        "crossing": crossing,
        "obstacle_probe": _obstacle_probe(world, nominal),
        "dense_wall_context": _dense_wall_context(world, nominal),
        "parallel_convoy": convoy,
        "mixed_safe_neighborhood": _mixed_safe_neighborhood(world, convoy),
    }
    scenes: list[ProposalScene] = []
    for variant in VARIANTS[:proposals_per_group]:
        scene = ProposalScene(
            group_id=world.group_id,
            variant=variant,
            world_size=world.world_size,
            movers=movers_by_variant[variant],
            obstacles=world.obstacles,
            goal_count=len(world.goals),
            metadata={
                "generator_version": GENERATOR_VERSION,
                "world_seed": world.seed,
                "agent_count": len(world.starts),
                "goal_count": len(world.goals),
                "layout_type": world.layout_type,
                "hard_negative_contract": (
                    "same_displacement_close_parallel"
                    if variant == "parallel_convoy"
                    else "mixed_wait_tangential_motion"
                    if variant == "mixed_safe_neighborhood"
                    else "not_hard_negative"
                ),
                "route_repair_contract": (
                    "straight_speed_reduction"
                    if variant == "route_speed_repair"
                    else "full_circle_turn_candidate"
                    if variant == "route_turn_repair"
                    else "not_repair"
                ),
            },
        )
        validate_scene(scene)
        scenes.append(scene)
    return tuple(scenes)


def _split_assignments(
    group_ids: Iterable[str], seed: int, fractions: SplitFractions
) -> dict[str, str]:
    fractions.validate()
    ordered = sorted(
        set(group_ids),
        key=lambda group_id: hashlib.sha256(
            f"{SPLIT_VERSION}:{seed}:{group_id}".encode("utf-8")
        ).digest(),
    )
    values = asdict(fractions)
    raw = {split: len(ordered) * float(values[split]) for split in SPLITS}
    counts = {split: int(raw[split]) for split in SPLITS}
    remaining = len(ordered) - sum(counts.values())
    priority = sorted(
        SPLITS,
        key=lambda split: (raw[split] - counts[split], values[split], split),
        reverse=True,
    )
    for split in priority[:remaining]:
        counts[split] += 1
    nonzero = [split for split in SPLITS if values[split] > 0.0]
    if len(ordered) >= len(nonzero):
        for split in nonzero:
            if counts[split] == 0:
                donor = max(nonzero, key=lambda item: counts[item])
                counts[donor] -= 1
                counts[split] += 1
    assignments: dict[str, str] = {}
    cursor = 0
    for split in SPLITS:
        for group_id in ordered[cursor : cursor + counts[split]]:
            assignments[group_id] = split
        cursor += counts[split]
    return assignments


def _scene_payload(scene: ProposalScene) -> dict[str, object]:
    return {
        "group_id": scene.group_id,
        "variant": scene.variant,
        "world_size": scene.world_size,
        "movers": [asdict(mover) for mover in scene.movers],
        "obstacles": [asdict(sender) for sender in scene.obstacles],
        "goal_count": scene.goal_count,
        "metadata": dict(scene.metadata),
    }


def _count_summary(values: Sequence[int]) -> dict[str, float | int]:
    if not values:
        return {"minimum": 0, "median": 0.0, "mean": 0.0, "maximum": 0}
    ordered = sorted(int(value) for value in values)
    middle = len(ordered) // 2
    median = (
        float(ordered[middle])
        if len(ordered) % 2
        else 0.5 * (ordered[middle - 1] + ordered[middle])
    )
    return {
        "minimum": ordered[0],
        "median": median,
        "mean": float(sum(ordered) / len(ordered)),
        "maximum": ordered[-1],
    }


def summarize_graphs(graphs: Sequence[GraphSample]) -> dict[str, object]:
    variants: dict[str, int] = {}
    sender_counts_by_variant: dict[str, list[int]] = {}
    obstacle_edges_by_variant: dict[str, list[int]] = {}
    senders_by_variant_and_size: dict[str, list[int]] = {}
    for graph in graphs:
        variants[graph.variant] = variants.get(graph.variant, 0) + 1
        sender_counts_by_variant.setdefault(graph.variant, []).append(
            len(graph.selected_obstacle_ids)
        )
        obstacle_edges_by_variant.setdefault(graph.variant, []).append(
            int(graph.edges[VIEW_OBSTACLE].size(1))
        )
        distribution = f"{graph.variant}@{int(graph.world_size)}"
        senders_by_variant_and_size.setdefault(distribution, []).append(
            len(graph.selected_obstacle_ids)
        )
    sender_counts = [len(graph.selected_obstacle_ids) for graph in graphs]
    obstacle_edge_counts = [
        int(graph.edges[VIEW_OBSTACLE].size(1)) for graph in graphs
    ]
    return {
        "graphs": len(graphs),
        "groups": len({graph.group_id for graph in graphs}),
        "world_sizes": sorted({graph.world_size for graph in graphs}),
        "variants": dict(sorted(variants.items())),
        "receiver_nodes": sum(int(graph.receiver_mask.sum()) for graph in graphs),
        "all_positive": sum(
            int(graph.labels["all"][graph.receiver_mask].sum()) for graph in graphs
        ),
        "agent_positive": sum(
            int(graph.labels[VIEW_AGENT][graph.receiver_mask].sum()) for graph in graphs
        ),
        "obstacle_positive": sum(
            int(graph.labels[VIEW_OBSTACLE][graph.receiver_mask].sum())
            for graph in graphs
        ),
        "selected_obstacle_senders": sum(
            len(graph.selected_obstacle_ids) for graph in graphs
        ),
        "selected_obstacle_sender_count": _count_summary(sender_counts),
        "obstacle_edge_count": _count_summary(obstacle_edge_counts),
        "selected_obstacle_sender_count_by_variant": {
            variant: _count_summary(counts)
            for variant, counts in sorted(sender_counts_by_variant.items())
        },
        "obstacle_edge_count_by_variant": {
            variant: _count_summary(counts)
            for variant, counts in sorted(obstacle_edges_by_variant.items())
        },
        "selected_obstacle_sender_count_by_variant_and_world_size": {
            distribution: _count_summary(counts)
            for distribution, counts in sorted(
                senders_by_variant_and_size.items()
            )
        },
    }


def build_dataset(
    config: DatasetConfig = DatasetConfig(),
    *,
    progress: bool = False,
) -> DatasetBundle:
    if config.world_groups < 4:
        raise ValueError("at least four world groups are required")
    if not 1 <= config.proposals_per_group <= len(VARIANTS):
        raise ValueError(f"proposals_per_group must be in [1,{len(VARIANTS)}]")

    group_ids = [
        f"deployment-world-{index:06d}" for index in range(config.world_groups)
    ]
    assignments = _split_assignments(
        group_ids, config.split_seed, config.fractions
    )
    graphs: dict[str, list[GraphSample]] = {split: [] for split in SPLITS}
    group_records: list[dict[str, object]] = []
    progress_interval = max(1, min(25, config.world_groups // 10))
    for index, group_id in enumerate(group_ids):
        try:
            world = _build_world(index, config)
            scenes = _scenes_for_world(world, config.proposals_per_group)
        except Exception as error:
            raise RuntimeError(
                f"dataset generation failed for index={index}, group={group_id}"
            ) from error
        split = assignments[world.group_id]
        scene_hashes = []
        for scene in scenes:
            payload = _scene_payload(scene)
            scene_hashes.append(_sha256(payload))
            graphs[split].append(build_graph(scene))
        group_records.append(
            {
                "group_id": world.group_id,
                "split": split,
                "seed": world.seed,
                "world_size": world.world_size,
                "agent_count": len(world.starts),
                "goal_count": len(world.goals),
                "obstacle_count": len(world.obstacles),
                "layout_type": world.layout_type,
                "unit_cell_obstacle_count": sum(
                    math.isclose(sender.half_size, 0.5)
                    for sender in world.obstacles
                ),
                "variants": list(VARIANTS[: config.proposals_per_group]),
                "scene_sha256": scene_hashes,
            }
        )
        if progress and (
            (index + 1) % progress_interval == 0
            or index + 1 == config.world_groups
        ):
            print(
                f"[deployment-data] built and validated "
                f"{index + 1}/{config.world_groups} world groups",
                flush=True,
            )
    bundle = DatasetBundle(
        graphs=graphs,
        manifest={
            "dataset_contract_id": DATASET_CONTRACT_ID,
            "generator_version": GENERATOR_VERSION,
            "graph_contract_id": GRAPH_CONTRACT_ID,
            "split_version": SPLIT_VERSION,
            "config": {
                **asdict(config),
                "fractions": asdict(config.fractions),
            },
            "split_assignments": assignments,
            "groups": group_records,
            "summaries": {
                split: summarize_graphs(split_graphs)
                for split, split_graphs in graphs.items()
            },
            "evaluation_benchmark_coordinates_or_maps_used": False,
            "development_diagnostics_informed_generator": True,
            "development_diagnostics_used": [
                "receiver_specific_obstacle_neighborhood_density",
                "dense_adjacent_wall_context",
                "exact_safe_adjacent_move_wait_false_positive_pattern",
            ],
            "split_unit": "world_group_before_proposal_generation",
            "exact_label_contract": "synchronous_swept_disc_disc_and_disc_square",
            "hard_negative_contract": {
                "variants": [
                    "parallel_convoy",
                    "mixed_safe_neighborhood",
                ],
                "required_exact_agent_positives_per_graph": 0,
                "benchmark_coordinates_or_maps_used": False,
            },
            "relative_features": False,
        },
    )
    bundle.assert_group_disjoint()
    bundle.manifest["manifest_sha256"] = _sha256(bundle.manifest)
    return bundle


__all__ = [
    "AGENT_RADIUS",
    "DatasetBundle",
    "DatasetConfig",
    "MAXIMUM_STEP",
    "SPLITS",
    "SplitFractions",
    "VARIANTS",
    "build_dataset",
    "summarize_graphs",
]
