"""Outcome-independent protocol for the continuous 100-episode benchmark.

The protocol freezes two equally sized suites before the CollisionGAT model is
loaded or executed:

* 50 generated 25x25 worlds with central axis-aligned square obstacles and
  deterministic obstacle-clear waypoint routes; and
* 50 binary 50x50 PNG worlds selected without replacement from
  ``divided_world_1``.

Every coordinate is ``(x, y) = (PNG column, PNG row)``.  The returned manifest
contains only JSON values.  Only obstacles inside an active mover's one-step
reachable closed ball are supplied to the checker.  Scenario records are
constructed through the frozen :class:`ScenarioRecord`, then hash-locked
before being copied into the manifest.  No model score or controller outcome
is an input to this module.

Protocol v4 locks selective revalidation to direct moving warnings plus all
moving sources whose closed one-step reachable ball intersects a positive or
missing held receiver.  Protocol v3 retains direct-moving warnings only, and
v2 retains its historical attention-based held-receiver cascade.  All three
versions remain supported for exact reruns of existing manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError

from ..deployment_swept_finetune.threshold_artifact import (
    load_typed_threshold_artifact,
)
from ..world.continuous_waypoints import (
    NoWaypointPathError,
    cardinal_shortest_path,
    plan_smoothed_waypoints,
)
from ..world.continuous_square_waypoints import (
    NoSquareWaypointPathError,
    plan_square_obstacle_waypoints,
)


SCHEMA_VERSION = "continuous_collision_gat_benchmark_manifest_v2"
LEGACY_PROTOCOL_VERSIONS = frozenset(
    ("continuous_guard_50_synthetic_50_div1_waypoints_v2",)
)
MOVING_ONLY_PROTOCOL_VERSION = (
    "continuous_guard_50_synthetic_50_div1_waypoints_v3"
)
PROTOCOL_VERSION = "continuous_guard_50_synthetic_50_div1_waypoints_v4"
DIRECT_GOAL_PROTOCOL_VERSION = (
    "continuous_guard_50_synthetic_50_div1_direct_goal_training_disjoint_v3"
)
STRICT_DIRECT_GOAL_PROTOCOL_VERSION = (
    "continuous_guard_50_synthetic_50_div1_direct_goal_training_disjoint_v2"
)
LEGACY_DIRECT_GOAL_PROTOCOL_VERSION = (
    "continuous_guard_50_synthetic_50_div1_direct_goal_training_disjoint_v1"
)
SUPPORTED_PROTOCOL_VERSIONS = frozenset(
    (
        *LEGACY_PROTOCOL_VERSIONS,
        MOVING_ONLY_PROTOCOL_VERSION,
        PROTOCOL_VERSION,
        LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
        STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
        DIRECT_GOAL_PROTOCOL_VERSION,
    )
)
SCENARIO_SCHEMA_VERSION = "continuous_collision_gat_scenario_v1"
SELECTION_SEED_NAMESPACE = "continuous_guard_50_synthetic_50_div1_v1"
SYNTHETIC_GENERATOR_VERSION = "central_square_obstacles_side_starts_waypoints_v2"
DIVIDED_SELECTION_VERSION = "sha256_rank_without_replacement_v1"
ENDPOINT_SELECTION_VERSION = "balanced_side_starts_central_goals_v1"
WAYPOINT_PLANNER_VERSION = "continuous_waypoints_cardinal_smooth_v1"
SYNTHETIC_WAYPOINT_PLANNER_VERSION = "continuous_square_astar_smooth_v1"
SELECTION_SEED = 20_260_804

SYNTHETIC_EPISODES = 50
DIVIDED_EPISODES = 50
SYNTHETIC_WORLD_SIZE = 25
DIVIDED_WORLD_SIZE = 50
AGENT_COUNT_MIN = 7
AGENT_COUNT_MAX = 13
GOAL_COUNT_MIN = 1
GOAL_COUNT_MAX = 3
AGENT_RADIUS = 0.22
AGENT_BASE_SPEED = 0.75
MAXIMUM_STEP = 1.20
MAX_REPAIR_ATTEMPTS = 5
STALL_LIMIT = 32
SYNTHETIC_ROUTE_TIME_FACTOR = 4.0
SYNTHETIC_ROUTE_TIME_BUFFER = 40
DIVIDED_MAX_TIMESTEPS_FLOOR = 240
DIVIDED_ROUTE_TIME_FACTOR = 4.0
DIVIDED_ROUTE_TIME_BUFFER = 40

COORDINATE_CONVENTION = "xy_equals_png_column_row"
ARRIVAL_SEMANTICS = "absorbing_remove_from_active_collision_graph"
SIDE_NAMES = ("left", "right", "top", "bottom")
CHECKPOINT_CONTRACTS = (
    "endpoint_raw7",
    "swept_raw7",
    "swept_typed_raw7",
    "unspecified",
)


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _canonical_sha256(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(*parts: object) -> int:
    material = "\0".join(str(part) for part in parts)
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF


def _stable_rank(*parts: object) -> str:
    material = "\0".join(str(part) for part in parts)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _point(cell: tuple[int, int]) -> tuple[float, float]:
    return float(cell[0]) + 0.5, float(cell[1]) + 0.5


def _json_copy(payload: Mapping[str, object]) -> dict[str, object]:
    return json.loads(_canonical_json(payload))


@dataclass(frozen=True, slots=True)
class ScenarioRecord:
    """An immutable, canonical JSON representation of one locked scenario."""

    canonical_json: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "ScenarioRecord":
        base = _json_copy(payload)
        if "scenario_sha256" in base:
            raise ValueError("scenario payload must not define scenario_sha256")
        base["scenario_sha256"] = _canonical_sha256(base)
        return cls(_canonical_json(base))

    @property
    def sha256(self) -> str:
        return str(self.as_dict()["scenario_sha256"])

    def as_dict(self) -> dict[str, object]:
        return json.loads(self.canonical_json)


@dataclass(frozen=True, slots=True)
class _LoadedWorld:
    source_path: Path
    source_relative_path: str
    source_sha256: str
    source_file_size_bytes: int
    free_mask: np.ndarray


def _agent_count(index: int) -> int:
    return AGENT_COUNT_MIN + index % (AGENT_COUNT_MAX - AGENT_COUNT_MIN + 1)


def _goal_count(index: int) -> int:
    return GOAL_COUNT_MIN + index % (GOAL_COUNT_MAX - GOAL_COUNT_MIN + 1)


def _balanced_side_sequence(count: int, *, offset: int) -> tuple[str, ...]:
    return tuple(SIDE_NAMES[(offset + index) % len(SIDE_NAMES)] for index in range(count))


def _balanced_goal_indices(
    agent_count: int,
    goal_count: int,
    *,
    offset: int,
) -> tuple[int, ...]:
    return tuple((offset + index) % goal_count for index in range(agent_count))


def _cell_distance(left: tuple[int, int], right: tuple[int, int]) -> float:
    return math.hypot(float(left[0] - right[0]), float(left[1] - right[1]))


def _point_square_distance(
    point: tuple[float, float],
    center: tuple[float, float],
    half_size: float,
) -> float:
    dx = max(abs(point[0] - center[0]) - half_size, 0.0)
    dy = max(abs(point[1] - center[1]) - half_size, 0.0)
    return math.hypot(dx, dy)


def _synthetic_obstacles(index: int, seed: int) -> tuple[dict[str, object], ...]:
    rng = random.Random(seed)
    centers = [
        (7.5, 7.5),
        (12.5, 7.5),
        (17.5, 7.5),
        (7.5, 12.5),
        (12.5, 12.5),
        (17.5, 12.5),
        (7.5, 17.5),
        (12.5, 17.5),
        (17.5, 17.5),
    ]
    rng.shuffle(centers)
    obstacle_count = 4 + index % 4
    records: list[dict[str, object]] = []
    for obstacle_index, center in enumerate(centers[:obstacle_count]):
        jitter_x = rng.choice((-0.30, -0.15, 0.0, 0.15, 0.30))
        jitter_y = rng.choice((-0.30, -0.15, 0.0, 0.15, 0.30))
        half_size = 0.65 + 0.10 * ((index + obstacle_index) % 4)
        records.append(
            {
                "center": [
                    round(center[0] + jitter_x, 6),
                    round(center[1] + jitter_y, 6),
                ],
                "half_size": round(half_size, 6),
            }
        )
    records.sort(key=lambda item: (item["center"][1], item["center"][0]))  # type: ignore[index]
    return tuple(records)


def _synthetic_side_candidates(side: str) -> tuple[tuple[int, int], ...]:
    along = tuple(range(2, SYNTHETIC_WORLD_SIZE - 2))
    if side == "left":
        return tuple((x, y) for x in (1, 2, 3) for y in along)
    if side == "right":
        return tuple(
            (x, y)
            for x in (
                SYNTHETIC_WORLD_SIZE - 2,
                SYNTHETIC_WORLD_SIZE - 3,
                SYNTHETIC_WORLD_SIZE - 4,
            )
            for y in along
        )
    if side == "top":
        return tuple((x, y) for y in (1, 2, 3) for x in along)
    if side == "bottom":
        return tuple(
            (x, y)
            for y in (
                SYNTHETIC_WORLD_SIZE - 2,
                SYNTHETIC_WORLD_SIZE - 3,
                SYNTHETIC_WORLD_SIZE - 4,
            )
            for x in along
        )
    raise ValueError(f"unknown side: {side}")


def _synthetic_cell_is_clear(
    cell: tuple[int, int],
    obstacles: Sequence[Mapping[str, object]],
) -> bool:
    point = _point(cell)
    if not (
        AGENT_RADIUS <= point[0] <= SYNTHETIC_WORLD_SIZE - AGENT_RADIUS
        and AGENT_RADIUS <= point[1] <= SYNTHETIC_WORLD_SIZE - AGENT_RADIUS
    ):
        return False
    return all(
        _point_square_distance(
            point,
            tuple(float(value) for value in obstacle["center"]),  # type: ignore[arg-type]
            float(obstacle["half_size"]),
        )
        > AGENT_RADIUS + 1.0e-9
        for obstacle in obstacles
    )


def _select_balanced_synthetic_starts(
    count: int,
    *,
    seed: int,
    side_offset: int,
    obstacles: Sequence[Mapping[str, object]],
) -> tuple[tuple[tuple[int, int], ...], tuple[str, ...]]:
    requested_sides = _balanced_side_sequence(count, offset=side_offset)
    selected: list[tuple[int, int]] = []
    selected_sides: list[str] = []
    used: set[tuple[int, int]] = set()
    for ordinal, side in enumerate(requested_sides):
        candidates = sorted(
            _synthetic_side_candidates(side),
            key=lambda cell: _stable_rank(
                ENDPOINT_SELECTION_VERSION,
                seed,
                "synthetic_start",
                side,
                ordinal,
                cell[0],
                cell[1],
            ),
        )
        chosen = next(
            (
                cell
                for cell in candidates
                if cell not in used
                and _synthetic_cell_is_clear(cell, obstacles)
                and all(_cell_distance(cell, other) > 2.0 * AGENT_RADIUS for other in selected)
            ),
            None,
        )
        if chosen is None:
            raise ValueError(f"could not place a collision-free start on the {side} side")
        selected.append(chosen)
        selected_sides.append(side)
        used.add(chosen)
    return tuple(selected), tuple(selected_sides)


def _select_synthetic_goals(
    count: int,
    *,
    seed: int,
    starts: Sequence[tuple[int, int]],
    obstacles: Sequence[Mapping[str, object]],
) -> tuple[tuple[int, int], ...]:
    candidates = [
        (x, y)
        for y in range(5, SYNTHETIC_WORLD_SIZE - 5)
        for x in range(5, SYNTHETIC_WORLD_SIZE - 5)
        if _synthetic_cell_is_clear((x, y), obstacles)
        and all(_cell_distance((x, y), start) >= 5.0 for start in starts)
    ]
    candidates.sort(
        key=lambda cell: _stable_rank(
            ENDPOINT_SELECTION_VERSION,
            seed,
            "synthetic_goal",
            cell[0],
            cell[1],
        )
    )
    selected: list[tuple[int, int]] = []
    for candidate in candidates:
        if all(_cell_distance(candidate, other) >= 4.0 for other in selected):
            selected.append(candidate)
        if len(selected) == count:
            return tuple(selected)
    raise ValueError(f"could not place {count} separated synthetic goals")


def _build_synthetic_scenario(index: int) -> ScenarioRecord:
    # Keep the v1 generated worlds and endpoints exactly matched.  The v2
    # protocol changes the frozen proposal routes, sender scope, and controller
    # horizon rather than selecting easier scenes after seeing v1 outcomes.
    seed = _stable_seed(
        SELECTION_SEED_NAMESPACE,
        SELECTION_SEED,
        "synthetic",
        index,
    )
    agent_count = _agent_count(index)
    goal_count = _goal_count(index)
    obstacles = _synthetic_obstacles(index, seed)
    start_cells, start_sides = _select_balanced_synthetic_starts(
        agent_count,
        seed=seed,
        side_offset=index % len(SIDE_NAMES),
        obstacles=obstacles,
    )
    goal_cells = _select_synthetic_goals(
        goal_count,
        seed=seed,
        starts=start_cells,
        obstacles=obstacles,
    )
    assigned_goal_indices = _balanced_goal_indices(
        agent_count,
        goal_count,
        offset=index % goal_count,
    )
    starts = tuple(_point(cell) for cell in start_cells)
    goals = tuple(_point(cell) for cell in goal_cells)
    assigned_goals = tuple(goals[goal_index] for goal_index in assigned_goal_indices)
    routes: dict[str, list[list[float]]] = {}
    route_lengths: list[float] = []
    waypoint_counts: list[int] = []
    for agent_id, (start, goal) in enumerate(zip(starts, assigned_goals)):
        try:
            waypoints = plan_square_obstacle_waypoints(
                start,
                goal,
                obstacles,
                AGENT_RADIUS,
                SYNTHETIC_WORLD_SIZE,
            )
        except NoSquareWaypointPathError as error:
            raise ValueError(
                f"synthetic route validation failed for episode {index}, "
                f"agent {agent_id}"
            ) from error
        route_length = sum(
            math.dist(left, right)
            for left, right in zip(waypoints, waypoints[1:])
        )
        route_lengths.append(route_length)
        waypoint_counts.append(len(waypoints))
        routes[str(agent_id)] = [[float(x), float(y)] for x, y in waypoints]

    max_route_length = max(route_lengths, default=0.0)
    max_timesteps = (
        int(
            math.ceil(
                SYNTHETIC_ROUTE_TIME_FACTOR
                * max_route_length
                / AGENT_BASE_SPEED
            )
        )
        + SYNTHETIC_ROUTE_TIME_BUFFER
    )
    source_payload = {
        "generator_version": SYNTHETIC_GENERATOR_VERSION,
        "episode_index": index,
        "seed": seed,
        "obstacles": obstacles,
    }
    payload: dict[str, object] = {
        "scenario_schema_version": SCENARIO_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "suite": "synthetic_squares",
        "episode_id": f"synthetic_{index:02d}_{_canonical_sha256(source_payload)[:10]}",
        "episode_index": index,
        "seed": seed,
        "runtime_seed": seed,
        "world_size": SYNTHETIC_WORLD_SIZE,
        "coordinate_convention": COORDINATE_CONVENTION,
        "proposal_mode": "map_waypoints",
        "obstacle_sender_scope": "one_step_reachable_closed_ball",
        "maximum_step": MAXIMUM_STEP,
        "max_repair_attempts": MAX_REPAIR_ATTEMPTS,
        "stall_limit": STALL_LIMIT,
        "goal_tolerance": 0.70,
        "arrival_semantics": ARRIVAL_SEMANTICS,
        "agent_count": agent_count,
        "goal_count": goal_count,
        "starts": starts,
        "start_cells": start_cells,
        "start_sides": start_sides,
        "goals": goals,
        "goal_cells": goal_cells,
        "assigned_goal_indices": assigned_goal_indices,
        "assigned_goals": assigned_goals,
        "assigned_goal_cells": tuple(
            goal_cells[goal_index] for goal_index in assigned_goal_indices
        ),
        "agent_radii": (AGENT_RADIUS,) * agent_count,
        "agent_base_speeds": (AGENT_BASE_SPEED,) * agent_count,
        "max_timesteps": max_timesteps,
        "obstacles": obstacles,
        "obstacle_count": len(obstacles),
        "planned_waypoints": routes,
        "route_validation": {
            "planner_version": SYNTHETIC_WAYPOINT_PLANNER_VERSION,
            "all_assigned_routes_validated": True,
            "agent_smoothed_lengths": [
                round(value, 9) for value in route_lengths
            ],
            "agent_waypoint_counts": waypoint_counts,
            "maximum_smoothed_length": round(max_route_length, 9),
            "disc_radius": AGENT_RADIUS,
            "grid_resolution": 0.5,
            "safety_margin": 1.0e-6,
            "time_budget_formula": (
                "ceil(route_time_factor * maximum_smoothed_length / "
                "agent_base_speed) + route_time_buffer"
            ),
            "route_time_factor": SYNTHETIC_ROUTE_TIME_FACTOR,
            "route_time_buffer": SYNTHETIC_ROUTE_TIME_BUFFER,
        },
        "source_type": "deterministic_generator",
        "source_sha256": _canonical_sha256(source_payload),
        "generator_version": SYNTHETIC_GENERATOR_VERSION,
    }
    return ScenarioRecord.from_payload(payload)


def _resolve_division_directory(data_root: Path | str) -> tuple[Path, Path]:
    root = Path(data_root).expanduser().resolve(strict=True)
    if root.name == "divided_world_1":
        return root, root.parent
    division = root / "divided_world_1"
    if not division.is_dir():
        raise FileNotFoundError(f"missing divided_world_1 directory under {root}")
    return division.resolve(strict=True), root


def _load_divided_world(path: Path, *, relative_root: Path) -> _LoadedWorld:
    raw = path.read_bytes()
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"expected a grayscale PNG: {path}")
            image.load()
            pixels = np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"could not decode PNG: {path}") from error
    if pixels.shape != (DIVIDED_WORLD_SIZE, DIVIDED_WORLD_SIZE):
        raise ValueError(f"expected a 50x50 PNG, got {pixels.shape}: {path}")
    values = frozenset(int(value) for value in np.unique(pixels))
    if values != frozenset((0, 255)):
        raise ValueError(f"expected only black=0 and white=255 pixels: {path}")
    if (
        np.any(pixels[0, :] != 0)
        or np.any(pixels[-1, :] != 0)
        or np.any(pixels[:, 0] != 0)
        or np.any(pixels[:, -1] != 0)
    ):
        raise ValueError(f"world boundary must be black: {path}")
    free = pixels == 255
    if not np.any(free):
        raise ValueError(f"world contains no free cell: {path}")
    return _LoadedWorld(
        source_path=path.resolve(strict=True),
        source_relative_path=path.resolve(strict=True).relative_to(relative_root).as_posix(),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_file_size_bytes=len(raw),
        free_mask=free,
    )


def _discover_divided_worlds(data_root: Path | str) -> tuple[_LoadedWorld, ...]:
    division, relative_root = _resolve_division_directory(data_root)
    paths = sorted(path for path in division.rglob("*.png") if path.is_file())
    if len(paths) < DIVIDED_EPISODES:
        raise ValueError(
            f"divided_world_1 requires at least {DIVIDED_EPISODES} PNGs, found {len(paths)}"
        )
    worlds = tuple(_load_divided_world(path, relative_root=relative_root) for path in paths)
    relative_paths = [world.source_relative_path for world in worlds]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("duplicate divided-world relative paths")
    return worlds


def _selection_rank(world: _LoadedWorld) -> str:
    return _stable_rank(
        DIVIDED_SELECTION_VERSION,
        SELECTION_SEED,
        world.source_relative_path,
        world.source_sha256,
    )


def _clear_cells(free_mask: np.ndarray, radius: float) -> tuple[tuple[int, int], ...]:
    # Every endpoint is a unit-cell center.  For radius < 0.5, a free cell's
    # center has strict clearance from all blocked unit cells and the boundary.
    # Complete route clearance is still checked below by
    # plan_smoothed_waypoints for every assigned start--goal pair.
    if not 0.0 <= float(radius) < 0.5:
        raise ValueError("cell-center endpoint selection requires radius < 0.5")
    return tuple(
        (int(column), int(row)) for row, column in np.argwhere(free_mask)
    )


def _side_candidates(
    cells: Sequence[tuple[int, int]],
    side: str,
    *,
    size: int,
) -> tuple[tuple[int, int], ...]:
    if not cells:
        return ()
    minimum_x = min(cell[0] for cell in cells)
    maximum_x = max(cell[0] for cell in cells)
    minimum_y = min(cell[1] for cell in cells)
    maximum_y = max(cell[1] for cell in cells)
    horizontal_depth = max(3, int(math.ceil((maximum_x - minimum_x + 1) / 5.0)))
    vertical_depth = max(3, int(math.ceil((maximum_y - minimum_y + 1) / 5.0)))
    if side == "left":
        return tuple(cell for cell in cells if cell[0] <= minimum_x + horizontal_depth - 1)
    if side == "right":
        return tuple(cell for cell in cells if cell[0] >= maximum_x - horizontal_depth + 1)
    if side == "top":
        return tuple(cell for cell in cells if cell[1] <= minimum_y + vertical_depth - 1)
    if side == "bottom":
        return tuple(cell for cell in cells if cell[1] >= maximum_y - vertical_depth + 1)
    raise ValueError(f"unknown side: {side}")


def _component_labels(free_mask: np.ndarray) -> dict[tuple[int, int], int]:
    labels: dict[tuple[int, int], int] = {}
    component_id = 0
    height, width = free_mask.shape
    for row, column in np.argwhere(free_mask):
        start = int(column), int(row)
        if start in labels:
            continue
        queue = deque((start,))
        labels[start] = component_id
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((0, 1), (1, 0), (-1, 0), (0, -1)):
                neighbor = x + dx, y + dy
                nx, ny = neighbor
                if (
                    0 <= nx < width
                    and 0 <= ny < height
                    and bool(free_mask[ny, nx])
                    and neighbor not in labels
                ):
                    labels[neighbor] = component_id
                    queue.append(neighbor)
        component_id += 1
    return labels


def _select_divided_endpoints(
    world: _LoadedWorld,
    *,
    seed: int,
    agent_count: int,
    goal_count: int,
    side_offset: int,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[str, ...],
    tuple[tuple[int, int], ...],
]:
    clear_cells = _clear_cells(world.free_mask, AGENT_RADIUS)
    labels = _component_labels(world.free_mask)
    component_sizes = Counter(labels[cell] for cell in clear_cells)
    eligible_components = sorted(
        component_sizes,
        key=lambda component: (-component_sizes[component], component),
    )
    requested_sides = _balanced_side_sequence(agent_count, offset=side_offset)

    for component in eligible_components:
        component_cells = tuple(cell for cell in clear_cells if labels[cell] == component)
        side_pools = {
            side: _side_candidates(component_cells, side, size=DIVIDED_WORLD_SIZE)
            for side in SIDE_NAMES
        }
        needed_by_side = Counter(requested_sides)
        if any(len(side_pools[side]) < needed_by_side[side] for side in SIDE_NAMES):
            continue

        starts: list[tuple[int, int]] = []
        start_sides: list[str] = []
        used: set[tuple[int, int]] = set()
        placement_failed = False
        for ordinal, side in enumerate(requested_sides):
            candidates = sorted(
                side_pools[side],
                key=lambda cell: _stable_rank(
                    ENDPOINT_SELECTION_VERSION,
                    seed,
                    "divided_start",
                    side,
                    ordinal,
                    cell[0],
                    cell[1],
                ),
            )
            chosen = next(
                (
                    cell
                    for cell in candidates
                    if cell not in used
                    and all(
                        _cell_distance(cell, other) > 2.0 * AGENT_RADIUS
                        for other in starts
                    )
                ),
                None,
            )
            if chosen is None:
                placement_failed = True
                break
            starts.append(chosen)
            start_sides.append(side)
            used.add(chosen)
        if placement_failed:
            continue

        minimum_x = min(cell[0] for cell in component_cells)
        maximum_x = max(cell[0] for cell in component_cells)
        minimum_y = min(cell[1] for cell in component_cells)
        maximum_y = max(cell[1] for cell in component_cells)
        lower_x = minimum_x + (maximum_x - minimum_x) // 4
        upper_x = maximum_x - (maximum_x - minimum_x) // 4
        lower_y = minimum_y + (maximum_y - minimum_y) // 4
        upper_y = maximum_y - (maximum_y - minimum_y) // 4
        goal_candidates = [
            cell
            for cell in component_cells
            if lower_x <= cell[0] <= upper_x
            and lower_y <= cell[1] <= upper_y
            and cell not in used
            and all(_cell_distance(cell, start) >= 8.0 for start in starts)
        ]
        goal_candidates.sort(
            key=lambda cell: _stable_rank(
                ENDPOINT_SELECTION_VERSION,
                seed,
                "divided_goal",
                cell[0],
                cell[1],
            )
        )
        goals: list[tuple[int, int]] = []
        for candidate in goal_candidates:
            if all(_cell_distance(candidate, other) >= 6.0 for other in goals):
                goals.append(candidate)
            if len(goals) == goal_count:
                return tuple(starts), tuple(start_sides), tuple(goals)

    raise ValueError(
        f"could not construct balanced endpoints for {world.source_relative_path}"
    )


def _build_divided_scenario(index: int, world: _LoadedWorld) -> ScenarioRecord:
    seed = _stable_seed(
        SELECTION_SEED_NAMESPACE,
        SELECTION_SEED,
        "divided_world_1",
        world.source_relative_path,
        world.source_sha256,
    )
    agent_count = _agent_count(index)
    goal_count = _goal_count(index)
    start_cells, start_sides, goal_cells = _select_divided_endpoints(
        world,
        seed=seed,
        agent_count=agent_count,
        goal_count=goal_count,
        side_offset=index % len(SIDE_NAMES),
    )
    assigned_goal_indices = _balanced_goal_indices(
        agent_count,
        goal_count,
        offset=index % goal_count,
    )
    assigned_goal_cells = tuple(
        goal_cells[goal_index] for goal_index in assigned_goal_indices
    )
    starts = tuple(_point(cell) for cell in start_cells)
    goals = tuple(_point(cell) for cell in goal_cells)
    assigned_goals = tuple(_point(cell) for cell in assigned_goal_cells)

    routes: dict[str, list[list[float]]] = {}
    cardinal_steps: list[int] = []
    route_lengths: list[float] = []
    for agent_id, (start, goal) in enumerate(zip(start_cells, assigned_goal_cells)):
        try:
            cell_path = cardinal_shortest_path(world.free_mask, start, goal)
            waypoints = plan_smoothed_waypoints(
                world.free_mask,
                start,
                goal,
                AGENT_RADIUS,
            )
        except NoWaypointPathError as error:
            raise ValueError(
                f"route validation failed for {world.source_relative_path}, agent {agent_id}"
            ) from error
        cardinal_steps.append(len(cell_path) - 1)
        route_length = sum(
            math.dist(left, right) for left, right in zip(waypoints, waypoints[1:])
        )
        route_lengths.append(route_length)
        routes[str(agent_id)] = [[float(x), float(y)] for x, y in waypoints]

    max_route_steps = max(cardinal_steps, default=0)
    max_route_length = max(route_lengths, default=0.0)
    max_timesteps = max(
        DIVIDED_MAX_TIMESTEPS_FLOOR,
        int(math.ceil(DIVIDED_ROUTE_TIME_FACTOR * max_route_length / AGENT_BASE_SPEED))
        + DIVIDED_ROUTE_TIME_BUFFER,
    )
    obstacle_cells = tuple(
        (int(column), int(row)) for row, column in np.argwhere(~world.free_mask)
    )
    obstacles = tuple(
        {"center": [float(x) + 0.5, float(y) + 0.5], "half_size": 0.5}
        for x, y in obstacle_cells
    )
    payload: dict[str, object] = {
        "scenario_schema_version": SCENARIO_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "suite": "divided_world_1",
        "episode_id": f"div1_{index:02d}_{world.source_path.stem}_{world.source_sha256[:10]}",
        "episode_index": index,
        "seed": seed,
        "runtime_seed": seed,
        "world_size": DIVIDED_WORLD_SIZE,
        "coordinate_convention": COORDINATE_CONVENTION,
        "proposal_mode": "map_waypoints",
        "obstacle_sender_scope": "one_step_reachable_closed_ball",
        "maximum_step": MAXIMUM_STEP,
        "max_repair_attempts": MAX_REPAIR_ATTEMPTS,
        "stall_limit": STALL_LIMIT,
        "goal_tolerance": 0.20,
        "arrival_semantics": ARRIVAL_SEMANTICS,
        "agent_count": agent_count,
        "goal_count": goal_count,
        "starts": starts,
        "start_cells": start_cells,
        "start_sides": start_sides,
        "goals": goals,
        "goal_cells": goal_cells,
        "assigned_goal_indices": assigned_goal_indices,
        "assigned_goals": assigned_goals,
        "assigned_goal_cells": assigned_goal_cells,
        "agent_radii": (AGENT_RADIUS,) * agent_count,
        "agent_base_speeds": (AGENT_BASE_SPEED,) * agent_count,
        "max_timesteps": max_timesteps,
        "obstacles": obstacles,
        "obstacle_cells": obstacle_cells,
        "obstacle_count": len(obstacles),
        "planned_waypoints": routes,
        "route_validation": {
            "planner_version": WAYPOINT_PLANNER_VERSION,
            "all_assigned_routes_validated": True,
            "agent_cardinal_steps": cardinal_steps,
            "agent_smoothed_lengths": [round(value, 9) for value in route_lengths],
            "maximum_cardinal_steps": max_route_steps,
            "maximum_smoothed_length": round(max_route_length, 9),
            "disc_radius": AGENT_RADIUS,
        },
        "source_type": "binary_png",
        "source_path": str(world.source_path),
        "source_relative_path": world.source_relative_path,
        "source_sha256": world.source_sha256,
        "source_file_size_bytes": world.source_file_size_bytes,
        "pixel_contract": "black_0_blocked_white_255_free",
        "free_cell_count": int(np.count_nonzero(world.free_mask)),
        "obstacle_cell_count": int(np.count_nonzero(~world.free_mask)),
        "selection_rank_sha256": _selection_rank(world),
    }
    return ScenarioRecord.from_payload(payload)


def _suite_balance(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return {
        "episode_count": len(records),
        "agent_counts": {
            str(key): value
            for key, value in sorted(Counter(int(record["agent_count"]) for record in records).items())
        },
        "goal_location_counts": {
            str(key): value
            for key, value in sorted(Counter(int(record["goal_count"]) for record in records).items())
        },
    }


def build_manifest(
    data_root: Path | str,
    checkpoint_path: Path | str,
    *,
    checkpoint_contract: str = "unspecified",
    typed_threshold_artifact: Path | str | None = None,
    swept_aabb_broad_phase: bool = False,
) -> dict[str, object]:
    """Build the complete locked benchmark manifest before model execution.

    ``data_root`` may be either the parent dataset directory or the
    ``divided_world_1`` directory itself.  Exactly 50 of its 50x50 PNGs are
    selected by a documented SHA-256 rank, without replacement.  The frozen
    checkpoint is read only to record its identity; it is never loaded here.
    ``checkpoint_contract`` locks the runtime adapter independently of scene
    selection so full-view and typed-view results cannot share one output.
    A typed threshold artifact, when supplied, is validated against the exact
    checkpoint and its identity and two effective thresholds are hash-locked.
    """

    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint is not a file: {checkpoint}")
    if checkpoint_contract not in CHECKPOINT_CONTRACTS:
        raise ValueError(
            f"unsupported checkpoint contract: {checkpoint_contract}"
        )
    if swept_aabb_broad_phase and checkpoint_contract not in {
        "swept_raw7",
        "swept_typed_raw7",
    }:
        raise ValueError(
            "swept-AABB broad phase requires a swept checkpoint contract"
        )
    if (
        typed_threshold_artifact is not None
        and checkpoint_contract != "swept_typed_raw7"
    ):
        raise ValueError(
            "typed threshold artifacts require swept_typed_raw7"
        )
    checkpoint_sha256 = _sha256_file(checkpoint)
    threshold_lock = None
    if typed_threshold_artifact is not None:
        threshold_lock = load_typed_threshold_artifact(
            typed_threshold_artifact,
            expected_checkpoint_sha256=checkpoint_sha256,
        ).manifest_lock()

    synthetic_records = [_build_synthetic_scenario(index) for index in range(SYNTHETIC_EPISODES)]
    source_pool = _discover_divided_worlds(data_root)
    selected_worlds = sorted(
        source_pool,
        key=lambda world: (
            _selection_rank(world),
            world.source_relative_path,
        ),
    )[:DIVIDED_EPISODES]
    if len({world.source_relative_path for world in selected_worlds}) != DIVIDED_EPISODES:
        raise AssertionError("divided-world selection was not without replacement")
    divided_records = [
        _build_divided_scenario(index, world)
        for index, world in enumerate(selected_worlds)
    ]

    synthetic = [record.as_dict() for record in synthetic_records]
    divided = [record.as_dict() for record in divided_records]
    episodes = synthetic + divided
    source_pool_identity = _canonical_sha256(
        [
            [world.source_relative_path, world.source_sha256]
            for world in sorted(source_pool, key=lambda item: item.source_relative_path)
        ]
    )
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "arrival_semantics": ARRIVAL_SEMANTICS,
        "selection": {
            "frozen_before_model_execution": True,
            "uses_model_outputs": False,
            "uses_controller_outcomes": False,
            "selection_seed": SELECTION_SEED,
            "selection_seed_namespace": SELECTION_SEED_NAMESPACE,
            "synthetic_generator_version": SYNTHETIC_GENERATOR_VERSION,
            "divided_selection_version": DIVIDED_SELECTION_VERSION,
            "endpoint_selection_version": ENDPOINT_SELECTION_VERSION,
            "waypoint_planner_version": WAYPOINT_PLANNER_VERSION,
            "synthetic_waypoint_planner_version": (
                SYNTHETIC_WAYPOINT_PLANNER_VERSION
            ),
            "divided_source_pool_count": len(source_pool),
            "divided_source_pool_identity_sha256": source_pool_identity,
            "divided_selected_without_replacement": True,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "filename": checkpoint.name,
            "sha256": checkpoint_sha256,
            "runtime_contract": checkpoint_contract,
            **(
                {"typed_threshold_artifact": threshold_lock}
                if threshold_lock is not None
                else {}
            ),
            **(
                {
                    "runtime_options": {
                        "swept_aabb_broad_phase": True,
                    }
                }
                if swept_aabb_broad_phase
                else {}
            ),
        },
        "suite_summary": {
            "synthetic_squares": _suite_balance(synthetic),
            "divided_world_1": {
                **_suite_balance(divided),
                "source_range_counts": {
                    key: value
                    for key, value in sorted(
                        Counter(
                            Path(str(record["source_relative_path"])).parent.name
                            for record in divided
                        ).items()
                    )
                },
            },
            "total_episodes": len(episodes),
        },
        "episodes": episodes,
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    return manifest


def write_manifest(path: Path | str, manifest: Mapping[str, object]) -> None:
    """Atomically write a canonical, human-readable JSON manifest."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


__all__ = [
    "ARRIVAL_SEMANTICS",
    "CHECKPOINT_CONTRACTS",
    "COORDINATE_CONVENTION",
    "DIRECT_GOAL_PROTOCOL_VERSION",
    "LEGACY_DIRECT_GOAL_PROTOCOL_VERSION",
    "LEGACY_PROTOCOL_VERSIONS",
    "MOVING_ONLY_PROTOCOL_VERSION",
    "PROTOCOL_VERSION",
    "SCHEMA_VERSION",
    "STRICT_DIRECT_GOAL_PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "ScenarioRecord",
    "build_manifest",
    "write_manifest",
]
