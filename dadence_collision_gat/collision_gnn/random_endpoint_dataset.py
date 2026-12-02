from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from .config import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    BOUNDARY_MARGINS,
    WORLD_SIZE,
)
from .graph import (
    MovingState,
    ObstacleState,
    build_graph,
    endpoint_labels,
    validate_raw7_graph,
)
from .targeted_dataset import sample_action_speed


MODE_NAMES = (
    "random",
    "agent_collision",
    "agent_near_miss",
    "obstacle_collision",
    "obstacle_near_miss",
)


def random_direction(rng: np.random.Generator) -> np.ndarray:
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    return np.array([np.cos(angle), np.sin(angle)], dtype=float)


def sample_obstacles(
    rng: np.random.Generator,
    count: int,
) -> List[ObstacleState]:
    return [
        ObstacleState(
            obstacle_id=1000 + idx,
            position=rng.uniform(2.0, WORLD_SIZE - 2.0, size=2),
            half_size=float(rng.uniform(0.45, 1.00)),
        )
        for idx in range(count)
    ]


def sample_movers(
    rng: np.random.Generator,
    count: int,
) -> List[MovingState]:
    movers = []
    for idx in range(count):
        action = sample_action_speed(rng)
        movers.append(
            MovingState(
                agent_id=idx,
                position=rng.uniform(0.5, WORLD_SIZE - 0.5, size=2),
                direction=random_direction(rng),
                speed=action.speed,
                radius=float(rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX)),
                base_speed=action.base_speed,
            )
        )
    return movers


def force_agent_endpoint(
    rng: np.random.Generator,
    movers: List[MovingState],
    colliding: bool,
) -> Tuple[int, int]:
    first_idx, second_idx = rng.choice(len(movers), size=2, replace=False)
    first_idx = int(first_idx)
    second_idx = int(second_idx)
    first = movers[first_idx]
    second = movers[second_idx]
    margin = float(rng.choice(BOUNDARY_MARGINS))
    required = first.radius + second.radius
    separation = required - margin if colliding else required + margin

    for _ in range(1000):
        center = rng.uniform(2.0, WORLD_SIZE - 2.0, size=2)
        axis = random_direction(rng)
        first_action = sample_action_speed(rng)
        second_action = sample_action_speed(rng)
        first_direction = random_direction(rng)
        second_direction = random_direction(rng)
        first_future = center - 0.5 * separation * axis
        second_future = center + 0.5 * separation * axis
        first_start = first_future - first_action.speed * first_direction
        second_start = second_future - second_action.speed * second_direction
        if bool(np.all(first_start >= 0.25)) and bool(
            np.all(first_start <= WORLD_SIZE - 0.25)
        ) and bool(np.all(second_start >= 0.25)) and bool(
            np.all(second_start <= WORLD_SIZE - 0.25)
        ):
            movers[first_idx] = MovingState(
                first.agent_id,
                first_start,
                first_direction,
                first_action.speed,
                first.radius,
                first_action.base_speed,
            )
            movers[second_idx] = MovingState(
                second.agent_id,
                second_start,
                second_direction,
                second_action.speed,
                second.radius,
                second_action.base_speed,
            )
            return first_idx, second_idx
    raise RuntimeError("Unable to force an agent endpoint pair")


def force_obstacle_endpoint(
    rng: np.random.Generator,
    movers: List[MovingState],
    obstacles: Sequence[ObstacleState],
    colliding: bool,
) -> Tuple[int, int]:
    mover_idx = int(rng.integers(0, len(movers)))
    obstacle_idx = int(rng.integers(0, len(obstacles)))
    mover = movers[mover_idx]
    obstacle = obstacles[obstacle_idx]
    margin = float(rng.choice(BOUNDARY_MARGINS))
    expanded = mover.radius + obstacle.half_size

    normals = (
        np.array([-1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 1.0]),
    )
    normal = normals[int(rng.integers(0, len(normals)))]
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    final_normal = expanded - margin if colliding else expanded + margin

    for _ in range(1000):
        action = sample_action_speed(rng)
        direction = random_direction(rng)
        tangent_offset = float(rng.uniform(-0.75, 0.75)) * expanded
        future = (
            obstacle.position
            + final_normal * normal
            + tangent_offset * tangent
        )
        start = future - action.speed * direction
        if bool(np.all(start >= 0.25)) and bool(
            np.all(start <= WORLD_SIZE - 0.25)
        ):
            movers[mover_idx] = MovingState(
                mover.agent_id,
                start,
                direction,
                action.speed,
                mover.radius,
                action.base_speed,
            )
            return mover_idx, obstacle_idx
    raise RuntimeError("Unable to force an obstacle endpoint pair")


def generate_random_endpoint_graph(
    scenario_id: int,
    split_code: int,
    seed: int,
) -> Data:
    for attempt in range(200):
        rng = np.random.default_rng(seed + attempt * 100_003)
        num_movers = int(rng.integers(2, 11))
        num_obstacles = int(rng.integers(1, 6))
        obstacles = sample_obstacles(rng, num_obstacles)
        movers = sample_movers(rng, num_movers)
        mode_code = int(rng.choice(5, p=(0.40, 0.15, 0.15, 0.15, 0.15)))
        focus_indices: Tuple[int, ...] = ()
        expected_focus = -1
        partner_id = -1

        if mode_code in (1, 2):
            first, second = force_agent_endpoint(
                rng,
                movers,
                colliding=mode_code == 1,
            )
            focus_indices = (first, second)
            expected_focus = int(mode_code == 1)
            partner_id = movers[second].agent_id
        elif mode_code in (3, 4):
            mover_idx, obstacle_idx = force_obstacle_endpoint(
                rng,
                movers,
                obstacles,
                colliding=mode_code == 3,
            )
            focus_indices = (mover_idx,)
            expected_focus = int(mode_code == 3)
            partner_id = obstacles[obstacle_idx].obstacle_id

        labels, _ = endpoint_labels(movers, obstacles, WORLD_SIZE)
        if focus_indices and not all(
            int(labels[index]) == expected_focus for index in focus_indices
        ):
            continue

        data = build_graph(movers, obstacles, labels)
        focus_mask = torch.zeros(data.x.size(0), dtype=torch.bool)
        if focus_indices:
            focus_mask[list(focus_indices)] = True
        data.focus_mask = focus_mask
        data.scenario_id = torch.tensor([scenario_id], dtype=torch.long)
        data.split_code = torch.tensor([split_code], dtype=torch.long)
        data.mode_code = torch.tensor([mode_code], dtype=torch.long)
        data.expected_focus_label = torch.tensor([expected_focus], dtype=torch.long)
        data.focus_partner_id = torch.tensor([partner_id], dtype=torch.long)
        validate_raw7_graph(data)
        return data

    raise RuntimeError(f"Unable to generate random endpoint graph {scenario_id}")


def generate_random_endpoint_split(
    count: int,
    split_code: int,
    seed: int,
    scenario_offset: int,
) -> List[Data]:
    return [
        generate_random_endpoint_graph(
            scenario_id=scenario_offset + index,
            split_code=split_code,
            seed=seed + index * 10_007,
        )
        for index in range(count)
    ]
