from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from torch_geometric.data import Data

from .config import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    FIXED_OBSTACLE_POSITIONS,
    INITIAL_ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    NUM_MOVING_AGENTS,
    OBSTACLE_HALF_SIZE,
    WORLD_SIZE,
)
from .graph import (
    MovingState,
    ObstacleState,
    build_graph,
    endpoint_labels,
    validate_raw7_graph,
)


LEGACY_ROLLOUT_SEED_MAX = 9_999_999
DEFAULT_TRAIN_ROLLOUT_SEED_START = 10_000_000
DEFAULT_VAL_ROLLOUT_SEED_START = 20_000_000
DEFAULT_TEST_ROLLOUT_SEED_START = 30_000_000
ACTION_SEED_OFFSET = 1_000_000_000
MAX_STEPS_PER_ROLLOUT = 60
GOAL_RADIUS = 0.7
START_REGION_LOW = 0.5
START_REGION_HIGH = 3.0
BASE_SPEED_MIN = 0.5
BASE_SPEED_MAX = 1.2
GOAL = np.array([WORLD_SIZE - 1.0, WORLD_SIZE - 1.0], dtype=float)


@dataclass
class GoalMover:
    agent_id: int
    position: np.ndarray
    radius: float
    base_speed: float
    active: bool = True


def fixed_obstacles() -> List[ObstacleState]:
    return [
        ObstacleState(
            obstacle_id=1000 + index,
            position=np.asarray(position, dtype=float),
            half_size=OBSTACLE_HALF_SIZE,
        )
        for index, position in enumerate(FIXED_OBSTACLE_POSITIONS)
    ]


def initialize_goal_movers(rollout_seed: int) -> List[GoalMover]:
    """Match the legacy clustered-world initializer for one explicit seed."""
    if rollout_seed <= LEGACY_ROLLOUT_SEED_MAX:
        raise ValueError(
            f"Fresh rollout seed must exceed {LEGACY_ROLLOUT_SEED_MAX}: "
            f"{rollout_seed}"
        )

    rng = np.random.default_rng(rollout_seed)
    movers = []
    for agent_id in range(NUM_MOVING_AGENTS):
        movers.append(
            GoalMover(
                agent_id=agent_id,
                position=rng.uniform(
                    START_REGION_LOW,
                    START_REGION_HIGH,
                    size=2,
                ),
                radius=float(rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX)),
                base_speed=float(rng.uniform(BASE_SPEED_MIN, BASE_SPEED_MAX)),
            )
        )
    return movers


def action_seed_for_rollout(rollout_seed: int) -> int:
    return rollout_seed + ACTION_SEED_OFFSET


def legacy_normalize(vector: np.ndarray) -> np.ndarray:
    """Use the original goal-motion collector's normalization tolerance."""
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return np.zeros_like(vector)
    return vector / norm


def active_action_states(
    movers: Sequence[GoalMover],
    rng: np.random.Generator,
) -> List[MovingState]:
    states = []
    for mover in movers:
        if not mover.active:
            continue
        states.append(
            MovingState(
                agent_id=mover.agent_id,
                position=mover.position.copy(),
                direction=legacy_normalize(GOAL - mover.position),
                speed=float(
                    rng.uniform(
                        INITIAL_ACTION_SPEED_MIN,
                        INITIAL_ACTION_SPEED_MAX,
                    )
                ),
                radius=mover.radius,
                base_speed=mover.base_speed,
            )
        )
    return states


def execute_actions(
    movers_by_id: Dict[int, GoalMover],
    action_states: Sequence[MovingState],
) -> None:
    for state in action_states:
        mover = movers_by_id[state.agent_id]
        mover.position = np.clip(
            mover.position + state.speed * state.direction,
            0.0,
            WORLD_SIZE,
        )
        if float(np.linalg.norm(mover.position - GOAL)) <= GOAL_RADIUS:
            mover.active = False


def generate_goal_rollout(
    rollout_seed: int,
    split_code: int,
    max_steps: int = MAX_STEPS_PER_ROLLOUT,
) -> List[Data]:
    """Generate one complete rollout without reading or writing legacy files."""
    movers = initialize_goal_movers(rollout_seed)
    movers_by_id = {mover.agent_id: mover for mover in movers}
    obstacles = fixed_obstacles()
    action_seed = action_seed_for_rollout(rollout_seed)
    action_rng = np.random.default_rng(action_seed)
    graphs: List[Data] = []

    for step_idx in range(max_steps):
        action_states = active_action_states(movers, action_rng)
        if not action_states:
            break

        labels, _ = endpoint_labels(action_states, obstacles, WORLD_SIZE)
        graph = build_graph(action_states, obstacles, labels)
        graph.rollout_seed = rollout_seed
        graph.action_seed = action_seed
        graph.rollout_idx = rollout_seed
        graph.step_idx = step_idx
        graph.split_code = split_code
        validate_raw7_graph(graph)
        graphs.append(graph)

        execute_actions(movers_by_id, action_states)

    return graphs


def collect_goal_split(
    target_graphs: int,
    split_code: int,
    rollout_seed_start: int,
    max_rollouts: int = 10_000,
) -> Tuple[List[Data], List[int]]:
    if target_graphs <= 0:
        raise ValueError("target_graphs must be positive")
    if rollout_seed_start <= LEGACY_ROLLOUT_SEED_MAX:
        raise ValueError(
            "Fresh split seeds must be outside the legacy collector range"
        )

    graphs: List[Data] = []
    used_rollout_seeds: List[int] = []
    for offset in range(max_rollouts):
        rollout_seed = rollout_seed_start + offset
        rollout = generate_goal_rollout(rollout_seed, split_code)
        if not rollout:
            continue
        used_rollout_seeds.append(rollout_seed)
        remaining = target_graphs - len(graphs)
        graphs.extend(rollout[:remaining])
        if len(graphs) == target_graphs:
            break

    if len(graphs) != target_graphs:
        raise RuntimeError(
            f"Collected {len(graphs)} of {target_graphs} requested graphs after "
            f"{max_rollouts} rollouts"
        )
    return graphs, used_rollout_seeds


def assert_disjoint_rollout_seeds(
    val_rollout_seeds: Sequence[int],
    test_rollout_seeds: Sequence[int],
) -> None:
    val_set = set(val_rollout_seeds)
    test_set = set(test_rollout_seeds)
    overlap = val_set & test_set
    if overlap:
        raise ValueError(f"Validation/test rollout seed overlap: {sorted(overlap)}")
    if any(seed <= LEGACY_ROLLOUT_SEED_MAX for seed in val_set | test_set):
        raise ValueError("Fresh rollout seed falls inside the legacy seed range")
