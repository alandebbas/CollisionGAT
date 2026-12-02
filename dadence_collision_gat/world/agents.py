from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Agent:
    agent_id: int
    position: np.ndarray
    radius: float
    base_speed: float
    current_speed: float
    is_obstacle: bool = False
    active: bool = True


@dataclass
class StepLog:
    timestep: int
    positions: Dict[int, np.ndarray]
    directions: Dict[int, np.ndarray]
    probabilities: Dict[int, float]
    predictions: Dict[int, int]
    repaired_agent: Optional[int]
    suspicious_pair: Optional[Tuple[int, int]]
    improved_agent: Optional[int]
    num_active_agents: int
    repair_attempts: int


def initialize_moving_agents(
    num_agents: int,
    world_size: float,
    start_mode: str = "clustered",
    start_region_size: float = 3.0,
    min_radius: float = 0.15,
    max_radius: float = 0.35,
    min_speed: float = 0.5,
    max_speed: float = 1.2,
    seed: int = 0,
    avoid_initial_overlaps: bool = False,
    max_position_attempts: int = 10_000,
) -> List[Agent]:
    rng = np.random.default_rng(seed)
    agents = []

    for agent_id in range(num_agents):
        if start_mode == "clustered":
            position = rng.uniform(
                low=0.5,
                high=start_region_size,
                size=2,
            )

        elif start_mode == "scattered":
            position = rng.uniform(
                low=1.0,
                high=world_size - 4.0,
                size=2,
            )

        else:
            raise ValueError(
                f"Unknown start_mode={start_mode}. "
                "Use 'clustered' or 'scattered'."
            )

        radius = float(rng.uniform(min_radius, max_radius))
        speed = float(rng.uniform(min_speed, max_speed))

        if avoid_initial_overlaps:
            for _ in range(max_position_attempts):
                if all(
                    float(np.linalg.norm(position - other.position))
                    > radius + other.radius
                    for other in agents
                ):
                    break
                if start_mode == "clustered":
                    position = rng.uniform(
                        low=0.5,
                        high=start_region_size,
                        size=2,
                    )
                else:
                    position = rng.uniform(
                        low=1.0,
                        high=world_size - 4.0,
                        size=2,
                    )
            else:
                raise RuntimeError(
                    "Could not sample collision-free initial agent positions"
                )

        agents.append(
            Agent(
                agent_id=agent_id,
                position=position,
                radius=radius,
                base_speed=speed,
                current_speed=speed,
                is_obstacle=False,
                active=True,
            )
        )

    return agents


def initialize_obstacles(
    obstacle_positions: List[Tuple[float, float]],
    obstacle_radius: float,
    obstacle_id_start: int = 1000,
) -> List[Agent]:
    obstacles = []

    for obstacle_idx, position in enumerate(obstacle_positions):
        obstacle_id = obstacle_id_start + obstacle_idx

        obstacles.append(
            Agent(
                agent_id=obstacle_id,
                position=np.array(position, dtype=float),
                radius=obstacle_radius,
                base_speed=0.0,
                current_speed=0.0,
                is_obstacle=True,
                active=True,
            )
        )

    return obstacles


def initialize_world_entities(
    num_agents: int,
    world_size: float,
    start_mode: str,
    min_radius: float,
    max_radius: float,
    use_obstacles: bool,
    obstacle_positions: List[Tuple[float, float]],
    obstacle_radius: float,
    seed: int,
    avoid_initial_overlaps: bool = False,
) -> List[Agent]:
    moving_agents = initialize_moving_agents(
        num_agents=num_agents,
        world_size=world_size,
        start_mode=start_mode,
        min_radius=min_radius,
        max_radius=max_radius,
        seed=seed,
        avoid_initial_overlaps=avoid_initial_overlaps,
    )

    if not use_obstacles:
        return moving_agents

    obstacles = initialize_obstacles(
        obstacle_positions=obstacle_positions,
        obstacle_radius=obstacle_radius,
    )

    return moving_agents + obstacles


def get_moving_agents(agents: List[Agent]) -> List[Agent]:
    return [
        agent
        for agent in agents
        if agent.active and not agent.is_obstacle
    ]


def get_obstacles(agents: List[Agent]) -> List[Agent]:
    return [
        agent
        for agent in agents
        if agent.is_obstacle
    ]
