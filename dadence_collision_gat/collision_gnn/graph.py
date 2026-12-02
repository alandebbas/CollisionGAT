from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data


@dataclass
class MovingState:
    agent_id: int
    position: np.ndarray
    direction: np.ndarray
    speed: float
    radius: float
    base_speed: float = 1.0


@dataclass
class ObstacleState:
    obstacle_id: int
    position: np.ndarray
    half_size: float


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return np.zeros(2, dtype=float)
    return np.asarray(vector, dtype=float) / norm


def endpoint_labels(
    movers: Sequence[MovingState],
    obstacles: Sequence[ObstacleState],
    world_size: float,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    future_positions = [
        np.clip(
            mover.position + mover.speed * mover.direction,
            0.0,
            world_size,
        )
        for mover in movers
    ]
    labels = np.zeros(len(movers), dtype=np.float32)
    events: List[Dict[str, object]] = []

    for first in range(len(movers)):
        for second in range(first + 1, len(movers)):
            distance = float(
                np.linalg.norm(future_positions[first] - future_positions[second])
            )
            required = movers[first].radius + movers[second].radius
            if distance <= required:
                labels[first] = 1.0
                labels[second] = 1.0
                events.append(
                    {
                        "type": "agent_agent",
                        "a": movers[first].agent_id,
                        "b": movers[second].agent_id,
                        "margin": distance - required,
                    }
                )

    for mover_idx, mover in enumerate(movers):
        future = future_positions[mover_idx]
        for obstacle in obstacles:
            delta = np.abs(future - obstacle.position)
            expanded = mover.radius + obstacle.half_size
            margin_x = float(delta[0] - expanded)
            margin_y = float(delta[1] - expanded)
            if margin_x <= 0.0 and margin_y <= 0.0:
                labels[mover_idx] = 1.0
                events.append(
                    {
                        "type": "agent_square_obstacle",
                        "a": mover.agent_id,
                        "b": obstacle.obstacle_id,
                        "margin_x": margin_x,
                        "margin_y": margin_y,
                        "margin": max(margin_x, margin_y),
                    }
                )

    return labels, events


def build_graph(
    movers: Sequence[MovingState],
    obstacles: Sequence[ObstacleState],
    labels: np.ndarray,
) -> Data:
    if not movers:
        raise ValueError("At least one moving agent is required")

    all_positions = [mover.position for mover in movers]
    all_positions.extend(obstacle.position for obstacle in obstacles)
    centroid = np.mean(np.stack(all_positions, axis=0), axis=0)

    x_rows = []
    active_ids = []
    for mover in movers:
        centered = mover.position - centroid
        x_rows.append(
            [
                float(centered[0]),
                float(centered[1]),
                float(mover.direction[0]),
                float(mover.direction[1]),
                float(mover.speed),
                float(mover.radius),
                0.0,
            ]
        )
        active_ids.append(mover.agent_id)

    for obstacle in obstacles:
        centered = obstacle.position - centroid
        x_rows.append(
            [
                float(centered[0]),
                float(centered[1]),
                0.0,
                0.0,
                0.0,
                float(obstacle.half_size),
                1.0,
            ]
        )
        active_ids.append(obstacle.obstacle_id)

    num_movers = len(movers)
    num_nodes = num_movers + len(obstacles)
    moving_mask = torch.zeros(num_nodes, dtype=torch.bool)
    moving_mask[:num_movers] = True
    obstacle_mask = ~moving_mask

    y = torch.full((num_nodes,), -1.0, dtype=torch.float32)
    y[:num_movers] = torch.as_tensor(labels, dtype=torch.float32)

    edge_source = []
    edge_target = []
    for source in range(num_nodes):
        for target in range(num_movers):
            if source == target:
                continue
            edge_source.append(source)
            edge_target.append(target)

    edge_index = torch.tensor(
        [edge_source, edge_target],
        dtype=torch.long,
    )

    return Data(
        x=torch.tensor(x_rows, dtype=torch.float32),
        edge_index=edge_index,
        y=y,
        moving_mask=moving_mask,
        loss_mask=moving_mask.clone(),
        obstacle_mask=obstacle_mask,
        active_ids=torch.tensor(active_ids, dtype=torch.long),
        num_moving_agents=num_movers,
        num_obstacles=len(obstacles),
    )


def build_runtime_graph(
    agents: Sequence[object],
    directions: Dict[int, np.ndarray],
    device: torch.device,
) -> Tuple[Data, List[int], List[int]]:
    active = [agent for agent in agents if agent.active]
    if not active:
        raise ValueError("Cannot build a graph with no active entities")

    positions = np.stack([agent.position for agent in active], axis=0)
    centroid = np.mean(positions, axis=0)

    rows = []
    active_ids = []
    moving_indices = []
    for local_idx, agent in enumerate(active):
        centered = agent.position - centroid
        if agent.is_obstacle:
            direction = np.zeros(2, dtype=float)
            speed = 0.0
            obstacle_flag = 1.0
        else:
            direction = np.asarray(directions[agent.agent_id], dtype=float)
            speed = float(agent.current_speed)
            obstacle_flag = 0.0
            moving_indices.append(local_idx)

        rows.append(
            [
                float(centered[0]),
                float(centered[1]),
                float(direction[0]),
                float(direction[1]),
                speed,
                float(agent.radius),
                obstacle_flag,
            ]
        )
        active_ids.append(agent.agent_id)

    edge_source = []
    edge_target = []
    for source_idx, source_agent in enumerate(active):
        for target_idx, target_agent in enumerate(active):
            if source_idx == target_idx or target_agent.is_obstacle:
                continue
            edge_source.append(source_idx)
            edge_target.append(target_idx)

    edge_index = torch.tensor(
        [edge_source, edge_target],
        dtype=torch.long,
        device=device,
    )
    data = Data(
        x=torch.tensor(rows, dtype=torch.float32, device=device),
        edge_index=edge_index,
    )
    return data, active_ids, moving_indices


def validate_raw7_graph(data: Data) -> None:
    if data.x.ndim != 2 or data.x.size(1) != 7:
        raise ValueError(f"Expected x with shape [nodes, 7], got {tuple(data.x.shape)}")
    if data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if data.moving_mask.dtype != torch.bool:
        raise ValueError("moving_mask must be boolean")
    if not torch.all(data.y[data.obstacle_mask] == -1):
        raise ValueError("Obstacle labels must be -1")
    if data.edge_index.numel() > 0:
        obstacle_targets = data.obstacle_mask[data.edge_index[1]]
        if bool(obstacle_targets.any()):
            raise ValueError("Obstacle nodes cannot be edge targets")
