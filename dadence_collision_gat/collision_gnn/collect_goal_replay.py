import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch_geometric.data import Data

from ..world.agents import Agent, get_moving_agents, initialize_world_entities
from ..world.audit import get_actual_collision_events
from ..world.geometry import clip_to_world, distance, normalize
from .config import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    FIXED_OBSTACLE_POSITIONS,
    INITIAL_ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    LEGACY_GOAL_TEST_PATH,
    LEGACY_GOAL_TRAIN_PATH,
    LEGACY_GOAL_VAL_PATH,
    OBSTACLE_HALF_SIZE,
    PROJECT_DIR,
    WORLD_SIZE,
    ensure_artifact_dirs,
)

GOAL = np.array([WORLD_SIZE - 1.0, WORLD_SIZE - 1.0], dtype=float)

DEFAULT_NUM_GRAPHS = 50_000
NUM_AGENTS = 10
MAX_STEPS_PER_ROLLOUT = 60
GOAL_RADIUS = 0.7

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

DEFAULT_SEED = 12345


def clone_agents(agents: List[Agent]) -> List[Agent]:
    cloned = []

    for agent in agents:
        cloned.append(
            Agent(
                agent_id=agent.agent_id,
                position=agent.position.copy(),
                radius=float(agent.radius),
                base_speed=float(agent.base_speed),
                current_speed=float(agent.current_speed),
                is_obstacle=bool(agent.is_obstacle),
                active=bool(agent.active),
            )
        )

    return cloned


def propose_goal_actions(
    agents: List[Agent],
    rng: np.random.Generator,
) -> Dict[int, np.ndarray]:
    directions = {}

    for agent in agents:
        if not agent.active:
            continue

        if agent.is_obstacle:
            directions[agent.agent_id] = np.array([0.0, 0.0], dtype=float)
            agent.current_speed = 0.0
            continue

        directions[agent.agent_id] = normalize(GOAL - agent.position)

        agent.current_speed = float(
            rng.uniform(INITIAL_ACTION_SPEED_MIN, INITIAL_ACTION_SPEED_MAX)
        )

    return directions


def build_goal_motion_graph(
    agents: List[Agent],
    directions: Dict[int, np.ndarray],
    y_by_agent_id: Dict[int, int],
) -> Data:
    active_agents = [
        agent
        for agent in agents
        if agent.active
    ]

    if len(active_agents) == 0:
        raise ValueError("Cannot build graph with zero active agents.")

    active_ids = [
        agent.agent_id
        for agent in active_agents
    ]

    all_positions = np.stack(
        [
            agent.position
            for agent in active_agents
        ],
        axis=0,
    )

    centroid = np.mean(all_positions, axis=0)

    x_list = []
    y_list = []
    moving_mask = []
    obstacle_mask = []

    for agent in active_agents:
        centered_position = agent.position - centroid

        if agent.is_obstacle:
            d = np.array([0.0, 0.0], dtype=float)
            speed = 0.0
            is_obstacle = 1.0
            y = -1
            is_moving = False
        else:
            d = directions[agent.agent_id]
            speed = float(agent.current_speed)
            is_obstacle = 0.0
            y = int(y_by_agent_id.get(agent.agent_id, 0))
            is_moving = True

        features = [
            float(centered_position[0]),
            float(centered_position[1]),
            float(d[0]),
            float(d[1]),
            float(speed),
            float(agent.radius),
            float(is_obstacle),
        ]

        x_list.append(features)
        y_list.append(y)
        moving_mask.append(is_moving)
        obstacle_mask.append(bool(agent.is_obstacle))

    edge_src = []
    edge_dst = []

    n = len(active_agents)

    for src_idx in range(n):
        src_agent = active_agents[src_idx]

        for dst_idx in range(n):
            dst_agent = active_agents[dst_idx]

            if src_idx == dst_idx:
                continue

            # Same convention as model_wrapper.py:
            #   moving -> moving
            #   obstacle -> moving
            #   no moving -> obstacle
            #   no obstacle -> obstacle
            if dst_agent.is_obstacle:
                continue

            edge_src.append(src_idx)
            edge_dst.append(dst_idx)

    if len(edge_src) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(
            [edge_src, edge_dst],
            dtype=torch.long,
        )

    data = Data(
        x=torch.tensor(x_list, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(y_list, dtype=torch.float32),
        moving_mask=torch.tensor(moving_mask, dtype=torch.bool),
        obstacle_mask=torch.tensor(obstacle_mask, dtype=torch.bool),
        active_ids=torch.tensor(active_ids, dtype=torch.long),
    )

    return data


def compute_labels_after_hypothetical_move(
    agents: List[Agent],
    directions: Dict[int, np.ndarray],
) -> Dict[int, int]:
    future_agents = clone_agents(agents)

    for agent in future_agents:
        if not agent.active:
            continue

        if agent.is_obstacle:
            continue

        direction = directions[agent.agent_id]
        agent.position = agent.position + agent.current_speed * direction
        agent.position = clip_to_world(agent.position, WORLD_SIZE)

    collision_events = get_actual_collision_events(future_agents)

    y_by_agent_id = {
        agent.agent_id: 0
        for agent in future_agents
        if agent.active and not agent.is_obstacle
    }

    for event in collision_events:
        a = event["a"]
        b = event["b"]

        if a in y_by_agent_id:
            y_by_agent_id[a] = 1

        if b in y_by_agent_id:
            y_by_agent_id[b] = 1

    return y_by_agent_id


def execute_actions(
    agents: List[Agent],
    directions: Dict[int, np.ndarray],
) -> None:
    for agent in agents:
        if not agent.active:
            continue

        if agent.is_obstacle:
            continue

        direction = directions[agent.agent_id]
        agent.position = agent.position + agent.current_speed * direction
        agent.position = clip_to_world(agent.position, WORLD_SIZE)

        if distance(agent.position, GOAL) <= GOAL_RADIUS:
            agent.active = False


def collect_dataset(num_graphs: int, seed: int) -> List[Data]:
    """Recreate the historical snapshot-shuffled goal replay.

    This split is retained only to reproduce the published training recipe. It
    must not be used as clean validation or test evidence.
    """

    if num_graphs <= 0:
        raise ValueError("num_graphs must be positive")
    rng = np.random.default_rng(seed)

    graphs = []
    rollout_idx = 0

    while len(graphs) < num_graphs:
        rollout_seed = int(rng.integers(0, 10_000_000))

        agents = initialize_world_entities(
            num_agents=NUM_AGENTS,
            world_size=WORLD_SIZE,
            start_mode="clustered",
            min_radius=AGENT_RADIUS_MIN,
            max_radius=AGENT_RADIUS_MAX,
            use_obstacles=True,
            obstacle_positions=list(FIXED_OBSTACLE_POSITIONS),
            obstacle_radius=OBSTACLE_HALF_SIZE,
            seed=rollout_seed,
        )

        for step in range(MAX_STEPS_PER_ROLLOUT):
            moving_agents = get_moving_agents(agents)

            if len(moving_agents) == 0:
                break

            directions = propose_goal_actions(
                agents=agents,
                rng=rng,
            )

            y_by_agent_id = compute_labels_after_hypothetical_move(
                agents=agents,
                directions=directions,
            )

            graph = build_goal_motion_graph(
                agents=agents,
                directions=directions,
                y_by_agent_id=y_by_agent_id,
            )

            graph.rollout_idx = rollout_idx
            graph.step_idx = step

            graphs.append(graph)

            if len(graphs) % 1000 == 0:
                positives = int(
                    sum(
                        int(g.y[g.moving_mask].sum().item())
                        for g in graphs[-1000:]
                    )
                )
                moving_nodes = int(
                    sum(
                        int(g.moving_mask.sum().item())
                        for g in graphs[-1000:]
                    )
                )
                rate = positives / max(moving_nodes, 1)

                print(
                    f"collected {len(graphs):>6} / {num_graphs} graphs | "
                    f"last-1000 positive moving-node rate={rate:.4f}",
                    flush=True,
                )

            execute_actions(
                agents=agents,
                directions=directions,
            )

            if len(graphs) >= num_graphs:
                break

        rollout_idx += 1

    return graphs


def split_and_save(graphs: List[Data], seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed + 1)

    indices = np.arange(len(graphs))
    rng.shuffle(indices)

    n_total = len(graphs)
    n_train = int(TRAIN_RATIO * n_total)
    n_val = int(VAL_RATIO * n_total)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    train_graphs = [graphs[int(i)] for i in train_indices]
    val_graphs = [graphs[int(i)] for i in val_indices]
    test_graphs = [graphs[int(i)] for i in test_indices]

    train_path = LEGACY_GOAL_TRAIN_PATH
    val_path = LEGACY_GOAL_VAL_PATH
    test_path = LEGACY_GOAL_TEST_PATH

    train_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(train_graphs, train_path)
    torch.save(val_graphs, val_path)
    torch.save(test_graphs, test_path)

    print()
    print("Saved dataset:")
    print(f"  train: {train_path} ({len(train_graphs)} graphs)")
    print(f"  val:   {val_path} ({len(val_graphs)} graphs)")
    print(f"  test:  {test_path} ({len(test_graphs)} graphs)")
    return {
        "train": {
            "path": str(train_path.relative_to(PROJECT_DIR)),
            "graphs": len(train_graphs),
        },
        "val": {
            "path": str(val_path.relative_to(PROJECT_DIR)),
            "graphs": len(val_graphs),
        },
        "test": {
            "path": str(test_path.relative_to(PROJECT_DIR)),
            "graphs": len(test_graphs),
        },
    }


def summarize_dataset(graphs: List[Data]) -> None:
    total_moving = 0
    total_positive = 0
    total_nodes = 0
    total_edges = 0

    for graph in graphs:
        moving_y = graph.y[graph.moving_mask]
        total_moving += int(graph.moving_mask.sum().item())
        total_positive += int(moving_y.sum().item())
        total_nodes += int(graph.x.size(0))
        total_edges += int(graph.edge_index.size(1))

    positive_rate = total_positive / max(total_moving, 1)

    print()
    print("================ DATASET SUMMARY ================")
    print(f"graphs: {len(graphs)}")
    print(f"total nodes: {total_nodes}")
    print(f"total edges: {total_edges}")
    print(f"moving supervised nodes: {total_moving}")
    print(f"positive moving labels: {total_positive}")
    print(f"positive moving-node rate: {positive_rate:.6f}")
    print("=================================================")


def sha256(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate the historical goal-motion training replay. Its shuffled "
            "snapshot validation/test splits are compatibility-only."
        )
    )
    parser.add_argument("--graphs", type=int, default=DEFAULT_NUM_GRAPHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_artifact_dirs()
    destinations = (
        LEGACY_GOAL_TRAIN_PATH,
        LEGACY_GOAL_VAL_PATH,
        LEGACY_GOAL_TEST_PATH,
        LEGACY_GOAL_TRAIN_PATH.parent / "goal_replay_manifest.json",
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite historical replay artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    graphs = collect_dataset(args.graphs, args.seed)
    summarize_dataset(graphs)
    files = split_and_save(graphs, args.seed)
    for record in files.values():
        record["sha256"] = sha256(PROJECT_DIR / record["path"])
    manifest = {
        "format_version": 1,
        "dataset": "historical_goal_motion_training_replay_raw7",
        "label_semantics": "simultaneous_post_execution_endpoint_overlap",
        "seed": args.seed,
        "graphs": args.graphs,
        "split_policy": "snapshot_shuffle_compatibility_only",
        "warning": (
            "Snapshots from a rollout can occur in multiple splits. Use only "
            "the train split for the published recipe; use fresh grouped data "
            "for validation and testing."
        ),
        "files": files,
    }
    manifest_path = LEGACY_GOAL_TRAIN_PATH.parent / "goal_replay_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
