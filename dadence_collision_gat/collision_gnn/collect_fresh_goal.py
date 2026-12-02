from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from .config import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    FRESH_GOAL_MANIFEST_PATH,
    FRESH_GOAL_TEST_PATH,
    FRESH_GOAL_TRAIN_PATH,
    FRESH_GOAL_VAL_PATH,
    FIXED_OBSTACLE_POSITIONS,
    INPUT_DIM,
    INITIAL_ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    NUM_MOVING_AGENTS,
    OBSTACLE_HALF_SIZE,
    PROJECT_DIR,
    WORLD_SIZE,
    ensure_artifact_dirs,
)
from .fresh_goal_dataset import (
    ACTION_SEED_OFFSET,
    BASE_SPEED_MAX,
    BASE_SPEED_MIN,
    DEFAULT_TRAIN_ROLLOUT_SEED_START,
    DEFAULT_TEST_ROLLOUT_SEED_START,
    DEFAULT_VAL_ROLLOUT_SEED_START,
    GOAL,
    GOAL_RADIUS,
    LEGACY_ROLLOUT_SEED_MAX,
    MAX_STEPS_PER_ROLLOUT,
    START_REGION_HIGH,
    START_REGION_LOW,
    assert_disjoint_rollout_seeds,
    collect_goal_split,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(graphs: List[object], rollout_seeds: Sequence[int]) -> Dict[str, object]:
    moving_nodes = sum(int(graph.moving_mask.sum()) for graph in graphs)
    positive_nodes = sum(int(graph.y[graph.moving_mask].sum()) for graph in graphs)
    return {
        "graphs": len(graphs),
        "rollouts": len(rollout_seeds),
        "moving_nodes": moving_nodes,
        "positive_nodes": positive_nodes,
        "positive_rate": positive_nodes / max(moving_nodes, 1),
        "rollout_seed_min": min(rollout_seeds),
        "rollout_seed_max": max(rollout_seeds),
        "rollout_seeds": list(rollout_seeds),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect fresh scenario-disjoint goal-motion train/validation/test sets."
    )
    parser.add_argument("--train-graphs", type=int, default=40_000)
    parser.add_argument("--val-graphs", type=int, default=5_000)
    parser.add_argument("--test-graphs", type=int, default=5_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--train-seed-start",
        type=int,
        default=DEFAULT_TRAIN_ROLLOUT_SEED_START,
    )
    parser.add_argument(
        "--val-seed-start",
        type=int,
        default=DEFAULT_VAL_ROLLOUT_SEED_START,
    )
    parser.add_argument(
        "--test-seed-start",
        type=int,
        default=DEFAULT_TEST_ROLLOUT_SEED_START,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_artifact_dirs()
    destinations = (
        FRESH_GOAL_TRAIN_PATH,
        FRESH_GOAL_VAL_PATH,
        FRESH_GOAL_TEST_PATH,
        FRESH_GOAL_MANIFEST_PATH,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing fresh-goal artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    started = time.perf_counter()

    print(
        f"Collecting fresh training: {args.train_graphs} graphs from seeds "
        f">= {args.train_seed_start}",
        flush=True,
    )
    train_graphs, train_seeds = collect_goal_split(
        args.train_graphs,
        split_code=0,
        rollout_seed_start=args.train_seed_start,
    )

    print(
        f"Collecting fresh validation: {args.val_graphs} graphs from seeds "
        f">= {args.val_seed_start}",
        flush=True,
    )
    val_graphs, val_seeds = collect_goal_split(
        args.val_graphs,
        split_code=1,
        rollout_seed_start=args.val_seed_start,
    )
    print(
        f"Collecting fresh test: {args.test_graphs} graphs from seeds "
        f">= {args.test_seed_start}",
        flush=True,
    )
    test_graphs, test_seeds = collect_goal_split(
        args.test_graphs,
        split_code=2,
        rollout_seed_start=args.test_seed_start,
    )
    assert_disjoint_rollout_seeds(val_seeds, test_seeds)
    assert_disjoint_rollout_seeds(train_seeds, val_seeds)
    assert_disjoint_rollout_seeds(train_seeds, test_seeds)

    # These destinations are intentionally not CLI-overridable: every write
    # remains below this experiment's artifacts/datasets directory.
    torch.save(train_graphs, FRESH_GOAL_TRAIN_PATH)
    torch.save(val_graphs, FRESH_GOAL_VAL_PATH)
    torch.save(test_graphs, FRESH_GOAL_TEST_PATH)

    summaries = {
        "train": summarize(train_graphs, train_seeds),
        "val": summarize(val_graphs, val_seeds),
        "test": summarize(test_graphs, test_seeds),
    }
    manifest = {
        "format_version": 1,
        "dataset": "fresh_scenario_disjoint_goal_motion_raw7",
        "label_semantics": "simultaneous_post_execution_endpoint_overlap",
        "input_dim": INPUT_DIM,
        "node_features": [
            "centered_x",
            "centered_y",
            "dx",
            "dy",
            "speed",
            "radius_or_half_size",
            "is_obstacle",
        ],
        "engineered_pair_features_in_x": False,
        "legacy_rollout_seed_max": LEGACY_ROLLOUT_SEED_MAX,
        "max_steps_per_rollout": MAX_STEPS_PER_ROLLOUT,
        "action_seed_rule": f"rollout_seed + {ACTION_SEED_OFFSET}",
        "split_policy": "whole_rollout_seed_grouping_with_final_rollout_truncation",
        "distribution": {
            "world_size": WORLD_SIZE,
            "goal": GOAL.tolist(),
            "goal_radius": GOAL_RADIUS,
            "moving_agents": NUM_MOVING_AGENTS,
            "start_mode": "clustered",
            "start_uniform_low": START_REGION_LOW,
            "start_uniform_high": START_REGION_HIGH,
            "agent_radius_uniform": [AGENT_RADIUS_MIN, AGENT_RADIUS_MAX],
            "base_speed_uniform": [BASE_SPEED_MIN, BASE_SPEED_MAX],
            "per_step_action_speed_uniform": [
                INITIAL_ACTION_SPEED_MIN,
                INITIAL_ACTION_SPEED_MAX,
            ],
            "obstacle_half_size": OBSTACLE_HALF_SIZE,
            "obstacle_positions": [list(position) for position in FIXED_OBSTACLE_POSITIONS],
        },
        "summaries": summaries,
        "files": {
            "train": {
                "path": str(FRESH_GOAL_TRAIN_PATH.relative_to(PROJECT_DIR)),
                "sha256": sha256(FRESH_GOAL_TRAIN_PATH),
            },
            "val": {
                "path": str(FRESH_GOAL_VAL_PATH.relative_to(PROJECT_DIR)),
                "sha256": sha256(FRESH_GOAL_VAL_PATH),
            },
            "test": {
                "path": str(FRESH_GOAL_TEST_PATH.relative_to(PROJECT_DIR)),
                "sha256": sha256(FRESH_GOAL_TEST_PATH),
            },
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    FRESH_GOAL_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Saved manifest: {FRESH_GOAL_MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
