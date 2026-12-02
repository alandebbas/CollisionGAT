import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch

from .config import (
    AGENT_CASE_NAMES,
    BOUNDARY_MANIFEST_PATH,
    BOUNDARY_TEST_PATH,
    BOUNDARY_TRAIN_PATH,
    BOUNDARY_VAL_PATH,
    CASE_EXPECTED_LABELS,
    INPUT_DIM,
    OBSTACLE_CASE_NAMES,
    PROJECT_DIR,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .targeted_dataset import generate_split


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(graphs: List[object]) -> Dict[str, object]:
    focus_positive = 0
    focus_total = 0
    moving_positive = 0
    moving_total = 0
    interactions = Counter()
    cases = Counter()

    for graph in graphs:
        focus_y = graph.y[graph.focus_mask]
        moving_y = graph.y[graph.moving_mask]
        focus_positive += int(focus_y.sum().item())
        focus_total += int(focus_y.numel())
        moving_positive += int(moving_y.sum().item())
        moving_total += int(moving_y.numel())
        interactions[int(graph.interaction_code.item())] += 1
        cases[
            (int(graph.interaction_code.item()), int(graph.case_code.item()))
        ] += 1

    return {
        "graphs": len(graphs),
        "focus_nodes": focus_total,
        "focus_positive": focus_positive,
        "focus_positive_rate": focus_positive / max(focus_total, 1),
        "moving_nodes": moving_total,
        "moving_positive": moving_positive,
        "moving_positive_rate": moving_positive / max(moving_total, 1),
        "interaction_counts": {str(key): value for key, value in interactions.items()},
        "case_counts": {
            f"{interaction}:{case}": value
            for (interaction, case), value in sorted(cases.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect grouped raw-seven targeted endpoint graphs."
    )
    parser.add_argument("--train-scenarios", type=int, default=2400)
    parser.add_argument("--val-scenarios", type=int, default=300)
    parser.add_argument("--test-scenarios", type=int, default=300)
    parser.add_argument("--seed", type=int, default=31_415)
    parser.add_argument("--train-path", type=Path, default=BOUNDARY_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=BOUNDARY_VAL_PATH)
    parser.add_argument("--test-path", type=Path, default=BOUNDARY_TEST_PATH)
    parser.add_argument("--manifest-path", type=Path, default=BOUNDARY_MANIFEST_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_artifact_dirs()
    args.train_path = resolve_experiment_output(args.train_path)
    args.val_path = resolve_experiment_output(args.val_path)
    args.test_path = resolve_experiment_output(args.test_path)
    args.manifest_path = resolve_experiment_output(args.manifest_path)
    destinations = (
        args.train_path,
        args.val_path,
        args.test_path,
        args.manifest_path,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite targeted artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    started = time.perf_counter()

    split_specs = (
        ("train", args.train_scenarios, 0, args.seed, 0, args.train_path),
        ("val", args.val_scenarios, 1, args.seed + 1_000_000, 1_000_000, args.val_path),
        ("test", args.test_scenarios, 2, args.seed + 2_000_000, 2_000_000, args.test_path),
    )

    summaries = {}
    paths = {}
    scenario_sets = {}
    for name, count, split_code, seed, offset, path in split_specs:
        print(f"Generating {name}: {count} scenarios / {count * 8} graphs", flush=True)
        graphs = generate_split(count, split_code, seed, offset)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graphs, path)
        summaries[name] = summarize(graphs)
        paths[name] = {
            "path": str(path.relative_to(PROJECT_DIR)),
            "sha256": sha256(path),
        }
        scenario_sets[name] = {int(graph.scenario_id.item()) for graph in graphs}
        print(json.dumps(summaries[name], indent=2), flush=True)

    if scenario_sets["train"] & scenario_sets["val"]:
        raise RuntimeError("Train and validation scenario IDs overlap")
    if scenario_sets["train"] & scenario_sets["test"]:
        raise RuntimeError("Train and test scenario IDs overlap")
    if scenario_sets["val"] & scenario_sets["test"]:
        raise RuntimeError("Validation and test scenario IDs overlap")

    manifest = {
        "format_version": 1,
        "dataset": "targeted_agent_and_square_endpoint_raw7",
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
        "obstacle_case_names": list(OBSTACLE_CASE_NAMES),
        "agent_case_names": list(AGENT_CASE_NAMES),
        "case_expected_labels": list(CASE_EXPECTED_LABELS),
        "base_seed": args.seed,
        "summaries": summaries,
        "files": paths,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {args.manifest_path}", flush=True)


if __name__ == "__main__":
    main()
