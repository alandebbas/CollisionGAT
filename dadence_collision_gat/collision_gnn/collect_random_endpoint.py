import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch

from .config import (
    INPUT_DIM,
    PROJECT_DIR,
    RANDOM_MANIFEST_PATH,
    RANDOM_TEST_PATH,
    RANDOM_TRAIN_PATH,
    RANDOM_VAL_PATH,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .random_endpoint_dataset import MODE_NAMES, generate_random_endpoint_split


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def summarize(graphs):
    moving_total = sum(int(graph.moving_mask.sum()) for graph in graphs)
    positive_total = sum(int(graph.y[graph.moving_mask].sum()) for graph in graphs)
    focus_total = sum(int(graph.focus_mask.sum()) for graph in graphs)
    focus_positive = sum(int(graph.y[graph.focus_mask].sum()) for graph in graphs)
    modes = Counter(int(graph.mode_code.item()) for graph in graphs)
    return {
        "graphs": len(graphs),
        "moving_nodes": moving_total,
        "positive_nodes": positive_total,
        "positive_rate": positive_total / max(moving_total, 1),
        "focus_nodes": focus_total,
        "focus_positive": focus_positive,
        "focus_positive_rate": focus_positive / max(focus_total, 1),
        "mode_counts": {MODE_NAMES[key]: value for key, value in sorted(modes.items())},
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Collect broad random endpoint graphs.")
    parser.add_argument("--train-graphs", type=int, default=16_000)
    parser.add_argument("--val-graphs", type=int, default=2_000)
    parser.add_argument("--test-graphs", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=271_828)
    parser.add_argument("--train-path", type=Path, default=RANDOM_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=RANDOM_VAL_PATH)
    parser.add_argument("--test-path", type=Path, default=RANDOM_TEST_PATH)
    parser.add_argument("--manifest-path", type=Path, default=RANDOM_MANIFEST_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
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
            "Refusing to overwrite random-endpoint artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    started = time.perf_counter()
    specs = (
        ("train", args.train_graphs, 0, args.seed, 10_000_000, args.train_path),
        ("val", args.val_graphs, 1, args.seed + 1_000_000, 11_000_000, args.val_path),
        ("test", args.test_graphs, 2, args.seed + 2_000_000, 12_000_000, args.test_path),
    )
    summaries = {}
    files = {}
    ids = {}
    for name, count, split_code, seed, offset, path in specs:
        print(f"Generating {name}: {count} broad endpoint graphs", flush=True)
        graphs = generate_random_endpoint_split(count, split_code, seed, offset)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graphs, path)
        summaries[name] = summarize(graphs)
        files[name] = {
            "path": str(path.relative_to(PROJECT_DIR)),
            "sha256": digest(path),
        }
        ids[name] = {int(graph.scenario_id.item()) for graph in graphs}
        print(json.dumps(summaries[name], indent=2), flush=True)

    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise RuntimeError("Random endpoint split IDs overlap")

    manifest = {
        "format_version": 1,
        "dataset": "broad_random_endpoint_raw7",
        "label_semantics": "simultaneous_post_execution_endpoint_overlap",
        "input_dim": INPUT_DIM,
        "engineered_pair_features_in_x": False,
        "mode_names": list(MODE_NAMES),
        "base_seed": args.seed,
        "summaries": summaries,
        "files": files,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {args.manifest_path}", flush=True)


if __name__ == "__main__":
    main()
