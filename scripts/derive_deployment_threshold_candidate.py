#!/usr/bin/env python3
"""Derive a provenance-locked relaxed agent threshold from calibration only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dadence_collision_gat.deployment_swept_finetune.threshold_candidates import (
    derive_threshold_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate only a checkpoint's calibration groups and record the "
            "highest agent-view threshold with a bounded false-negative count."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--max-agent-false-negatives", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_agent_false_negatives < 0:
        parser.error("--max-agent-false-negatives must be nonnegative")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_threads <= 0:
        parser.error("--num-threads must be positive")
    return args


def main() -> None:
    args = parse_args()
    artifact = derive_threshold_candidates(
        args.checkpoint,
        args.output,
        dataset_manifest_path=args.dataset_manifest,
        max_agent_false_negatives=args.max_agent_false_negatives,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        device_name=args.device,
    )
    print(json.dumps(artifact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
