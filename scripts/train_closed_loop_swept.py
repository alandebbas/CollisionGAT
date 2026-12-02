#!/usr/bin/env python3
"""Mine locked dev controller states, then fine-tune without held-out data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dadence_collision_gat.closed_loop_finetune.mining import (
    mine_locked_development_proposals,
)
from dadence_collision_gat.closed_loop_finetune.training import (
    ClosedLoopFineTuneConfig,
    run_closed_loop_finetune,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only closed-loop hard-negative mining and raw7 MH4 "
            "fine-tuning. Only episode indices 0-4 from each locked suite are "
            "accepted."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    mine = subparsers.add_parser("mine", help="collect exact-labelled proposals")
    mine.add_argument("--benchmark-manifest", type=Path, required=True)
    mine.add_argument("--source-checkpoint", type=Path, required=True)
    mine.add_argument("--output-directory", type=Path, required=True)
    mine.add_argument(
        "--runtime-contract",
        choices=("swept_typed_raw7", "swept_raw7"),
        default="swept_typed_raw7",
        help="mine the exact runtime decision path used by the controller",
    )
    mine.add_argument(
        "--typed-threshold-artifact",
        type=Path,
        help="optional provenance-locked typed threshold artifact",
    )

    train = subparsers.add_parser("train", help="fine-tune from mined proposals")
    train.add_argument("--mining-manifest", type=Path, required=True)
    train.add_argument("--source-checkpoint", type=Path, required=True)
    train.add_argument("--output-directory", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=1.0e-5)
    train.add_argument(
        "--positive-class-weight",
        type=float,
        default=2.0,
        help="weight of the independently normalized positive BCE term",
    )
    train.add_argument(
        "--negative-class-weight",
        type=float,
        default=1.0,
        help="weight of the independently normalized negative BCE term",
    )
    train.add_argument(
        "--generic-replay-weight",
        type=float,
        default=1.0,
        help="generic TRAIN replay objective weight relative to closed-loop data",
    )
    train.add_argument(
        "--generic-train-replay-groups",
        type=int,
        default=8,
        help="whole source TRAIN groups deterministically replayed each epoch",
    )
    train.add_argument(
        "--source-positive-retention-weight",
        type=float,
        default=1.0,
        help=(
            "one-sided worst-positive source-logit retention weight on "
            "generic TRAIN replay"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "mine":
        result = mine_locked_development_proposals(
            benchmark_manifest=args.benchmark_manifest,
            source_checkpoint=args.source_checkpoint,
            output_directory=args.output_directory,
            runtime_contract=args.runtime_contract,
            typed_threshold_artifact=args.typed_threshold_artifact,
        )
        print(
            json.dumps(
                {
                    "manifest_sha256": result["manifest_sha256"],
                    "unique_proposals": result["unique_proposals"],
                    "proposal_occurrences": result["proposal_occurrences"],
                    "mixed_move_wait_unique_proposals": result[
                        "mixed_move_wait_unique_proposals"
                    ],
                    "held_out_episode_indices_used": result["data_usage"][
                        "held_out_episode_indices_used"
                    ],
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        return
    config = ClosedLoopFineTuneConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        positive_class_loss_weight=args.positive_class_weight,
        negative_class_loss_weight=args.negative_class_weight,
        generic_replay_loss_weight=args.generic_replay_weight,
        generic_train_replay_groups=args.generic_train_replay_groups,
        source_positive_retention_weight=(
            args.source_positive_retention_weight
        ),
    )
    result = run_closed_loop_finetune(
        mining_manifest=args.mining_manifest,
        source_checkpoint=args.source_checkpoint,
        output_directory=args.output_directory,
        config=config,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
