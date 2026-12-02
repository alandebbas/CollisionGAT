"""Command-line entry point for full or smoke-sized training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import ExperimentConfig, run_experiment
from .training import TrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and calibrate the exact-swept raw7 four-head CollisionGAT."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--primitive-groups", type=int, default=4000)
    parser.add_argument("--controller-groups", type=int, default=2100)
    parser.add_argument("--proposals-per-group", type=int, default=3)
    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--replay-fraction", type=float, default=0.25)
    parser.add_argument("--data-seed", type=int, default=20260731)
    parser.add_argument("--split-seed", type=int, default=41041)
    parser.add_argument("--training-seed", type=int, default=20260731)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-failed-recall-guard",
        action="store_true",
        help="Development only: permit a non-final checkpoint when validation recall guard fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.primitive_groups = 80
        args.controller_groups = 64
        args.proposals_per_group = 3
        args.stage1_epochs = 2
        args.stage2_epochs = 2
        args.batch_size = 32
    experiment = ExperimentConfig(
        primitive_groups=args.primitive_groups,
        controller_groups=args.controller_groups,
        proposals_per_controller_group=args.proposals_per_group,
        data_seed=args.data_seed,
        split_seed=args.split_seed,
        num_threads=args.num_threads,
        device=args.device,
        run_kind="smoke" if args.smoke else "full",
        allow_failed_recall_guard=(
            args.smoke or args.allow_failed_recall_guard
        ),
    )
    training = TrainingConfig(
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        primitive_replay_fraction=args.replay_fraction,
        training_seed=args.training_seed,
    )
    summary = run_experiment(args.output, experiment, training)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
