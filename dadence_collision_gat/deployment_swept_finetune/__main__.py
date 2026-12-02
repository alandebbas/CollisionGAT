"""CLI for the isolated deployment-matched swept fine-tuning lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import DatasetConfig, build_dataset
from .training import FineTuneConfig, run_finetune


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the raw-seven four-head exact-swept CollisionGAT on "
            "deployment-matched 25/50 continuous worlds."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Build and validate every grouped proposal without training.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--world-groups", type=int, default=1200)
    parser.add_argument("--proposals-per-group", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--data-seed", type=int, default=20_260_804)
    parser.add_argument("--split-seed", type=int, default=73_051)
    parser.add_argument("--training-seed", type=int, default=20_260_804)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.world_groups = 8
        args.proposals_per_group = 10
        args.epochs = 1
        args.batch_size = 32
    dataset = DatasetConfig(
        world_groups=args.world_groups,
        proposals_per_group=args.proposals_per_group,
        data_seed=args.data_seed,
        split_seed=args.split_seed,
    )
    if args.preflight_only:
        output = args.output.expanduser().resolve()
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty preflight output: {output}"
            )
        output.mkdir(parents=True, exist_ok=True)
        bundle = build_dataset(dataset, progress=True)
        report = {
            "status": "preflight_complete",
            "world_groups": args.world_groups,
            "proposals_per_group": args.proposals_per_group,
            "manifest_sha256": bundle.manifest["manifest_sha256"],
            "summaries": bundle.manifest["summaries"],
        }
        (output / "preflight_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    if args.source_checkpoint is None:
        raise ValueError("--source-checkpoint is required unless --preflight-only")
    training = FineTuneConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        training_seed=args.training_seed,
        num_threads=args.num_threads,
        device=args.device,
    )
    summary = run_finetune(
        args.output,
        args.source_checkpoint,
        dataset,
        training,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
