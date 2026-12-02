"""CLI for the locked continuous controller comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controller_evaluation import run_controller_evaluation


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PACKAGE_ROOT / "checkpoints/continuous_pretrained.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--episode-seed", type=int, default=20260801)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--stall-limit", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.episodes = 5
        args.max_steps = min(args.max_steps, 60)
    payload = run_controller_evaluation(
        output_dir=args.output,
        checkpoint_path=args.checkpoint,
        num_episodes=args.episodes,
        episode_seed=args.episode_seed,
        max_steps=args.max_steps,
        stall_limit=args.stall_limit,
        run_kind=(
            "smoke"
            if args.smoke
            else (
                "fixed_30"
                if args.episodes == 30 and args.episode_seed == 20260801
                else "custom"
            )
        ),
    )
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    print(f"runtime_seconds={payload['runtime_seconds']:.6f}")


if __name__ == "__main__":
    main()
