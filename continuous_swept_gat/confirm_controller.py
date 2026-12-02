"""CLI for the one-shot disjoint 30-episode controller confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controller_confirmation import run_locked_confirmation


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PACKAGE_ROOT / "checkpoints/continuous_pretrained.pt",
    )
    parser.add_argument(
        "--threshold-lock",
        type=Path,
        default=(
            PACKAGE_ROOT
            / "artifacts/controller_threshold_development/threshold_lock.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "artifacts/controller_confirmation_30",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--stall-limit", type=int, default=8)
    args = parser.parse_args()
    payload = run_locked_confirmation(
        args.output,
        args.checkpoint,
        args.threshold_lock,
        max_steps=args.max_steps,
        stall_limit=args.stall_limit,
    )
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    print(f"runtime_seconds={payload['runtime_seconds']:.6f}")


if __name__ == "__main__":
    main()
