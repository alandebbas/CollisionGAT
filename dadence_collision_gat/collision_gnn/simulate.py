import argparse
import json
from pathlib import Path

from .config import (
    ACTIVE_CHECKPOINT,
    LOG_DIR,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .runtime import simulate_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Run the isolated learned-checker simulation.")
    parser.add_argument("--checkpoint", type=Path, default=ACTIVE_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override checkpoint decision-threshold metadata.",
    )
    parser.add_argument("--max-timesteps", type=int, default=180)
    parser.add_argument("--max-repair-attempts", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_artifact_dirs()
    result = simulate_checkpoint(
        checkpoint=args.checkpoint,
        seed=args.seed,
        threshold=args.threshold,
        max_timesteps=args.max_timesteps,
        max_repair_attempts=args.max_repair_attempts,
        verbose=args.verbose,
    )
    output = args.output
    if output is None:
        output = LOG_DIR / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}_seed{args.seed}.json"
    output = resolve_experiment_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "events"}
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
