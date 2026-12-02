import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import (
    ACTIVE_CHECKPOINT,
    EVALUATION_SEEDS_PATH,
    LOG_DIR,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .runtime import simulate_checkpoint


DEFAULT_SEED_FILE = EVALUATION_SEEDS_PATH


def percentile(values: Sequence[float | int], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_results(
    checkpoint: Path,
    seeds: Sequence[int],
    results: Sequence[Dict[str, object]],
    requested_threshold: Optional[float],
) -> Dict[str, object]:
    count = len(results)
    actual_thresholds = sorted(
        {float(result["threshold"]) for result in results}
    )
    if len(actual_thresholds) > 1:
        raise ValueError(f"Suite used inconsistent thresholds: {actual_thresholds}")
    actual_threshold = actual_thresholds[0] if actual_thresholds else requested_threshold

    completed = sum(bool(result["completed"]) for result in results)
    total_events = sum(int(result["total_collision_events"]) for result in results)
    total_false_negatives = sum(
        int(result["false_negative_events"]) for result in results
    )
    remaining = [int(result["remaining_agents"]) for result in results]
    repair_checks = [int(result["repair_checks"]) for result in results]
    safety_holds = [int(result.get("safety_holds", 0)) for result in results]
    partial_holds = [int(result.get("partial_hold_steps", 0)) for result in results]
    full_holds = [int(result.get("full_joint_holds", 0)) for result in results]
    held_actions = [int(result.get("held_agent_actions", 0)) for result in results]
    executed_actions = [
        int(result.get("executed_agent_actions", 0)) for result in results
    ]
    selective_checks = [
        int(result.get("selective_revalidation_checks", 0)) for result in results
    ]
    repair_candidate_checks = [
        int(result.get("repair_candidate_checks", 0)) for result in results
    ]
    timesteps = [int(result["timesteps"]) for result in results]

    return {
        "checkpoint": str(checkpoint),
        "threshold": actual_threshold,
        "threshold_source": (
            "cli_override" if requested_threshold is not None else "checkpoint_metadata"
        ),
        "seeds": [int(seed) for seed in seeds],
        "num_seeds": count,
        "completed_seeds": completed,
        "completion_rate": completed / max(count, 1),
        "incomplete_seeds": [
            int(result["seed"])
            for result in results
            if not bool(result["completed"])
        ],
        "total_remaining_agents": sum(remaining),
        "max_remaining_agents": max(remaining, default=0),
        "total_collision_events": total_events,
        "total_false_negative_events": total_false_negatives,
        "total_predicted_but_executed_events": sum(
            int(result["predicted_but_executed_events"]) for result in results
        ),
        "collision_event_recall": (
            (total_events - total_false_negatives) / total_events
            if total_events
            else 1.0
        ),
        "total_agent_agent_events": sum(
            int(result["agent_agent_events"]) for result in results
        ),
        "total_agent_obstacle_events": sum(
            int(result["agent_obstacle_events"]) for result in results
        ),
        "mean_events_per_seed": total_events / max(count, 1),
        "total_repair_checks": sum(repair_checks),
        "mean_repair_checks": sum(repair_checks) / max(count, 1),
        "median_repair_checks": percentile(repair_checks, 0.50),
        "p95_repair_checks": percentile(repair_checks, 0.95),
        "max_repair_checks": max(repair_checks, default=0),
        "total_safety_holds": sum(safety_holds),
        "mean_safety_holds": sum(safety_holds) / max(count, 1),
        "max_safety_holds": max(safety_holds, default=0),
        "total_partial_hold_steps": sum(partial_holds),
        "total_full_joint_holds": sum(full_holds),
        "total_held_agent_actions": sum(held_actions),
        "total_executed_agent_actions": sum(executed_actions),
        "total_selective_revalidation_checks": sum(selective_checks),
        "total_repair_candidate_checks": sum(repair_candidate_checks),
        "mean_timesteps": sum(timesteps) / max(count, 1),
        "min_timesteps": min(timesteps, default=0),
        "median_timesteps": percentile(timesteps, 0.50),
        "p95_timesteps": percentile(timesteps, 0.95),
        "max_timesteps": max(timesteps, default=0),
    }


def run_seed_suite(
    checkpoint: Path,
    seeds: Sequence[int],
    threshold: Optional[float],
    max_timesteps: int,
    max_repair_attempts: int,
    progress_prefix: Optional[str] = None,
) -> Dict[str, object]:
    results: List[Dict[str, object]] = []
    for seed in seeds:
        result = simulate_checkpoint(
            checkpoint=checkpoint,
            seed=int(seed),
            threshold=threshold,
            max_timesteps=max_timesteps,
            max_repair_attempts=max_repair_attempts,
            verbose=False,
        )
        results.append(result)
        if progress_prefix is not None:
            print(
                f"{progress_prefix} seed={seed:>3} "
                f"events={result['total_collision_events']:>3} "
                f"fn={result['false_negative_events']:>3} "
                f"predicted={result['predicted_but_executed_events']:>3} "
                f"holds={result.get('safety_holds', 0):>3} "
                f"complete={result['completed']} steps={result['timesteps']}",
                flush=True,
            )

    return {
        "summary": summarize_results(checkpoint, seeds, results, threshold),
        "results": results,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run a fixed closed-loop seed suite.")
    parser.add_argument("--checkpoint", type=Path, default=ACTIVE_CHECKPOINT)
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override checkpoint decision-threshold metadata.",
    )
    parser.add_argument("--max-timesteps", type=int, default=180)
    parser.add_argument("--max-repair-attempts", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_artifact_dirs()
    seeds = json.loads(args.seed_file.read_text(encoding="utf-8"))["seeds"]
    payload = run_seed_suite(
        checkpoint=args.checkpoint,
        seeds=seeds,
        threshold=args.threshold,
        max_timesteps=args.max_timesteps,
        max_repair_attempts=args.max_repair_attempts,
        progress_prefix="suite",
    )

    output = args.output
    if output is None:
        output = (
            LOG_DIR
            / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}_suite.json"
        )
    output = resolve_experiment_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
