"""Development-only sweep for a frozen controller operating threshold."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from .controller_evaluation import aggregate_results
from .controllers import ExactOracleChecker, FrozenGATChecker, UngatedChecker, simulate_episode
from .episodes import load_or_create_split_suite


DEVELOPMENT_PROTOCOL_ID = "continuous_frozen_threshold_development_v1"
DEVELOPMENT_SUITE_NAME = "threshold_development_v1"
DEVELOPMENT_EPISODES = 40
DEVELOPMENT_SEED = 20260811
CONFIRMATION_SUITE_NAME = "threshold_confirmation_v1"
CONFIRMATION_EPISODES = 30
CONFIRMATION_SEED = 20260829
ARRIVAL_REFERENCE_FRACTION = 0.85
COMPLETION_REFERENCE_FRACTION = 0.75


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_hash(payload: object) -> str:
    return _sha256_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def candidate_thresholds(checkpoint_threshold: float) -> list[float]:
    values = {float(checkpoint_threshold), 0.975, 0.99}
    values.update(value / 1000.0 for value in range(100, 951, 25))
    return sorted(values)


def _policy_payload(
    checkpoint_threshold: float,
    checkpoint_sha256: str,
    policy_sha256: str,
) -> dict[str, object]:
    return {
        "protocol_id": DEVELOPMENT_PROTOCOL_ID,
        "status": "fixed_before_development_evaluation",
        "weights_frozen": True,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_calibration_threshold": checkpoint_threshold,
        "written_policy_sha256": policy_sha256,
        "development": {
            "suite_name": DEVELOPMENT_SUITE_NAME,
            "episodes": DEVELOPMENT_EPISODES,
            "seed": DEVELOPMENT_SEED,
        },
        "confirmation_reserved_unseen": {
            "suite_name": CONFIRMATION_SUITE_NAME,
            "episodes": CONFIRMATION_EPISODES,
            "seed": CONFIRMATION_SEED,
        },
        "candidate_thresholds": candidate_thresholds(checkpoint_threshold),
        "eligibility": {
            "arrival_fraction_of_exact": ARRIVAL_REFERENCE_FRACTION,
            "completion_fraction_of_exact": COMPLETION_REFERENCE_FRACTION,
            "rounding": "ceiling",
        },
        "eligible_ranking": [
            "collision_episodes_ascending",
            "collision_events_ascending",
            "completed_episodes_descending",
            "arrived_agents_descending",
            "repair_evaluations_ascending",
            "holds_ascending",
            "threshold_ascending",
        ],
        "fallback": "minimize summed normalized target deficits, then eligible ranking",
    }


def _eligible_rank(row: dict[str, object]) -> tuple[object, ...]:
    return (
        int(row["collision_episodes"]),
        int(row["executed_collision_events"]),
        -int(row["completed_episodes"]),
        -int(row["arrived_agents"]),
        int(row["repair_evaluations"]),
        int(row["holds"]),
        float(row["threshold"]),
    )


def _fallback_rank(row: dict[str, object]) -> tuple[object, ...]:
    return (float(row["normalized_target_deficit"]),) + _eligible_rank(row)


def _markdown_report(payload: dict[str, object]) -> str:
    exact = payload["exact_reference"]
    selected = payload["selected"]
    lines = [
        "# Frozen-Weight Threshold Development",
        "",
        f"Development suite: **{payload['development_episodes']} episodes**, seed "
        f"`{payload['development_seed']}`  ",
        f"Episode SHA-256: `{payload['development_episode_sha256']}`  ",
        f"Checkpoint SHA-256: `{payload['checkpoint_sha256']}`  ",
        f"Written policy SHA-256: `{payload['written_policy_sha256']}`",
        "",
        f"The exact-repair reference completed {exact['completed_episodes']}/"
        f"{exact['episodes']} episodes and delivered {exact['arrived_agents']}/"
        f"{exact['agents']} agents. Eligibility therefore required at least "
        f"{payload['arrival_target']} arrivals and {payload['completion_target']} "
        "completed episodes.",
        "",
        f"Selected threshold: **{selected['threshold']:.8f}** "
        f"(`{payload['selection_mode']}`).",
        "",
        "| Selected | Threshold | Eligible | Complete | Arrived | Collision eps. | Events | Repairs | Holds |",
        "|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["candidate_summaries"]:
        lines.append(
            f"| {'yes' if row['selected'] else ''} | {row['threshold']:.8f} | "
            f"{'yes' if row['eligible'] else 'no'} | "
            f"{row['completed_episodes']}/{row['episodes']} | "
            f"{row['arrived_agents']}/{row['agents']} | "
            f"{row['collision_episodes']} | {row['executed_collision_events']} | "
            f"{row['repair_evaluations']} | {row['holds']} |"
        )
    lines.extend(
        [
            "",
            "Model weights were never updated. The confirmation suite was not generated or "
            "read during this sweep. The selected operating point is stored in "
            "`threshold_lock.json`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_threshold_development(
    output_dir: Path,
    checkpoint_path: Path,
    max_steps: int = 200,
    stall_limit: int = 8,
) -> dict[str, object]:
    """Run the preregistered development sweep and write an immutable lock."""

    lock_path = output_dir / "threshold_lock.json"
    if lock_path.exists():
        raise FileExistsError("Threshold lock already exists; development cannot be rerun")
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256_bytes(checkpoint_path.read_bytes())
    checker = FrozenGATChecker(checkpoint_path)
    policy_path = Path(__file__).resolve().parents[1] / "THRESHOLD_SELECTION_POLICY.md"
    policy_sha256 = _sha256_bytes(policy_path.read_bytes())
    policy = _policy_payload(
        checker.checkpoint_threshold,
        checkpoint_sha256,
        policy_sha256,
    )
    _write_json(output_dir / "selection_policy.json", policy)

    episodes, manifest = load_or_create_split_suite(
        output_dir / "development_episode_manifest.json",
        DEVELOPMENT_EPISODES,
        DEVELOPMENT_SEED,
        DEVELOPMENT_SUITE_NAME,
    )
    exact_rows = [
        simulate_episode(
            episode,
            ExactOracleChecker(),
            max_steps=max_steps,
            stall_limit=stall_limit,
        )[0]
        for episode in episodes
    ]
    exact_summary = aggregate_results(exact_rows)
    ungated_rows = [
        simulate_episode(
            episode,
            UngatedChecker(),
            max_steps=max_steps,
            stall_limit=stall_limit,
        )[0]
        for episode in episodes
    ]
    ungated_summary = aggregate_results(ungated_rows)
    arrival_target = math.ceil(
        ARRIVAL_REFERENCE_FRACTION * int(exact_summary["arrived_agents"])
    )
    completion_target = math.ceil(
        COMPLETION_REFERENCE_FRACTION * int(exact_summary["completed_episodes"])
    )

    candidate_rows: list[dict[str, object]] = []
    selected_episode_rows: dict[float, list[dict[str, object]]] = {}
    for threshold in policy["candidate_thresholds"]:
        checker.threshold = float(threshold)
        episode_rows = [
            simulate_episode(
                episode,
                checker,
                max_steps=max_steps,
                stall_limit=stall_limit,
            )[0]
            for episode in episodes
        ]
        summary = aggregate_results(episode_rows)
        arrival_deficit = max(0, arrival_target - int(summary["arrived_agents"]))
        completion_deficit = max(
            0, completion_target - int(summary["completed_episodes"])
        )
        summary.update(
            {
                "threshold": float(threshold),
                "eligible": arrival_deficit == 0 and completion_deficit == 0,
                "arrival_deficit": arrival_deficit,
                "completion_deficit": completion_deficit,
                "normalized_target_deficit": (
                    arrival_deficit / max(arrival_target, 1)
                    + completion_deficit / max(completion_target, 1)
                ),
            }
        )
        candidate_rows.append(summary)
        selected_episode_rows[float(threshold)] = episode_rows

    eligible = [row for row in candidate_rows if bool(row["eligible"])]
    if eligible:
        selected = min(eligible, key=_eligible_rank)
        selection_mode = "preregistered_eligible_ranking"
    else:
        selected = min(candidate_rows, key=_fallback_rank)
        selection_mode = "preregistered_no_eligible_fallback"
    selected_threshold = float(selected["threshold"])
    for row in candidate_rows:
        row["selected"] = float(row["threshold"]) == selected_threshold

    lock_core = {
        "protocol_id": "continuous_controller_threshold_lock_v1",
        "selected_threshold": selected_threshold,
        "selection_mode": selection_mode,
        "weights_frozen": True,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_calibration_threshold": checker.checkpoint_threshold,
        "written_policy_sha256": policy_sha256,
        "selection_policy_sha256": _canonical_hash(policy),
        "development_suite_name": DEVELOPMENT_SUITE_NAME,
        "development_seed": DEVELOPMENT_SEED,
        "development_episodes": DEVELOPMENT_EPISODES,
        "development_episode_sha256": manifest["episode_sha256"],
        "arrival_target": arrival_target,
        "completion_target": completion_target,
        "eligible_candidates": len(eligible),
        "selected_development_summary": selected,
        "confirmation_reserved_unseen": policy["confirmation_reserved_unseen"],
    }
    lock_payload = dict(lock_core)
    lock_payload["threshold_lock_sha256"] = _canonical_hash(lock_core)
    _write_json(lock_path, lock_payload)

    payload = {
        "protocol_id": DEVELOPMENT_PROTOCOL_ID,
        "development_suite_name": DEVELOPMENT_SUITE_NAME,
        "development_seed": DEVELOPMENT_SEED,
        "development_episodes": DEVELOPMENT_EPISODES,
        "development_episode_sha256": manifest["episode_sha256"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_calibration_threshold": checker.checkpoint_threshold,
        "written_policy_sha256": policy_sha256,
        "selection_policy_sha256": _canonical_hash(policy),
        "arrival_target": arrival_target,
        "completion_target": completion_target,
        "selection_mode": selection_mode,
        "eligible_candidates": len(eligible),
        "exact_reference": exact_summary,
        "ungated_reference": ungated_summary,
        "selected": selected,
        "selected_episode_results": selected_episode_rows[selected_threshold],
        "candidate_summaries": candidate_rows,
        "threshold_lock_sha256": lock_payload["threshold_lock_sha256"],
        "confirmation_generated_or_read": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    _write_json(output_dir / "development_results.json", payload)
    (output_dir / "RESULTS.md").write_text(_markdown_report(payload))
    return payload
