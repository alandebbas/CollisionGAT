"""Run and report the locked three-controller continuous comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Sequence

from .controllers import (
    ExactOracleChecker,
    FrozenGATChecker,
    UngatedChecker,
    simulate_episode,
)
from .episodes import (
    EvaluationEpisode,
    load_or_create_locked_suite,
    load_or_create_split_suite,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def aggregate_results(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    if not rows:
        raise ValueError("Cannot aggregate an empty result set")
    completed = [row for row in rows if bool(row["completed"])]
    collision_episodes = [
        row for row in rows if int(row["executed_collision_events"]) > 0
    ]
    total_agents = sum(int(row["agents"]) for row in rows)
    total_arrived = sum(int(row["arrived_agents"]) for row in rows)
    result = {
        "episodes": len(rows),
        "completed_episodes": len(completed),
        "completion_rate": len(completed) / len(rows),
        "agents": total_agents,
        "arrived_agents": total_arrived,
        "agent_arrival_rate": total_arrived / max(total_agents, 1),
        "collision_episodes": len(collision_episodes),
        "executed_collision_events": sum(
            int(row["executed_collision_events"]) for row in rows
        ),
        "proposal_assessments": sum(int(row["proposal_assessments"]) for row in rows),
        "proposal_agent_rows": sum(int(row["proposal_agent_rows"]) for row in rows),
        "repair_evaluations": sum(int(row["repair_evaluations"]) for row in rows),
        "holds": sum(int(row["holds"]) for row in rows),
        "mean_path_length_all": _mean([float(row["path_length"]) for row in rows]),
        "mean_path_length_completed": _mean(
            [float(row["path_length"]) for row in completed]
        ),
        "mean_completion_steps": _mean(
            [float(row["completion_steps"]) for row in completed]
        ),
        "terminations": {},
    }
    for row in rows:
        termination = str(row["termination"])
        result["terminations"][termination] = (
            int(result["terminations"].get(termination, 0)) + 1
        )
    confusion_rows = [row for row in rows if row["proposal_confusion"] is not None]
    if confusion_rows:
        confusion = {
            key: sum(int(row["proposal_confusion"][key]) for row in confusion_rows)
            for key in ("tp", "fp", "tn", "fn")
        }
        precision = confusion["tp"] / max(confusion["tp"] + confusion["fp"], 1)
        recall = confusion["tp"] / max(confusion["tp"] + confusion["fn"], 1)
        result["proposal_confusion"] = confusion
        result["proposal_precision"] = precision
        result["proposal_recall"] = recall
        result["proposal_f1"] = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    else:
        result["proposal_confusion"] = None
        result["proposal_precision"] = None
        result["proposal_recall"] = None
        result["proposal_f1"] = None
    return result


def _markdown_report(payload: dict[str, object]) -> str:
    summaries = payload["summary"]
    lines = [
        "# Continuous Controller-Level Evaluation",
        "",
        f"Locked episodes: **{payload['episodes']}**  ",
        f"Episode manifest SHA-256: `{payload['episode_sha256']}`  ",
        f"Checkpoint SHA-256: `{payload['checkpoint_sha256']}`  ",
        f"Threshold source: `{payload['threshold_source']}`  ",
        f"Frozen full-view threshold: **{payload['gat_full_threshold']:.8f}**  ",
        f"Runtime: **{payload['runtime_seconds']:.3f} s**",
        "",
        "Exact geometry audits ungated and GAT executions but never overrides their decisions. "
        "The exact-oracle system alone uses exact labels for proposal rejection. GAT and oracle "
        "use the same ordered slow/rotate/wait repairs.",
        "Path is the sum of distances traveled by all agents in an episode; the table "
        "reports means only over completed episodes.",
        "",
        "| System | Completed | Arrived | Collision episodes | Events | Mean completed steps | Mean completed path | Repairs | Holds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display = (
        ("ungated_direct_to_goal", "Ungated DirectToGoal"),
        ("frozen_swept_collision_gat", "Frozen CollisionGAT"),
        ("exact_swept_oracle", "Exact swept oracle"),
    )
    for key, label in display:
        row = summaries[key]
        completion_steps = row["mean_completion_steps"]
        completed_path = row["mean_path_length_completed"]
        lines.append(
            f"| {label} | {row['completed_episodes']}/{row['episodes']} | "
            f"{row['arrived_agents']}/{row['agents']} | {row['collision_episodes']} | "
            f"{row['executed_collision_events']} | "
            f"{completion_steps:.2f} | {completed_path:.3f} | "
            f"{row['repair_evaluations']} | {row['holds']} |"
            if completion_steps is not None and completed_path is not None
            else f"| {label} | {row['completed_episodes']}/{row['episodes']} | "
            f"{row['arrived_agents']}/{row['agents']} | {row['collision_episodes']} | "
            f"{row['executed_collision_events']} | -- | -- | "
            f"{row['repair_evaluations']} | {row['holds']} |"
        )
    gat = summaries["frozen_swept_collision_gat"]
    confusion = gat["proposal_confusion"]
    lines.extend(
        [
            "",
            "## GAT proposal audit",
            "",
            f"Across {gat['proposal_agent_rows']} assessed agent proposals: "
            f"TP={confusion['tp']}, FP={confusion['fp']}, TN={confusion['tn']}, "
            f"FN={confusion['fn']}; precision={gat['proposal_precision']:.4f}, "
            f"recall={gat['proposal_recall']:.4f}, F1={gat['proposal_f1']:.4f}.",
            "",
            "These are empirical controller-level results, not a safety certificate. "
            "Any executed exact collision is counted even if endpoints are disjoint.",
            "",
            "## Representative traces",
            "",
        ]
    )
    for trace in payload["representative_traces"]:
        lines.append(f"- `{trace}`")
    return "\n".join(lines) + "\n"


def run_controller_evaluation(
    output_dir: Path,
    checkpoint_path: Path,
    num_episodes: int,
    episode_seed: int,
    max_steps: int,
    stall_limit: int,
    run_kind: str,
    episode_suite_name: str | None = None,
    gat_threshold: float | None = None,
    selection_provenance: dict[str, object] | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    if episode_suite_name is None:
        episodes, manifest = load_or_create_locked_suite(
            output_dir / "episode_manifest.json", num_episodes, episode_seed
        )
    else:
        episodes, manifest = load_or_create_split_suite(
            output_dir / "episode_manifest.json",
            num_episodes,
            episode_seed,
            episode_suite_name,
        )
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    gat_checker = FrozenGATChecker(checkpoint_path, threshold=gat_threshold)
    checkers = (UngatedChecker(), gat_checker, ExactOracleChecker())
    representative_ids = {
        episode.group_id
        for episode in episodes
        if episode.case_name in {"head_on", "obstacle_entry", "converging_agents"}
    }
    rows_by_controller: dict[str, list[dict[str, object]]] = {
        checker.name: [] for checker in checkers
    }
    trace_paths: list[str] = []
    for checker in checkers:
        for episode in episodes:
            record_trace = episode.group_id in representative_ids
            row, trace = simulate_episode(
                episode,
                checker,
                max_steps=max_steps,
                stall_limit=stall_limit,
                record_trace=record_trace,
            )
            rows_by_controller[checker.name].append(row)
            if trace is not None:
                trace_path = (
                    output_dir
                    / "traces"
                    / f"{episode.case_name}__{checker.name}.json"
                )
                _write_json(trace_path, trace)
                trace_paths.append(str(trace_path.relative_to(output_dir)))

    summary = {
        controller: aggregate_results(rows)
        for controller, rows in rows_by_controller.items()
    }
    payload = {
        "protocol_id": "continuous_controller_comparison_v1",
        "run_kind": run_kind,
        "episodes": num_episodes,
        "episode_seed": episode_seed,
        "episode_sha256": manifest["episode_sha256"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_calibration_threshold": gat_checker.checkpoint_threshold,
        "gat_full_threshold": gat_checker.threshold,
        "threshold_source": (
            "checkpoint_calibration"
            if gat_threshold is None
            else "locked_development_selection"
        ),
        "episode_suite_name": episode_suite_name,
        "max_steps": max_steps,
        "stall_limit": stall_limit,
        "repair_order": [
            "direct",
            "slow",
            "left_30",
            "right_30",
            "left_60_slow",
            "right_60_slow",
            "wait",
        ],
        "exact_geometry_role": {
            "ungated_direct_to_goal": "audit_only",
            "frozen_swept_collision_gat": "audit_only",
            "exact_swept_oracle": "controller_decision",
        },
        "summary": summary,
        "episodes_by_controller": rows_by_controller,
        "representative_traces": sorted(trace_paths),
        "runtime_seconds": time.perf_counter() - started,
    }
    if selection_provenance is not None:
        payload["selection_provenance"] = selection_provenance
    _write_json(output_dir / "controller_results.json", payload)
    (output_dir / "RESULTS.md").write_text(_markdown_report(payload))
    return payload
