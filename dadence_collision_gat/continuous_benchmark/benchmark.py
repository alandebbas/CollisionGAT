"""Execute and summarize a frozen continuous benchmark manifest."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
import torch_geometric

from ..collision_gnn.runtime import (
    SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
    SELECTIVE_WARNING_POLICY_MOVING_ONLY,
    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
)
from .protocol import (
    DIRECT_GOAL_PROTOCOL_VERSION,
    LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
    MOVING_ONLY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
)
from .simulation import RuntimeBundle, run_episode
from .swept_runtime import LEGACY_PHYSICAL_EDGE_BROAD_PHASE


def selective_warning_policy_for_protocol(protocol_version: object) -> str:
    """Select the manifest-locked selective-revalidation semantics.

    Waypoint v2 retains the historical held-receiver attention cascade,
    waypoint v3 retains moving-only warnings, and waypoint v4 enables the
    reach-gated held-receiver policy.
    """

    if str(protocol_version) in {
        PROTOCOL_VERSION,
        DIRECT_GOAL_PROTOCOL_VERSION,
        LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
        STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
    }:
        return SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
    if str(protocol_version) == MOVING_ONLY_PROTOCOL_VERSION:
        return SELECTIVE_WARNING_POLICY_MOVING_ONLY
    return SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE


def _held_receiver_warning_propagation(warning_policy: str) -> str:
    if warning_policy == SELECTIVE_WARNING_POLICY_MOVING_ONLY:
        return "disabled"
    if warning_policy == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER:
        return "all_one_step_reachable_moving_sources"
    return "highest_attention_moving_sender"


def _selective_revalidation_provenance(warning_policy: str) -> str:
    if warning_policy == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER:
        return "after_each_serial_hold_and_each_tentative_fair_readmission"
    return "after_holds_and_each_tentative_fair_readmission"


def canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def sha256_payload(payload: object) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            Path(temporary_name).unlink()
        except FileNotFoundError:
            pass


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(fraction)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def aggregate_results(
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Aggregate results without dropping errors, stalls, or timeouts."""

    statuses = Counter()
    totals: Counter[str] = Counter()
    completed_timestamps: list[float] = []
    wall_seconds: list[float] = []
    for record in records:
        summary = record["summary"]
        if not isinstance(summary, Mapping):
            raise ValueError("each result must contain a summary mapping")
        status = str(summary["status"])
        statuses[status] += 1
        for key in (
            "agents_total",
            "agents_arrived",
            "timestamps",
            "swept_collision_events",
            "swept_agent_agent_events",
            "swept_agent_obstacle_events",
            "endpoint_collision_events",
            "endpoint_agent_agent_events",
            "endpoint_agent_obstacle_events",
            "active_agent_proposals",
            "executed_agent_actions",
            "held_agent_actions",
            "post_repair_warning_steps",
            "post_repair_warned_agent_actions",
            "pre_repair_warning_steps",
            "pre_repair_warned_agent_actions",
            "partial_hold_steps",
            "full_joint_holds",
            "repair_invocations",
            "repair_steps",
            "repair_budget_exhausted_steps",
            "repair_candidate_checks",
            "post_repair_validation_checks",
            "selective_revalidation_checks",
            "gat_forward_passes",
            "committed_gat_positive_moving_actions",
            "cascade_held_agent_actions",
            "direct_warning_held_agent_actions",
            "readmitted_agent_actions",
            "reservation_conflict_steps",
            "reservation_groups",
            "reservation_held_agent_actions",
            "obstacle_sender_instances",
            "obstacle_message_edges",
            "all_obstacle_message_edge_baseline",
            "analytical_empty_graph_accepts",
            "initial_gat_assessments",
            "initial_gat_agent_decisions",
            "initial_exact_collision_joint_proposals",
            "initial_exact_positive_agent_decisions",
            "initial_predicted_positive_agent_decisions",
            "initial_proposal_tp",
            "initial_proposal_fp",
            "initial_proposal_tn",
            "initial_proposal_fn",
            "next_timestamp_detour_proposals",
            "next_timestamp_detour_executions",
            "next_timestamp_detour_warnings",
        ):
            totals[key] += int(summary.get(key, 0))
        totals["union_local_obstacle_message_edges"] += int(
            summary.get(
                "union_local_obstacle_message_edges",
                summary.get("obstacle_message_edges", 0),
            )
        )
        totals["completed_episodes"] += int(bool(summary.get("completed")))
        totals["collision_free_prefix_episodes"] += int(
            bool(summary.get("safe"))
        )
        totals["completed_and_safe_episodes"] += int(
            bool(summary.get("completed_and_safe"))
        )
        totals["collision_episodes"] += int(
            int(summary.get("swept_collision_events", 0)) > 0
        )
        totals["endpoint_collision_episodes"] += int(
            int(summary.get("endpoint_collision_events", 0)) > 0
        )
        totals["swept_only_collision_episodes"] += int(
            bool(summary.get("swept_only_collision_episode"))
        )
        if bool(summary.get("completed")):
            completed_timestamps.append(float(summary.get("timestamps", 0)))
        wall_seconds.append(float(summary.get("wall_seconds", 0.0)))

    episodes = len(records)
    active_proposals = totals["active_agent_proposals"]
    baseline_edges = totals["all_obstacle_message_edge_baseline"]
    union_local_edges = totals["union_local_obstacle_message_edges"]
    proposal_tp = totals["initial_proposal_tp"]
    proposal_fp = totals["initial_proposal_fp"]
    proposal_tn = totals["initial_proposal_tn"]
    proposal_fn = totals["initial_proposal_fn"]
    proposal_precision = _safe_divide(
        proposal_tp, proposal_tp + proposal_fp
    )
    proposal_recall = _safe_divide(
        proposal_tp, proposal_tp + proposal_fn
    )
    return {
        "episodes": episodes,
        "status_counts": dict(sorted(statuses.items())),
        "completed_episodes": totals["completed_episodes"],
        "collision_free_executed_prefix_episodes": totals[
            "collision_free_prefix_episodes"
        ],
        "completed_and_safe_episodes": totals[
            "completed_and_safe_episodes"
        ],
        "collision_episodes": totals["collision_episodes"],
        "endpoint_collision_episodes": totals[
            "endpoint_collision_episodes"
        ],
        "swept_only_collision_episodes": totals[
            "swept_only_collision_episodes"
        ],
        "completion_rate": _safe_divide(
            totals["completed_episodes"], episodes
        ),
        "safe_completion_rate": _safe_divide(
            totals["completed_and_safe_episodes"], episodes
        ),
        "agents_total": totals["agents_total"],
        "agents_arrived": totals["agents_arrived"],
        "agent_arrival_rate": _safe_divide(
            totals["agents_arrived"], totals["agents_total"]
        ),
        "swept_collision_observations": totals["swept_collision_events"],
        "swept_agent_agent_observations": totals[
            "swept_agent_agent_events"
        ],
        "swept_agent_obstacle_observations": totals[
            "swept_agent_obstacle_events"
        ],
        "endpoint_collision_observations": totals[
            "endpoint_collision_events"
        ],
        "endpoint_agent_agent_observations": totals[
            "endpoint_agent_agent_events"
        ],
        "endpoint_agent_obstacle_observations": totals[
            "endpoint_agent_obstacle_events"
        ],
        "active_agent_proposals": active_proposals,
        "executed_moving_actions": totals["executed_agent_actions"],
        "held_agent_actions": totals["held_agent_actions"],
        "hold_rate_per_active_proposal": _safe_divide(
            totals["held_agent_actions"], active_proposals
        ),
        "post_repair_warning_steps": totals[
            "post_repair_warning_steps"
        ],
        "post_repair_warned_agent_actions": totals[
            "post_repair_warned_agent_actions"
        ],
        "pre_repair_warning_steps": totals["pre_repair_warning_steps"],
        "pre_repair_warned_agent_actions": totals[
            "pre_repair_warned_agent_actions"
        ],
        "partial_hold_steps": totals["partial_hold_steps"],
        "full_joint_holds": totals["full_joint_holds"],
        "repair_invocations": totals["repair_invocations"],
        "repair_steps": totals["repair_steps"],
        "repair_budget_exhausted_steps": totals[
            "repair_budget_exhausted_steps"
        ],
        "repair_candidate_checks": totals["repair_candidate_checks"],
        "post_repair_validation_checks": totals[
            "post_repair_validation_checks"
        ],
        "selective_revalidation_checks": totals[
            "selective_revalidation_checks"
        ],
        "gat_forward_passes": totals["gat_forward_passes"],
        "committed_gat_positive_moving_actions": totals[
            "committed_gat_positive_moving_actions"
        ],
        "cascade_held_agent_actions": totals[
            "cascade_held_agent_actions"
        ],
        "direct_warning_held_agent_actions": totals[
            "direct_warning_held_agent_actions"
        ],
        "readmitted_agent_actions": totals["readmitted_agent_actions"],
        "next_timestamp_detour_proposals": totals[
            "next_timestamp_detour_proposals"
        ],
        "next_timestamp_detour_executions": totals[
            "next_timestamp_detour_executions"
        ],
        "next_timestamp_detour_warnings": totals[
            "next_timestamp_detour_warnings"
        ],
        "reservation_conflict_steps": totals[
            "reservation_conflict_steps"
        ],
        "reservation_groups": totals["reservation_groups"],
        "reservation_held_agent_actions": totals[
            "reservation_held_agent_actions"
        ],
        "obstacle_sender_instances": totals["obstacle_sender_instances"],
        "obstacle_message_edges": totals["obstacle_message_edges"],
        "union_local_obstacle_message_edges": union_local_edges,
        "all_obstacle_message_edge_baseline": baseline_edges,
        "obstacle_message_edge_reduction": (
            1.0 - totals["obstacle_message_edges"] / baseline_edges
            if baseline_edges
            else 0.0
        ),
        "obstacle_message_edge_reduction_from_union_local": (
            1.0 - totals["obstacle_message_edges"] / union_local_edges
            if union_local_edges
            else 0.0
        ),
        "union_local_obstacle_edge_reduction": (
            1.0 - union_local_edges / baseline_edges
            if baseline_edges
            else 0.0
        ),
        "analytical_empty_graph_accepts": totals[
            "analytical_empty_graph_accepts"
        ],
        "initial_proposal_classification": {
            "contract": (
                "first GAT-scored joint proposal per timestamp after "
                "deterministic common-target reservation and before "
                "controller safety resolution"
            ),
            "joint_assessments": totals["initial_gat_assessments"],
            "agent_decisions": totals["initial_gat_agent_decisions"],
            "exact_collision_joint_proposals": totals[
                "initial_exact_collision_joint_proposals"
            ],
            "positive_support": totals[
                "initial_exact_positive_agent_decisions"
            ],
            "predicted_positive": totals[
                "initial_predicted_positive_agent_decisions"
            ],
            "tp": proposal_tp,
            "fp": proposal_fp,
            "tn": proposal_tn,
            "fn": proposal_fn,
            "accuracy": _safe_divide(
                proposal_tp + proposal_tn,
                proposal_tp + proposal_fp + proposal_tn + proposal_fn,
            ),
            "precision": proposal_precision,
            "recall": proposal_recall,
            "f1": _safe_divide(
                2.0 * proposal_precision * proposal_recall,
                proposal_precision + proposal_recall,
            ),
        },
        "completed_timestamp_median": (
            statistics.median(completed_timestamps)
            if completed_timestamps
            else None
        ),
        "completed_timestamp_q1": _percentile(completed_timestamps, 0.25),
        "completed_timestamp_q3": _percentile(completed_timestamps, 0.75),
        "wall_seconds": sum(wall_seconds),
    }


def stratified_aggregates(
    records: Sequence[Mapping[str, object]],
    manifest_episodes: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    groups: dict[str, dict[str, list[Mapping[str, object]]]] = {
        "suite": defaultdict(list),
        "agent_count": defaultdict(list),
        "goal_count": defaultdict(list),
    }
    for record in records:
        episode_id = str(record["episode_id"])
        scenario = manifest_episodes[episode_id]
        groups["suite"][str(record["suite"])].append(record)
        groups["agent_count"][str(scenario["agent_count"])].append(record)
        groups["goal_count"][str(len(scenario["goals"]))].append(record)  # type: ignore[arg-type]
    return {
        name: {
            key: aggregate_results(group)
            for key, group in sorted(values.items())
        }
        for name, values in groups.items()
    }


def _error_record(
    scenario: Mapping[str, object],
    error: BaseException,
    elapsed: float,
) -> dict[str, object]:
    return {
        "schema_version": "continuous_guard_episode_result_v1",
        "episode_id": str(scenario["episode_id"]),
        "suite": str(scenario["suite"]),
        "scenario_sha256": str(scenario["scenario_sha256"]),
        "error": {"type": type(error).__name__, "message": str(error)},
        "summary": {
            "status": "error",
            "completed": False,
            "safe": False,
            "completed_and_safe": False,
            "agents_total": int(scenario["agent_count"]),
            "agents_arrived": 0,
            "timestamps": 0,
            "wall_seconds": elapsed,
        },
    }


def run_manifest(
    manifest: Mapping[str, object],
    runtime_bundle: RuntimeBundle,
    output_directory: Path | str,
    *,
    suites: Iterable[str] | None = None,
    offset_per_suite: int = 0,
    limit_per_suite: int | None = None,
    retain_trace_ids: Iterable[str] = (),
    fail_fast: bool = False,
    resume: bool = True,
) -> dict[str, object]:
    """Execute a locked manifest and write one atomic result per episode."""

    if offset_per_suite < 0:
        raise ValueError("offset_per_suite must be nonnegative")
    if limit_per_suite is not None and limit_per_suite <= 0:
        raise ValueError("limit_per_suite must be positive")

    expected_hash = str(manifest["manifest_sha256"])
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    actual_hash = sha256_payload(unhashed)
    if actual_hash != expected_hash:
        raise ValueError(
            f"manifest hash mismatch: expected {expected_hash}, got {actual_hash}"
        )
    manifest_aabb = bool(
        manifest.get("checkpoint", {})
        .get("runtime_options", {})
        .get("swept_aabb_broad_phase", False)
    )
    runtime_mode = str(
        runtime_bundle[1].get(
            "runtime_physical_edge_broad_phase",
            LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
        )
    )
    runtime_aabb = runtime_mode != LEGACY_PHYSICAL_EDGE_BROAD_PHASE
    if manifest_aabb != runtime_aabb:
        raise ValueError(
            "manifest/runtime swept-AABB broad-phase mismatch"
        )
    episodes = list(manifest["episodes"])  # type: ignore[arg-type]
    selective_warning_policy = selective_warning_policy_for_protocol(
        manifest["protocol_version"]
    )
    allowed = set(suites) if suites is not None else None
    retained = set(retain_trace_ids)
    selected: list[Mapping[str, object]] = []
    seen: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for episode in episodes:
        suite = str(episode["suite"])
        if allowed is not None and suite not in allowed:
            continue
        if seen[suite] < offset_per_suite:
            seen[suite] += 1
            continue
        seen[suite] += 1
        if limit_per_suite is not None and counts[suite] >= limit_per_suite:
            continue
        selected.append(episode)
        counts[suite] += 1

    output = Path(output_directory).expanduser().resolve()
    episode_directory = output / "by_episode"
    episode_directory.mkdir(parents=True, exist_ok=True)
    records: list[Mapping[str, object]] = []
    run_started = time.perf_counter()
    for ordinal, scenario in enumerate(selected, start=1):
        episode_id = str(scenario["episode_id"])
        destination = episode_directory / f"{episode_id}.json"
        print(
            f"[{ordinal:03d}/{len(selected):03d}] "
            f"{scenario['suite']} {episode_id}",
            flush=True,
        )
        if resume and destination.is_file():
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if (
                str(existing.get("episode_id")) != episode_id
                or str(existing.get("scenario_sha256"))
                != str(scenario["scenario_sha256"])
            ):
                raise ValueError(
                    f"existing result does not match frozen scenario: {destination}"
                )
            existing_mode = str(
                existing.get("model", {}).get(
                    "runtime_physical_edge_broad_phase",
                    LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
                )
            )
            if existing_mode != runtime_mode:
                raise ValueError(
                    "existing result uses another physical edge broad phase: "
                    f"{destination}"
                )
            expected_resolution = str(
                scenario.get(
                    "warning_resolution",
                    "bounded_repair_then_selective_hold_v1",
                )
            )
            existing_resolution = str(
                existing.get("controller", {}).get(
                    "warning_resolution",
                    "bounded_repair_then_selective_hold_v1",
                )
            )
            if existing_resolution != expected_resolution:
                raise ValueError(
                    "existing result uses another warning resolution: "
                    f"{destination}"
                )
            if episode_id not in retained or "frames" in existing:
                records.append(existing)
                existing_summary = existing["summary"]
                print(
                    f"  resumed {existing_summary['status']} arrived="
                    f"{existing_summary['agents_arrived']}/"
                    f"{existing_summary['agents_total']}",
                    flush=True,
                )
                continue
        started = time.perf_counter()
        try:
            record = run_episode(
                scenario,
                runtime_bundle,
                retain_trace=episode_id in retained,
                selective_warning_policy=selective_warning_policy,
            )
        except Exception as error:  # preserve every frozen episode in denominator
            record = _error_record(
                scenario,
                error,
                time.perf_counter() - started,
            )
            _write_json_atomic(destination, record)
            records.append(record)
            if fail_fast:
                raise
            print(f"  ERROR {type(error).__name__}: {error}", flush=True)
            continue
        _write_json_atomic(destination, record)
        records.append(record)
        summary = record["summary"]
        print(
            f"  {summary['status']} arrived="
            f"{summary['agents_arrived']}/{summary['agents_total']} "
            f"audit={summary['swept_collision_events']} "
            f"holds={summary['held_agent_actions']} "
            f"seconds={summary['wall_seconds']:.2f}",
            flush=True,
        )

    by_episode_id = {
        str(episode["episode_id"]): episode for episode in episodes
    }
    aggregate = aggregate_results(records)
    checkpoint_payload = runtime_bundle[1]
    decision_threshold = float(runtime_bundle[3])
    warning_resolutions = {
        str(
            scenario.get(
                "warning_resolution",
                "bounded_repair_then_selective_hold_v1",
            )
        )
        for scenario in selected
    }
    candidate_repair_values = {
        bool(scenario.get("candidate_repair_enabled", True))
        for scenario in selected
    }
    readmission_values = {
        bool(scenario.get("same_timestamp_readmission", True))
        for scenario in selected
    }
    detour_enabled_values = {
        bool(scenario.get("next_timestamp_detour_enabled", False))
        for scenario in selected
    }
    detour_angle_values = {
        tuple(float(value) for value in scenario.get("detour_angles_degrees", ()))
        for scenario in selected
    }
    if any(
        len(values) > 1
        for values in (
            warning_resolutions,
            candidate_repair_values,
            readmission_values,
            detour_enabled_values,
            detour_angle_values,
        )
    ):
        raise ValueError("selected scenarios mix controller safety semantics")
    warning_resolution = next(
        iter(warning_resolutions),
        "bounded_repair_then_selective_hold_v1",
    )
    candidate_repair_enabled = next(iter(candidate_repair_values), True)
    same_timestamp_readmission = next(iter(readmission_values), True)
    next_timestamp_detour_enabled = next(
        iter(detour_enabled_values), False
    )
    detour_angles_degrees = list(next(iter(detour_angle_values), ()))
    result = {
        "schema_version": "continuous_guard_benchmark_results_v2",
        "manifest_sha256": expected_hash,
        "protocol_version": manifest["protocol_version"],
        "model": {
            "model_type": checkpoint_payload.get("model_type"),
            "graph_contract_id": checkpoint_payload.get("graph_contract_id"),
            "decision_threshold": decision_threshold,
            "runtime_inference_mode": checkpoint_payload.get(
                "runtime_inference_mode", "single_full_view"
            ),
            "typed_view_thresholds": checkpoint_payload.get(
                "typed_view_thresholds"
            ),
            "typed_fusion": checkpoint_payload.get("typed_fusion"),
            "runtime_physical_edge_broad_phase": runtime_mode,
        },
        "controller": {
            "warning_resolution": warning_resolution,
            "candidate_repair_enabled": candidate_repair_enabled,
            "same_timestamp_readmission": same_timestamp_readmission,
            "next_timestamp_detour_enabled": (
                next_timestamp_detour_enabled
            ),
            "detour_angles_degrees": detour_angles_degrees,
            "selective_warning_policy": selective_warning_policy,
            "held_receiver_warning_propagation": (
                _held_receiver_warning_propagation(
                    selective_warning_policy
                )
            ),
            "selective_revalidation": (
                "after_each_sticky_hold_no_readmission"
                if not same_timestamp_readmission
                else _selective_revalidation_provenance(
                    selective_warning_policy
                )
            ),
            "commit_policy": "refuse_every_gat_positive_moving_proposal",
            "exact_geometry_role": (
                "offline_first_proposal_classification_and_post_commit_"
                "safety_audit_only"
            ),
        },
        "episodes_requested": len(selected),
        "episodes_recorded": len(records),
        "selection": {
            "suites": sorted(allowed) if allowed is not None else "all",
            "offset_per_suite": offset_per_suite,
            "limit_per_suite": limit_per_suite,
            "retain_trace_ids": sorted(retained),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "aggregate": aggregate,
        "stratified": stratified_aggregates(records, by_episode_id),
        "wall_seconds": time.perf_counter() - run_started,
        "episode_result_files": [
            f"by_episode/{record['episode_id']}.json" for record in records
        ],
    }
    _write_json_atomic(output / "benchmark_results.json", result)
    (output / "RESULTS.md").write_text(
        render_markdown_summary(result),
        encoding="utf-8",
    )
    return result


def render_markdown_summary(result: Mapping[str, object]) -> str:
    aggregate = result["aggregate"]
    stratified = result["stratified"]
    assert isinstance(aggregate, Mapping)
    assert isinstance(stratified, Mapping)
    suites = stratified["suite"]
    assert isinstance(suites, Mapping)
    waypoint_protocol = str(result.get("protocol_version", "")).endswith(
        ("_waypoints_v2", "_waypoints_v3", "_waypoints_v4")
    )
    receiver_specific_edges = (
        int(aggregate.get("obstacle_message_edges", 0))
        < int(aggregate.get("union_local_obstacle_message_edges", 0))
    )
    proposal_classification = aggregate.get(
        "initial_proposal_classification", {}
    )
    assert isinstance(proposal_classification, Mapping)
    lines = [
        "# Current continuous CollisionGAT benchmark",
        "",
        "The scenarios were locked before model execution. Swept geometry labels",
        "the first scored proposal offline and audits committed motion; it never",
        "changes controller decisions. Incomplete collision-free runs",
        "are not counted as safe completions.",
        "",
        "| Suite | Episodes | Safe complete | Agents arrived | Collision episodes | Stalled | Timed out |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, values in suites.items():
        assert isinstance(values, Mapping)
        statuses = values["status_counts"]
        assert isinstance(statuses, Mapping)
        lines.append(
            f"| {suite} | {values['episodes']} | "
            f"{values['completed_and_safe_episodes']} | "
            f"{values['agents_arrived']}/{values['agents_total']} | "
            f"{values['collision_episodes']} | "
            f"{statuses.get('stalled', 0)} | "
            f"{statuses.get('maximum_timesteps', 0)} |"
        )
    if waypoint_protocol and receiver_specific_edges:
        interpretation = [
            "Both suites use routes frozen before model execution. Synthetic routes",
            "are planned around the generated squares; Divided World 1 routes use",
            "the binary map. Each obstacle sends only to receivers whose declared",
            "one-step motion can reach it; the larger union-local edge count is",
            "retained separately for comparison. Only locally relevant senders enter",
            "CollisionGAT, which receives no goals, planner state, or global map.",
        ]
    elif waypoint_protocol:
        interpretation = [
            "Both suites use routes frozen before model execution. Synthetic routes",
            "are planned around the generated squares; Divided World 1 routes use",
            "the binary map. Only one-step-reachable obstacle senders enter",
            "CollisionGAT, which receives no goals, planner state, or global map.",
        ]
    else:
        interpretation = [
            "Both suites use direct goal proposals. CollisionGAT itself receives",
            "no goals, planner state, waypoint route, or global map.",
        ]
    lines.extend(
        [
            "",
            "## Guard diagnostics",
            "",
            f"- GAT-positive moving actions knowingly committed: **{aggregate['committed_gat_positive_moving_actions']}**",
            f"- Swept collision observations: **{aggregate['swept_collision_observations']}**",
            f"- Endpoint collision observations: **{aggregate['endpoint_collision_observations']}**",
            f"- First-score warned agent-actions: **{aggregate['pre_repair_warned_agent_actions']}**",
            f"- Direct-warning resolution holds: **{aggregate['direct_warning_held_agent_actions']}**",
            f"- Held agent-actions: **{aggregate['held_agent_actions']}** of **{aggregate['active_agent_proposals']}** active proposals",
            f"- Common-target reservation holds: **{aggregate['reservation_held_agent_actions']}**",
            f"- Actual obstacle-to-receiver message edges: **{aggregate['obstacle_message_edges']}**",
            f"- Legacy union-local obstacle edges: **{aggregate['union_local_obstacle_message_edges']}**",
            f"- Receiver-specific reduction from union-local edges: **{100.0 * aggregate['obstacle_message_edge_reduction_from_union_local']:.2f}%**",
            f"- Repair invocations: **{aggregate['repair_invocations']}**",
            f"- GAT forward passes: **{aggregate['gat_forward_passes']}**",
            "",
            "## First-proposal collision classification",
            "",
            (
                "- Agent decisions: "
                f"**{proposal_classification.get('agent_decisions', 0)}** "
                "with "
                f"**{proposal_classification.get('positive_support', 0)}** "
                "exact positives"
            ),
            (
                "- Precision / recall / F1: "
                f"**{float(proposal_classification.get('precision', 0.0)):.4f} / "
                f"{float(proposal_classification.get('recall', 0.0)):.4f} / "
                f"{float(proposal_classification.get('f1', 0.0)):.4f}**"
            ),
            "",
            "## Interpretation boundary",
            "",
            *interpretation,
            "The 50x50 coordinates",
            "and 11–13-agent episodes are out-of-training-range stress tests.",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "aggregate_results",
    "canonical_json_bytes",
    "render_markdown_summary",
    "run_manifest",
    "sha256_payload",
    "stratified_aggregates",
]
