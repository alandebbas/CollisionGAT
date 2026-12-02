"""Validation-only threshold calibration for the isolated raw-seven model.

This module intentionally imports only validation dataset paths and the two
predeclared calibration seed files. It never reads test datasets or the fixed
final-evaluation seed file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .checkpoint import load_multihead_checkpoint
from .config import (
    BOUNDARY_VAL_PATH,
    CALIBRATION_SEEDS_PATH,
    CHECKPOINT_DIR,
    CONFIRMATION_SEEDS_PATH,
    EVALUATION_DIR,
    GOAL_VAL_PATH,
    INPUT_DIM,
    LEGACY_CHECKPOINT,
    RANDOM_VAL_PATH,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .metrics import metrics_from_tensors
from .runtime import load_runtime_model
from .simulate_suite import run_seed_suite


CALIBRATION_SEEDS = tuple(range(100, 132))
CONFIRMATION_SEEDS = tuple(range(132, 148))
DEFAULT_CLOSED_LOOP_GRID = (
    0.300,
    0.325,
    0.350,
    0.375,
    0.400,
    0.425,
    0.450,
    0.475,
    0.500,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return slug or "checkpoint"


def dense_threshold_grid(start: float, stop: float, step: float) -> List[float]:
    if not all(math.isfinite(value) for value in (start, stop, step)):
        raise ValueError("Threshold-grid values must be finite")
    if step <= 0.0 or start > stop or start < 0.0 or stop > 1.0:
        raise ValueError("Invalid threshold-grid bounds")
    count = int(math.floor((stop - start) / step + 1e-9))
    values = [round(start + index * step, 6) for index in range(count + 1)]
    if values[-1] < stop - 1e-9:
        values.append(round(stop, 6))
    return values


def parse_thresholds(value: str) -> List[float]:
    thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not thresholds:
        raise ValueError("Closed-loop threshold grid cannot be empty")
    if any(not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in thresholds):
        raise ValueError("Closed-loop thresholds must be finite and within [0, 1]")
    return sorted(set(round(item, 6) for item in thresholds))


def load_predeclared_seeds(path: Path, expected: Sequence[int]) -> List[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in payload.get("seeds", [])]
    expected_list = [int(seed) for seed in expected]
    if seeds != expected_list:
        raise ValueError(
            f"{path.name} must contain exactly the predeclared seeds {expected_list}"
        )
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds in {path}")
    return seeds


def _per_node_graph_attribute(batch, name: str, graph_indices: torch.Tensor):
    values = getattr(batch, name)
    if not isinstance(values, torch.Tensor):
        values = torch.as_tensor(values)
    values = values.detach().cpu().view(-1)
    if values.numel() != int(batch.num_graphs):
        raise ValueError(
            f"Expected graph-level attribute {name!r}; got {values.numel()} "
            f"values for {batch.num_graphs} graphs"
        )
    return values[graph_indices.detach().cpu()]


@torch.no_grad()
def collect_predictions(
    model,
    graphs: Sequence[object],
    mask_name: str,
    group_name: str,
    batch_size: int,
    include_target_codes: bool = False,
) -> Dict[str, torch.Tensor]:
    model.eval()
    probabilities = []
    labels = []
    groups = []
    interactions = []
    cases = []

    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch in loader:
        logits = model(batch.x, batch.edge_index)
        mask = getattr(batch, mask_name).bool()
        selected_nodes = torch.where(mask)[0]
        graph_indices = batch.batch[selected_nodes]
        probabilities.append(torch.sigmoid(logits[selected_nodes]).detach().cpu())
        labels.append(batch.y[selected_nodes].detach().cpu().long())
        groups.append(_per_node_graph_attribute(batch, group_name, graph_indices))
        if include_target_codes:
            interactions.append(
                _per_node_graph_attribute(batch, "interaction_code", graph_indices)
            )
            cases.append(_per_node_graph_attribute(batch, "case_code", graph_indices))

    result = {
        "probabilities": torch.cat(probabilities),
        "labels": torch.cat(labels),
        "groups": torch.cat(groups).long(),
    }
    if include_target_codes:
        result["interactions"] = torch.cat(interactions).long()
        result["cases"] = torch.cat(cases).long()
    return result


def _group_confusion_counts(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    threshold: float,
    ordered_groups: torch.Tensor,
) -> np.ndarray:
    group_to_index = {
        int(group): index for index, group in enumerate(ordered_groups.tolist())
    }
    group_indices = np.fromiter(
        (group_to_index[int(group)] for group in groups.tolist()),
        dtype=np.int64,
        count=groups.numel(),
    )
    predictions = probabilities.numpy() >= threshold
    truth = labels.numpy().astype(bool)
    counts = np.zeros((ordered_groups.numel(), 4), dtype=np.float64)
    # Column order is tp, fp, tn, fn.
    counts[:, 0] = np.bincount(
        group_indices, weights=(predictions & truth), minlength=counts.shape[0]
    )
    counts[:, 1] = np.bincount(
        group_indices, weights=(predictions & ~truth), minlength=counts.shape[0]
    )
    counts[:, 2] = np.bincount(
        group_indices, weights=(~predictions & ~truth), minlength=counts.shape[0]
    )
    counts[:, 3] = np.bincount(
        group_indices, weights=(~predictions & truth), minlength=counts.shape[0]
    )
    return counts


def _f1_and_recall(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp, fp, _, fn = (counts[..., index] for index in range(4))
    f1_denominator = 2.0 * tp + fp + fn
    recall_denominator = tp + fn
    f1 = np.divide(
        2.0 * tp,
        f1_denominator,
        out=np.zeros_like(tp),
        where=f1_denominator > 0.0,
    )
    recall = np.divide(
        tp,
        recall_denominator,
        out=np.zeros_like(tp),
        where=recall_denominator > 0.0,
    )
    return f1, recall


class PairedGoalBootstrap:
    def __init__(
        self,
        candidate: Dict[str, torch.Tensor],
        baseline: Dict[str, torch.Tensor],
        baseline_threshold: float,
        replicates: int,
        seed: int,
    ) -> None:
        if not torch.equal(candidate["labels"], baseline["labels"]):
            raise ValueError("Candidate and baseline goal labels are misaligned")
        if not torch.equal(candidate["groups"], baseline["groups"]):
            raise ValueError("Candidate and baseline goal groups are misaligned")
        if replicates < 0:
            raise ValueError("Bootstrap replicates cannot be negative")

        self.candidate = candidate
        self.baseline = baseline
        self.replicates = replicates
        self.ordered_groups = torch.unique(candidate["groups"], sorted=True)
        if self.ordered_groups.numel() < 2:
            raise ValueError("Paired bootstrap requires at least two rollout groups")

        baseline_counts = _group_confusion_counts(
            baseline["probabilities"],
            baseline["labels"],
            baseline["groups"],
            baseline_threshold,
            self.ordered_groups,
        )
        if replicates:
            rng = np.random.default_rng(seed)
            sampled = rng.integers(
                0,
                self.ordered_groups.numel(),
                size=(replicates, self.ordered_groups.numel()),
            )
            weights = np.zeros(
                (replicates, self.ordered_groups.numel()), dtype=np.float64
            )
            for row, indices in enumerate(sampled):
                weights[row] = np.bincount(
                    indices, minlength=self.ordered_groups.numel()
                )
            self.weights = weights
            self.baseline_f1, self.baseline_recall = _f1_and_recall(
                weights @ baseline_counts
            )
        else:
            self.weights = None
            aggregate = baseline_counts.sum(axis=0, keepdims=True)
            self.baseline_f1, self.baseline_recall = _f1_and_recall(aggregate)

    def lower_delta_bounds(self, threshold: float) -> Dict[str, float | int]:
        candidate_counts = _group_confusion_counts(
            self.candidate["probabilities"],
            self.candidate["labels"],
            self.candidate["groups"],
            threshold,
            self.ordered_groups,
        )
        if self.weights is None:
            candidate_aggregate = candidate_counts.sum(axis=0, keepdims=True)
        else:
            candidate_aggregate = self.weights @ candidate_counts
        candidate_f1, candidate_recall = _f1_and_recall(candidate_aggregate)
        f1_delta = candidate_f1 - self.baseline_f1
        recall_delta = candidate_recall - self.baseline_recall
        quantile = 0.05 if self.replicates else 0.0
        return {
            "replicates": self.replicates,
            "cluster_attribute": "rollout_idx",
            "one_sided_confidence": 0.95,
            "goal_f1_delta_lower": float(np.quantile(f1_delta, quantile)),
            "goal_recall_delta_lower": float(
                np.quantile(recall_delta, quantile)
            ),
        }


def target_breakdown_from_predictions(
    predictions: Dict[str, torch.Tensor], threshold: float
) -> Dict[str, object]:
    probabilities = predictions["probabilities"]
    labels = predictions["labels"]
    interactions = predictions["interactions"]
    cases = predictions["cases"]
    by_interaction = {}
    by_interaction_and_case = {}
    positive_case_recalls = []

    for interaction in sorted(int(value) for value in torch.unique(interactions)):
        interaction_mask = interactions == interaction
        interaction_metrics = metrics_from_tensors(
            probabilities[interaction_mask], labels[interaction_mask], threshold
        )
        by_interaction[str(interaction)] = interaction_metrics
        if int(labels[interaction_mask].sum()) > 0:
            positive_case_recalls.append(float(interaction_metrics["recall"]))

        interaction_cases = torch.unique(cases[interaction_mask])
        for case in sorted(int(value) for value in interaction_cases):
            case_mask = interaction_mask & (cases == case)
            case_metrics = metrics_from_tensors(
                probabilities[case_mask], labels[case_mask], threshold
            )
            by_interaction_and_case[f"{interaction}:{case}"] = case_metrics
            if int(labels[case_mask].sum()) > 0:
                positive_case_recalls.append(float(case_metrics["recall"]))

    return {
        "by_interaction": by_interaction,
        "by_interaction_and_case": by_interaction_and_case,
        "minimum_positive_subgroup_recall": min(
            positive_case_recalls, default=0.0
        ),
    }


def offline_threshold_entry(
    threshold: float,
    candidate_goal: Dict[str, torch.Tensor],
    candidate_target: Dict[str, torch.Tensor],
    candidate_random: Dict[str, torch.Tensor],
    baseline_goal_metrics: Dict[str, float | int],
    bootstrap: PairedGoalBootstrap,
    absolute_goal_f1_guard: float,
    goal_f1_margin: float,
    goal_recall_margin: float,
) -> Dict[str, object]:
    goal_metrics = metrics_from_tensors(
        candidate_goal["probabilities"], candidate_goal["labels"], threshold
    )
    target_metrics = metrics_from_tensors(
        candidate_target["probabilities"], candidate_target["labels"], threshold
    )
    random_metrics = metrics_from_tensors(
        candidate_random["probabilities"], candidate_random["labels"], threshold
    )
    target_breakdown = target_breakdown_from_predictions(candidate_target, threshold)
    bootstrap_bounds = bootstrap.lower_delta_bounds(threshold)

    f1_floor = max(
        absolute_goal_f1_guard,
        float(baseline_goal_metrics["f1"]) - goal_f1_margin,
    )
    recall_floor = float(baseline_goal_metrics["recall"]) - goal_recall_margin
    point_f1_delta = float(goal_metrics["f1"]) - float(
        baseline_goal_metrics["f1"]
    )
    point_recall_delta = float(goal_metrics["recall"]) - float(
        baseline_goal_metrics["recall"]
    )
    checks = {
        "absolute_or_relative_goal_f1": float(goal_metrics["f1"]) >= f1_floor,
        "goal_recall_noninferiority": float(goal_metrics["recall"]) >= recall_floor,
        "bootstrap_goal_f1_noninferiority": float(
            bootstrap_bounds["goal_f1_delta_lower"]
        )
        >= -goal_f1_margin,
        "bootstrap_goal_recall_noninferiority": float(
            bootstrap_bounds["goal_recall_delta_lower"]
        )
        >= -goal_recall_margin,
    }
    safety_recall = min(
        float(target_breakdown["minimum_positive_subgroup_recall"]),
        float(random_metrics["recall"]),
    )
    return {
        "threshold": threshold,
        "eligible_for_closed_loop": all(checks.values()),
        "goal_val": goal_metrics,
        "target_focus_val": target_metrics,
        "target_focus_breakdown": target_breakdown,
        "random_focus_val": random_metrics,
        "minimum_safety_recall": safety_recall,
        "goal_noninferiority": {
            "goal_f1_floor": f1_floor,
            "goal_recall_floor": recall_floor,
            "goal_f1_point_delta": point_f1_delta,
            "goal_recall_point_delta": point_recall_delta,
            "checks": checks,
            "paired_bootstrap": bootstrap_bounds,
        },
    }


def compare_closed_loop_suites(
    candidate_suite: Dict[str, object], baseline_suite: Dict[str, object]
) -> Dict[str, object]:
    baseline_by_seed = {
        int(result["seed"]): result for result in baseline_suite["results"]
    }
    candidate_by_seed = {
        int(result["seed"]): result for result in candidate_suite["results"]
    }
    if set(candidate_by_seed) != set(baseline_by_seed):
        raise ValueError("Candidate and baseline suites use different seeds")

    completion_regressions = []
    remaining_agent_regressions = []
    for seed in sorted(baseline_by_seed):
        baseline = baseline_by_seed[seed]
        candidate = candidate_by_seed[seed]
        if bool(baseline["completed"]) and not bool(candidate["completed"]):
            completion_regressions.append(seed)
        if int(candidate["remaining_agents"]) > int(baseline["remaining_agents"]):
            remaining_agent_regressions.append(seed)

    baseline_summary = baseline_suite["summary"]
    candidate_summary = candidate_suite["summary"]
    event_delta = int(candidate_summary["total_collision_events"]) - int(
        baseline_summary["total_collision_events"]
    )
    false_negative_delta = int(
        candidate_summary["total_false_negative_events"]
    ) - int(baseline_summary["total_false_negative_events"])
    checks = {
        "no_completion_regression": not completion_regressions,
        "no_additional_remaining_agents": not remaining_agent_regressions,
        "no_increase_in_total_collision_events": event_delta <= 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "completion_regression_seeds": completion_regressions,
        "remaining_agent_regression_seeds": remaining_agent_regressions,
        "total_collision_event_delta": event_delta,
        "false_negative_event_delta": false_negative_delta,
        "repair_check_delta": int(candidate_summary["total_repair_checks"])
        - int(baseline_summary["total_repair_checks"]),
    }


def write_calibrated_checkpoint(
    source: Path,
    output: Path,
    threshold: float,
    calibration_metadata: Dict[str, object],
) -> None:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if int(payload.get("input_dim", -1)) != INPUT_DIM:
        raise ValueError("Calibration can only publish a strict raw-seven checkpoint")
    if bool(payload.get("uses_engineered_pair_features", True)):
        raise ValueError("Checkpoint reports engineered pair features")
    payload["threshold"] = float(threshold)
    payload["decision_threshold"] = float(threshold)
    payload["threshold_calibration"] = calibration_metadata
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate a raw-seven checkpoint without reading test data or final "
            "evaluation seeds."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, default=LEGACY_CHECKPOINT)
    parser.add_argument("--baseline-threshold", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--dense-min", type=float, default=0.20)
    parser.add_argument("--dense-max", type=float, default=0.50)
    parser.add_argument("--dense-step", type=float, default=0.005)
    parser.add_argument(
        "--closed-loop-grid",
        default=",".join(f"{value:.3f}" for value in DEFAULT_CLOSED_LOOP_GRID),
    )
    parser.add_argument("--goal-f1-absolute-guard", type=float, default=0.974)
    parser.add_argument("--goal-f1-margin", type=float, default=0.005)
    parser.add_argument("--goal-recall-margin", type=float, default=0.001)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_715)
    parser.add_argument("--max-timesteps", type=int, default=180)
    parser.add_argument("--max-repair-attempts", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_artifact_dirs()
    started = time.perf_counter()
    torch.set_num_threads(args.num_threads)
    device = torch.device("cpu")

    if not 0.0 <= args.baseline_threshold <= 1.0:
        raise ValueError("--baseline-threshold must be within [0, 1]")
    if args.batch_size < 1 or args.num_threads < 1:
        raise ValueError("--batch-size and --num-threads must be positive")
    if args.goal_f1_margin < 0.0 or args.goal_recall_margin < 0.0:
        raise ValueError("Noninferiority margins cannot be negative")

    calibration_seeds = load_predeclared_seeds(
        CALIBRATION_SEEDS_PATH, CALIBRATION_SEEDS
    )
    confirmation_seeds = load_predeclared_seeds(
        CONFIRMATION_SEEDS_PATH, CONFIRMATION_SEEDS
    )
    if set(calibration_seeds) & set(confirmation_seeds):
        raise ValueError("Calibration and confirmation seed blocks overlap")

    dense_thresholds = dense_threshold_grid(
        args.dense_min, args.dense_max, args.dense_step
    )
    closed_loop_thresholds = parse_thresholds(args.closed_loop_grid)
    all_thresholds = sorted(set(dense_thresholds) | set(closed_loop_thresholds))

    print("Loading validation-only datasets...", flush=True)
    goal_val = torch.load(GOAL_VAL_PATH, weights_only=False)
    target_val = torch.load(BOUNDARY_VAL_PATH, weights_only=False)
    random_val = torch.load(RANDOM_VAL_PATH, weights_only=False)
    candidate_model, candidate_payload = load_multihead_checkpoint(
        args.checkpoint, device
    )
    if int(candidate_payload.get("input_dim", -1)) != INPUT_DIM or bool(
        candidate_payload.get("uses_engineered_pair_features", True)
    ):
        raise ValueError("Candidate must preserve the strict raw-seven contract")
    baseline_model, baseline_payload = load_runtime_model(
        args.baseline_checkpoint, device
    )

    print("Caching validation probabilities once per model...", flush=True)
    candidate_goal = collect_predictions(
        candidate_model,
        goal_val,
        mask_name="moving_mask",
        group_name="rollout_idx",
        batch_size=args.batch_size,
    )
    baseline_goal = collect_predictions(
        baseline_model,
        goal_val,
        mask_name="moving_mask",
        group_name="rollout_idx",
        batch_size=args.batch_size,
    )
    candidate_target = collect_predictions(
        candidate_model,
        target_val,
        mask_name="focus_mask",
        group_name="scenario_id",
        batch_size=args.batch_size,
        include_target_codes=True,
    )
    candidate_random = collect_predictions(
        candidate_model,
        random_val,
        mask_name="focus_mask",
        group_name="scenario_id",
        batch_size=args.batch_size,
    )

    baseline_goal_metrics = metrics_from_tensors(
        baseline_goal["probabilities"],
        baseline_goal["labels"],
        args.baseline_threshold,
    )
    bootstrap = PairedGoalBootstrap(
        candidate_goal,
        baseline_goal,
        args.baseline_threshold,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    entries_by_threshold = {
        threshold: offline_threshold_entry(
            threshold,
            candidate_goal,
            candidate_target,
            candidate_random,
            baseline_goal_metrics,
            bootstrap,
            args.goal_f1_absolute_guard,
            args.goal_f1_margin,
            args.goal_recall_margin,
        )
        for threshold in all_thresholds
    }
    dense_entries = [entries_by_threshold[value] for value in dense_thresholds]
    closed_loop_entries = [
        entries_by_threshold[value] for value in closed_loop_thresholds
    ]
    eligible_closed_loop = [
        entry
        for entry in closed_loop_entries
        if bool(entry["eligible_for_closed_loop"])
    ]
    print(
        "offline eligible closed-loop thresholds: "
        + (
            ", ".join(f"{entry['threshold']:.3f}" for entry in eligible_closed_loop)
            if eligible_closed_loop
            else "none"
        ),
        flush=True,
    )

    report_stem = safe_slug(
        f"{args.checkpoint.parent.name}_{args.checkpoint.stem}"
    )
    output = resolve_experiment_output(
        args.output
        if args.output is not None
        else EVALUATION_DIR / f"{report_stem}_threshold_calibration.json"
    )
    checkpoint_output = resolve_experiment_output(
        args.checkpoint_output
        if args.checkpoint_output is not None
        else CHECKPOINT_DIR / f"{report_stem}_calibrated.pt"
    )

    report: Dict[str, object] = {
        "protocol_version": 1,
        "status": "offline_no_eligible_threshold",
        "raw_feature_contract": {
            "input_dim": INPUT_DIM,
            "uses_engineered_pair_features": False,
            "node_features": candidate_payload.get("node_features"),
        },
        "selection_policy": {
            "test_datasets_read": False,
            "fixed_evaluation_seeds_read": False,
            "calibration_seed_role": "threshold_selection_only",
            "confirmation_seed_role": "one_shot_confirmation_only",
            "closed_loop_feasibility": [
                "no_completion_regression",
                "no_additional_remaining_agents",
                "no_increase_in_total_collision_events",
            ],
            "lexicographic_objective": [
                "minimum_false_negative_events",
                "minimum_total_collision_events",
                "minimum_total_repair_checks",
                "highest_threshold",
            ],
        },
        "candidate": {
            "path": str(args.checkpoint),
            "sha256": sha256(args.checkpoint),
            "epoch": candidate_payload.get("epoch"),
            "selection": candidate_payload.get("selection"),
        },
        "baseline": {
            "path": str(args.baseline_checkpoint),
            "sha256": sha256(args.baseline_checkpoint),
            "threshold": args.baseline_threshold,
            "model_type": baseline_payload.get("model_type", "legacy"),
            "goal_val": baseline_goal_metrics,
        },
        "validation_inputs": {
            "goal_val": {"path": str(GOAL_VAL_PATH), "sha256": sha256(GOAL_VAL_PATH)},
            "target_val": {
                "path": str(BOUNDARY_VAL_PATH),
                "sha256": sha256(BOUNDARY_VAL_PATH),
            },
            "random_val": {
                "path": str(RANDOM_VAL_PATH),
                "sha256": sha256(RANDOM_VAL_PATH),
            },
        },
        "seed_inputs": {
            "calibration": {
                "path": str(CALIBRATION_SEEDS_PATH),
                "sha256": sha256(CALIBRATION_SEEDS_PATH),
                "seeds": calibration_seeds,
            },
            "confirmation": {
                "path": str(CONFIRMATION_SEEDS_PATH),
                "sha256": sha256(CONFIRMATION_SEEDS_PATH),
                "seeds": confirmation_seeds,
            },
        },
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "offline": {
            "dense_thresholds": dense_thresholds,
            "dense_sweep": dense_entries,
            "closed_loop_grid": closed_loop_entries,
            "eligible_closed_loop_thresholds": [
                float(entry["threshold"]) for entry in eligible_closed_loop
            ],
        },
        "calibration_closed_loop": None,
        "selection": None,
        "confirmation_closed_loop": None,
        "calibrated_checkpoint": None,
    }

    if eligible_closed_loop:
        print("Running calibration baseline on predeclared seeds 100-131...", flush=True)
        calibration_baseline = run_seed_suite(
            args.baseline_checkpoint,
            calibration_seeds,
            args.baseline_threshold,
            args.max_timesteps,
            args.max_repair_attempts,
        )
        candidate_runs = []
        for entry in eligible_closed_loop:
            threshold = float(entry["threshold"])
            suite = run_seed_suite(
                args.checkpoint,
                calibration_seeds,
                threshold,
                args.max_timesteps,
                args.max_repair_attempts,
            )
            feasibility = compare_closed_loop_suites(suite, calibration_baseline)
            candidate_run = {
                "threshold": threshold,
                "offline": entry,
                "suite": suite,
                "feasibility": feasibility,
            }
            candidate_runs.append(candidate_run)
            print(
                f"calibration threshold={threshold:.3f} "
                f"events={suite['summary']['total_collision_events']} "
                f"fn={suite['summary']['total_false_negative_events']} "
                f"complete={suite['summary']['completed_seeds']}/{len(calibration_seeds)} "
                f"feasible={feasibility['passed']}",
                flush=True,
            )

        feasible = [
            item for item in candidate_runs if bool(item["feasibility"]["passed"])
        ]
        report["calibration_closed_loop"] = {
            "baseline": calibration_baseline,
            "candidates": candidate_runs,
        }
        if feasible:
            selected = min(
                feasible,
                key=lambda item: (
                    int(item["suite"]["summary"]["total_false_negative_events"]),
                    int(item["suite"]["summary"]["total_collision_events"]),
                    int(item["suite"]["summary"]["total_repair_checks"]),
                    -float(item["threshold"]),
                ),
            )
            selected_threshold = float(selected["threshold"])
            report["status"] = "selected_pending_confirmation"
            report["selection"] = {
                "threshold": selected_threshold,
                "offline": selected["offline"],
                "calibration_summary": selected["suite"]["summary"],
                "calibration_feasibility": selected["feasibility"],
            }

            print(
                f"Selected {selected_threshold:.3f}; running one-shot confirmation "
                "on seeds 132-147...",
                flush=True,
            )
            confirmation_baseline = run_seed_suite(
                args.baseline_checkpoint,
                confirmation_seeds,
                args.baseline_threshold,
                args.max_timesteps,
                args.max_repair_attempts,
            )
            confirmation_candidate = run_seed_suite(
                args.checkpoint,
                confirmation_seeds,
                selected_threshold,
                args.max_timesteps,
                args.max_repair_attempts,
            )
            confirmation_feasibility = compare_closed_loop_suites(
                confirmation_candidate, confirmation_baseline
            )
            report["confirmation_closed_loop"] = {
                "baseline": confirmation_baseline,
                "candidate": confirmation_candidate,
                "feasibility": confirmation_feasibility,
            }
            if confirmation_feasibility["passed"]:
                report["status"] = "confirmed"
                calibration_metadata = {
                    "protocol_version": 1,
                    "decision_threshold": selected_threshold,
                    "report_path": str(output),
                    "candidate_checkpoint_sha256": report["candidate"]["sha256"],
                    "validation_dataset_sha256": {
                        key: value["sha256"]
                        for key, value in report["validation_inputs"].items()
                    },
                    "calibration_seed_file_sha256": report["seed_inputs"][
                        "calibration"
                    ]["sha256"],
                    "confirmation_seed_file_sha256": report["seed_inputs"][
                        "confirmation"
                    ]["sha256"],
                    "calibration_summary": selected["suite"]["summary"],
                    "confirmation_summary": confirmation_candidate["summary"],
                }
                write_calibrated_checkpoint(
                    args.checkpoint,
                    checkpoint_output,
                    selected_threshold,
                    calibration_metadata,
                )
                report["calibrated_checkpoint"] = {
                    "path": str(checkpoint_output),
                    "sha256": sha256(checkpoint_output),
                    "decision_threshold": selected_threshold,
                }
            else:
                report["status"] = "confirmation_failed"
        else:
            report["status"] = "closed_loop_no_feasible_threshold"

    report["elapsed_seconds"] = time.perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_threshold": (
                    report["selection"]["threshold"] if report["selection"] else None
                ),
                "calibrated_checkpoint": report["calibrated_checkpoint"],
                "elapsed_seconds": report["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"Saved full calibration report: {output}", flush=True)


if __name__ == "__main__":
    main()
