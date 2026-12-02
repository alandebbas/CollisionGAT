"""Evaluation and leakage-safe threshold calibration for raw-five graph views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as functional
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .config import EPS
from .dataset import CASE_CODE, MESSAGE_MODES, MODE_CODE, SPLIT_CODE


@dataclass(frozen=True)
class PredictionBundle:
    probabilities: np.ndarray
    labels: np.ndarray
    case_codes: np.ndarray
    mode_codes: np.ndarray
    split_codes: np.ndarray
    scenario_indices: np.ndarray
    loss: float
    graph_count: int


def average_precision(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Step-integral PR-AUC, equivalent to binary average precision."""

    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    positive = np.asarray(labels).reshape(-1) >= 0.5
    positives = int(positive.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-probabilities, kind="stable")
    ordered_scores = probabilities[order]
    ordered_positive = positive[order]
    true_positive = np.cumsum(ordered_positive)
    false_positive = np.cumsum(~ordered_positive)
    # Score after each complete tie group so arbitrary equal-score ordering
    # cannot change the reported PR-AUC.
    group_ends = np.concatenate(
        (
            np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]),
            np.asarray([ordered_scores.size - 1]),
        )
    )
    recall = true_positive[group_ends] / positives
    precision = true_positive[group_ends] / np.maximum(
        true_positive[group_ends] + false_positive[group_ends],
        1,
    )
    recall_gain = np.diff(np.concatenate((np.asarray([0.0]), recall)))
    return float(np.sum(recall_gain * precision))


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    bins: int = 15,
) -> float:
    if bins < 1:
        raise ValueError("bins must be positive")
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    if probabilities.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = probabilities.size
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            selected = (
                (probabilities >= edges[index])
                & (probabilities <= edges[index + 1])
            )
        else:
            selected = (
                (probabilities >= edges[index])
                & (probabilities < edges[index + 1])
            )
        count = int(selected.sum())
        if count:
            confidence = float(probabilities[selected].mean())
            frequency = float(labels[selected].mean())
            error += count / total * abs(confidence - frequency)
    return float(error)


def _metrics_from_predictions(
    probabilities: np.ndarray,
    labels: np.ndarray,
    predicted: np.ndarray,
) -> Dict[str, float | int]:
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    positive = np.asarray(labels).reshape(-1) >= 0.5
    predicted = np.asarray(predicted, dtype=bool).reshape(-1)
    if not (probabilities.size == positive.size == predicted.size):
        raise ValueError("Probability, label, and prediction lengths differ")

    tp = int(np.logical_and(predicted, positive).sum())
    fp = int(np.logical_and(predicted, ~positive).sum())
    tn = int(np.logical_and(~predicted, ~positive).sum())
    fn = int(np.logical_and(~predicted, positive).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, EPS)
    f2 = 5.0 * precision * recall / max(4.0 * precision + recall, EPS)
    count = positive.size
    return {
        "count": int(count),
        "positives": int(positive.sum()),
        "negatives": int((~positive).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "f1": f1,
        "f2": f2,
        "accuracy": (tp + tn) / max(count, 1),
        "positive_rate": float(positive.mean()) if count else 0.0,
        "predicted_positive_rate": float(predicted.mean()) if count else 0.0,
        "pr_auc": average_precision(probabilities, positive),
        "brier": (
            float(np.mean((probabilities - positive.astype(float)) ** 2))
            if count
            else 0.0
        ),
        "ece_15": expected_calibration_error(
            probabilities, positive.astype(float), bins=15
        ),
    }


def binary_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Dict[str, float | int]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    result = _metrics_from_predictions(
        probabilities,
        labels,
        probabilities >= threshold,
    )
    result["threshold"] = float(threshold)
    return result


def _selection_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Dict[str, float | int]:
    """Cheap confusion metrics for dense threshold sweeps."""

    positive = np.asarray(labels).reshape(-1) >= 0.5
    predicted = np.asarray(probabilities).reshape(-1) >= threshold
    tp = int(np.logical_and(predicted, positive).sum())
    fp = int(np.logical_and(predicted, ~positive).sum())
    tn = int(np.logical_and(~predicted, ~positive).sum())
    fn = int(np.logical_and(~predicted, positive).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, EPS)
    f2 = 5.0 * precision * recall / max(4.0 * precision + recall, EPS)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
    }


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    graphs: Sequence[Data] | torch.utils.data.Dataset,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> PredictionBundle:
    model.eval()
    loader = DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    probability_parts = []
    label_parts = []
    case_parts = []
    mode_parts = []
    split_parts = []
    scenario_parts = []
    total_loss = 0.0
    total_nodes = 0
    graph_count = 0

    for batch in loader:
        graph_count += int(batch.num_graphs)
        # PyG treats attribute names containing ``index`` as graph indices and
        # increments them during batching.  Recover each original graph before
        # reading scenario metadata; otherwise ``scenario_index`` differs
        # across the three views of the same physical scene.
        metadata_graphs = batch.to_data_list()
        metadata_case = []
        metadata_mode = []
        metadata_split = []
        metadata_scenario = []
        for graph in metadata_graphs:
            graph_mask = graph.moving_mask
            metadata_case.append(graph.case_code[graph_mask].cpu().numpy())
            metadata_mode.append(graph.mode_code[graph_mask].cpu().numpy())
            metadata_split.append(graph.split_code[graph_mask].cpu().numpy())
            metadata_scenario.append(
                graph.scenario_index[graph_mask].cpu().numpy()
            )
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        mask = batch.moving_mask
        labels = batch.y[mask].float()
        selected_logits = logits[mask]
        total_loss += float(
            functional.binary_cross_entropy_with_logits(
                selected_logits,
                labels,
                reduction="sum",
            ).item()
        )
        total_nodes += int(labels.numel())
        probability_parts.append(torch.sigmoid(selected_logits).cpu().numpy())
        label_parts.append(labels.cpu().numpy())
        case_parts.append(np.concatenate(metadata_case))
        mode_parts.append(np.concatenate(metadata_mode))
        split_parts.append(np.concatenate(metadata_split))
        scenario_parts.append(np.concatenate(metadata_scenario))

    if not probability_parts:
        empty_float = np.empty(0, dtype=np.float64)
        empty_int = np.empty(0, dtype=np.int64)
        return PredictionBundle(
            empty_float,
            empty_float.copy(),
            empty_int,
            empty_int.copy(),
            empty_int.copy(),
            empty_int.copy(),
            0.0,
            0,
        )
    return PredictionBundle(
        probabilities=np.concatenate(probability_parts),
        labels=np.concatenate(label_parts),
        case_codes=np.concatenate(case_parts),
        mode_codes=np.concatenate(mode_parts),
        split_codes=np.concatenate(split_parts),
        scenario_indices=np.concatenate(scenario_parts),
        loss=total_loss / max(total_nodes, 1),
        graph_count=graph_count,
    )


def _threshold_vector(
    mode_codes: np.ndarray,
    thresholds: float | Mapping[str, float],
) -> np.ndarray:
    if isinstance(thresholds, (float, int)):
        return np.full(mode_codes.shape, float(thresholds), dtype=np.float64)
    missing = set(MESSAGE_MODES) - set(thresholds)
    if missing:
        raise ValueError(f"Missing thresholds for modes: {sorted(missing)}")
    result = np.empty(mode_codes.shape, dtype=np.float64)
    for mode, code in MODE_CODE.items():
        result[mode_codes == code] = float(thresholds[mode])
    return result


def _policy_thresholds(
    thresholds: float | Mapping[str, float],
) -> Dict[str, float]:
    if isinstance(thresholds, (float, int)):
        result = {mode: float(thresholds) for mode in MESSAGE_MODES}
    else:
        missing = set(MESSAGE_MODES) - set(thresholds)
        if missing:
            raise ValueError(f"Missing thresholds for modes: {sorted(missing)}")
        result = {mode: float(thresholds[mode]) for mode in MESSAGE_MODES}
    invalid = {
        mode: threshold
        for mode, threshold in result.items()
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0
    }
    if invalid:
        raise ValueError(
            "Every deployed-policy threshold must lie in [0, 1]; "
            f"invalid values: {invalid}"
        )
    return result


def _validate_bundle_lengths(bundle: PredictionBundle) -> int:
    arrays = {
        "probabilities": bundle.probabilities,
        "labels": bundle.labels,
        "case_codes": bundle.case_codes,
        "mode_codes": bundle.mode_codes,
        "split_codes": bundle.split_codes,
        "scenario_indices": bundle.scenario_indices,
    }
    lengths = {
        name: int(np.asarray(values).reshape(-1).size)
        for name, values in arrays.items()
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"PredictionBundle array lengths differ: {lengths}")
    return lengths["probabilities"]


def _align_policy_rows(
    bundle: PredictionBundle,
) -> Dict[str, object]:
    """Align each mover across the three counterfactual graph views.

    ``build_scenario_graph`` places active movers in sorted agent-ID order in
    every view.  ``PredictionBundle`` intentionally stores only supervised
    mover rows, so mover ordinal within ``(split, scenario, mode)`` is the
    strongest available identity.  The checks below make that contract
    explicit and fail closed if a view is missing, reordered at scene level,
    or carries inconsistent labels/case metadata.
    """

    count = _validate_bundle_lengths(bundle)
    probabilities = np.asarray(
        bundle.probabilities, dtype=np.float64
    ).reshape(-1)
    labels = np.asarray(bundle.labels, dtype=np.float64).reshape(-1)
    case_codes = np.asarray(bundle.case_codes, dtype=np.int64).reshape(-1)
    mode_codes = np.asarray(bundle.mode_codes, dtype=np.int64).reshape(-1)
    split_codes = np.asarray(bundle.split_codes, dtype=np.int64).reshape(-1)
    scenario_indices = np.asarray(
        bundle.scenario_indices, dtype=np.int64
    ).reshape(-1)

    if count == 0:
        return {
            "probabilities": {
                mode: np.empty(0, dtype=np.float64)
                for mode in MESSAGE_MODES
            },
            "labels": {
                mode: np.empty(0, dtype=np.float64)
                for mode in MESSAGE_MODES
            },
            "case_codes": np.empty(0, dtype=np.int64),
            "split_codes": np.empty(0, dtype=np.int64),
            "scenario_indices": np.empty(0, dtype=np.int64),
            "mover_ordinals": np.empty(0, dtype=np.int64),
            "scenario_count": 0,
        }
    if not bool(np.isfinite(probabilities).all()):
        raise ValueError("PredictionBundle probabilities must be finite")
    if bool(np.any(probabilities < 0.0)) or bool(np.any(probabilities > 1.0)):
        raise ValueError("PredictionBundle probabilities must lie in [0, 1]")
    if not bool(np.isfinite(labels).all()) or not bool(
        ((labels == 0.0) | (labels == 1.0)).all()
    ):
        raise ValueError("PredictionBundle labels must be finite and binary")

    known_mode_codes = set(MODE_CODE.values())
    observed_mode_codes = set(int(value) for value in np.unique(mode_codes))
    if observed_mode_codes != known_mode_codes:
        raise ValueError(
            "Joint policy evaluation requires exactly the full, agents_only, "
            "and obstacles_only views; observed mode codes "
            f"{sorted(observed_mode_codes)}"
        )

    scene_keys = sorted(
        {
            (int(split), int(scenario))
            for split, scenario in zip(split_codes, scenario_indices)
        }
    )
    aligned_indices: Dict[str, List[int]] = {
        mode: [] for mode in MESSAGE_MODES
    }
    aligned_case_codes: List[int] = []
    aligned_split_codes: List[int] = []
    aligned_scenarios: List[int] = []
    mover_ordinals: List[int] = []

    for split_code, scenario_index in scene_keys:
        common_scene = (
            (split_codes == split_code)
            & (scenario_indices == scenario_index)
        )
        indices_by_mode = {
            mode: np.flatnonzero(
                common_scene & (mode_codes == MODE_CODE[mode])
            )
            for mode in MESSAGE_MODES
        }
        mover_counts = {
            mode: int(indices.size)
            for mode, indices in indices_by_mode.items()
        }
        if len(set(mover_counts.values())) != 1 or not next(
            iter(mover_counts.values())
        ):
            raise ValueError(
                "Counterfactual views have different mover counts for "
                f"split={split_code}, scenario={scenario_index}: "
                f"{mover_counts}"
            )
        full_indices = indices_by_mode["full"]
        reference_cases = case_codes[full_indices]
        unique_cases = np.unique(reference_cases)
        if unique_cases.size != 1:
            raise ValueError(
                "Every mover in a physical scenario must share one case code; "
                f"split={split_code}, scenario={scenario_index} has "
                f"{unique_cases.tolist()}"
            )
        for mode, indices in indices_by_mode.items():
            if not np.array_equal(case_codes[indices], reference_cases):
                raise ValueError(
                    "Counterfactual views disagree on mover ordering/case "
                    f"metadata for split={split_code}, "
                    f"scenario={scenario_index}, mode={mode}"
                )
            aligned_indices[mode].extend(int(value) for value in indices)
        mover_count = mover_counts["full"]
        aligned_case_codes.extend(int(value) for value in reference_cases)
        aligned_split_codes.extend([split_code] * mover_count)
        aligned_scenarios.extend([scenario_index] * mover_count)
        mover_ordinals.extend(range(mover_count))

    expected_graph_count = len(scene_keys) * len(MESSAGE_MODES)
    if bundle.graph_count not in (0, expected_graph_count):
        raise ValueError(
            "PredictionBundle graph_count disagrees with the three-view "
            f"scenario contract: got {bundle.graph_count}, expected "
            f"{expected_graph_count}"
        )

    aligned_probabilities = {
        mode: probabilities[np.asarray(indices, dtype=np.int64)]
        for mode, indices in aligned_indices.items()
    }
    aligned_labels = {
        mode: labels[np.asarray(indices, dtype=np.int64)]
        for mode, indices in aligned_indices.items()
    }
    any_labels = aligned_labels["full"] >= 0.5
    cause_union = (
        (aligned_labels["agents_only"] >= 0.5)
        | (aligned_labels["obstacles_only"] >= 0.5)
    )
    if not np.array_equal(any_labels, cause_union):
        mismatch = int(np.logical_xor(any_labels, cause_union).sum())
        raise ValueError(
            "Full-view labels must equal the union of agent and obstacle "
            f"cause labels; found {mismatch} mismatched mover rows"
        )

    return {
        "probabilities": aligned_probabilities,
        "labels": aligned_labels,
        "case_codes": np.asarray(aligned_case_codes, dtype=np.int64),
        "split_codes": np.asarray(aligned_split_codes, dtype=np.int64),
        "scenario_indices": np.asarray(aligned_scenarios, dtype=np.int64),
        "mover_ordinals": np.asarray(mover_ordinals, dtype=np.int64),
        "scenario_count": len(scene_keys),
    }


def deployed_policy_metrics(
    bundle: PredictionBundle,
    thresholds: float | Mapping[str, float],
) -> Dict[str, object]:
    """Evaluate the exact three-pass policy used by the controller.

    The full view is the safety gate.  Cause-specific decisions are permitted
    only when that gate is unsafe.  This matters especially for obstacle
    attribution because it creates an irreversible, shared map update.
    """

    policy_thresholds = _policy_thresholds(thresholds)
    aligned = _align_policy_rows(bundle)
    probabilities = aligned["probabilities"]
    labels = aligned["labels"]
    full_probability = probabilities["full"]  # type: ignore[index]
    agent_probability = probabilities["agents_only"]  # type: ignore[index]
    obstacle_probability = probabilities["obstacles_only"]  # type: ignore[index]
    any_label = labels["full"] >= 0.5  # type: ignore[index]
    agent_label = labels["agents_only"] >= 0.5  # type: ignore[index]
    obstacle_label = labels["obstacles_only"] >= 0.5  # type: ignore[index]

    unsafe = full_probability >= policy_thresholds["full"]
    private_agent = (
        unsafe
        & (agent_probability >= policy_thresholds["agents_only"])
    )
    permanent_obstacle = (
        unsafe
        & (obstacle_probability >= policy_thresholds["obstacles_only"])
    )
    ambiguous = unsafe & ~private_agent & ~permanent_obstacle

    safety_metrics = _metrics_from_predictions(
        full_probability,
        any_label,
        unsafe,
    )
    safety_metrics.update(
        {
            "threshold": policy_thresholds["full"],
            "decision_rule": "full_probability >= full_threshold",
        }
    )
    # The minimum is a ranking diagnostic only; binary decisions still use
    # the explicit, independently calibrated conjunction shown in the rule.
    permanent_metrics = _metrics_from_predictions(
        np.minimum(full_probability, obstacle_probability),
        obstacle_label,
        permanent_obstacle,
    )
    permanent_metrics.update(
        {
            "thresholds": {
                "full": policy_thresholds["full"],
                "obstacles_only": policy_thresholds["obstacles_only"],
            },
            "decision_rule": (
                "unsafe AND obstacles_only_probability >= "
                "obstacles_only_threshold"
            ),
            "ranking_score": "minimum(full_probability, obstacle_probability)",
        }
    )
    private_metrics = _metrics_from_predictions(
        np.minimum(full_probability, agent_probability),
        agent_label,
        private_agent,
    )
    private_metrics.update(
        {
            "thresholds": {
                "full": policy_thresholds["full"],
                "agents_only": policy_thresholds["agents_only"],
            },
            "decision_rule": (
                "unsafe AND agents_only_probability >= agents_only_threshold"
            ),
            "ranking_score": "minimum(full_probability, agent_probability)",
        }
    )

    categories = ("safe", "agent_only", "obstacle_only", "mixed", "ambiguous")
    true_category = np.full(any_label.size, "safe", dtype="<U13")
    true_category[agent_label & ~obstacle_label] = "agent_only"
    true_category[obstacle_label & ~agent_label] = "obstacle_only"
    true_category[agent_label & obstacle_label] = "mixed"
    predicted_category = np.full(any_label.size, "safe", dtype="<U13")
    predicted_category[private_agent & ~permanent_obstacle] = "agent_only"
    predicted_category[permanent_obstacle & ~private_agent] = "obstacle_only"
    predicted_category[private_agent & permanent_obstacle] = "mixed"
    predicted_category[ambiguous] = "ambiguous"

    true_counts = {
        category: int((true_category == category).sum())
        for category in categories
    }
    predicted_counts = {
        category: int((predicted_category == category).sum())
        for category in categories
    }
    confusion = {
        true_name: {
            predicted_name: int(
                (
                    (true_category == true_name)
                    & (predicted_category == predicted_name)
                ).sum()
            )
            for predicted_name in categories
        }
        for true_name in categories
    }
    exact = true_category == predicted_category
    true_unsafe = true_category != "safe"
    exact_unsafe = exact & true_unsafe
    cause_report = {
        "categories": list(categories),
        "true_counts": true_counts,
        "predicted_counts": predicted_counts,
        "confusion_matrix": confusion,
        "exact_match_count": int(exact.sum()),
        "exact_match_rate": (
            float(exact.mean()) if exact.size else 0.0
        ),
        "true_unsafe_count": int(true_unsafe.sum()),
        "true_unsafe_exact_match_count": int(exact_unsafe.sum()),
        "true_unsafe_exact_match_rate": (
            float(exact_unsafe.sum()) / max(int(true_unsafe.sum()), 1)
        ),
        "ambiguous_count": int(ambiguous.sum()),
        "ambiguous_on_true_unsafe_count": int(
            (ambiguous & true_unsafe).sum()
        ),
        "ambiguous_on_true_safe_count": int(
            (ambiguous & ~true_unsafe).sum()
        ),
        "true_mixed_count": int((true_category == "mixed").sum()),
        "predicted_mixed_count": int(
            (predicted_category == "mixed").sum()
        ),
        "correct_mixed_count": int(
            (
                (true_category == "mixed")
                & (predicted_category == "mixed")
            ).sum()
        ),
    }

    aligned_case_codes = aligned["case_codes"]
    per_case: Dict[str, object] = {}
    for case, code in CASE_CODE.items():
        selected = aligned_case_codes == code
        case_safety = _metrics_from_predictions(
            full_probability[selected],
            any_label[selected],
            unsafe[selected],
        )
        case_permanent = _metrics_from_predictions(
            np.minimum(
                full_probability[selected],
                obstacle_probability[selected],
            ),
            obstacle_label[selected],
            permanent_obstacle[selected],
        )
        per_case[case] = {
            "mover_rows": int(selected.sum()),
            "safety_gate": case_safety,
            "permanent_obstacle": case_permanent,
        }

    aligned_split_codes = aligned["split_codes"]
    aligned_scenario_indices = aligned["scenario_indices"]
    joint_probabilities: List[float] = []
    joint_labels: List[bool] = []
    joint_predictions: List[bool] = []
    joint_case_codes: List[int] = []
    seen_scene_keys = set()
    for row_index in range(any_label.size):
        scene_key = (
            int(aligned_split_codes[row_index]),
            int(aligned_scenario_indices[row_index]),
        )
        if scene_key in seen_scene_keys:
            continue
        seen_scene_keys.add(scene_key)
        selected = (
            (aligned_split_codes == scene_key[0])
            & (aligned_scenario_indices == scene_key[1])
        )
        scene_cases = np.unique(aligned_case_codes[selected])
        if scene_cases.size != 1:
            raise ValueError(
                "Aligned scenario rows disagree on case code for "
                f"split={scene_key[0]}, scenario={scene_key[1]}"
            )
        joint_probabilities.append(float(full_probability[selected].max()))
        joint_labels.append(bool(any_label[selected].any()))
        joint_predictions.append(bool(unsafe[selected].any()))
        joint_case_codes.append(int(scene_cases[0]))
    joint_probability_array = np.asarray(
        joint_probabilities,
        dtype=np.float64,
    )
    joint_label_array = np.asarray(joint_labels, dtype=bool)
    joint_prediction_array = np.asarray(joint_predictions, dtype=bool)
    joint_case_array = np.asarray(joint_case_codes, dtype=np.int64)
    joint_action = _metrics_from_predictions(
        joint_probability_array,
        joint_label_array,
        joint_prediction_array,
    )
    joint_action.update(
        {
            "threshold": policy_thresholds["full"],
            "decision_rule": (
                "joint proposal is unsafe iff any mover satisfies "
                "full_probability >= full_threshold"
            ),
            "probability_score": "maximum mover full_probability",
        }
    )
    joint_by_case: Dict[str, object] = {}
    for case, code in CASE_CODE.items():
        selected = joint_case_array == code
        joint_by_case[case] = _metrics_from_predictions(
            joint_probability_array[selected],
            joint_label_array[selected],
            joint_prediction_array[selected],
        )
    joint_action["by_case"] = joint_by_case

    return {
        "contract": "full_gate_then_counterfactual_cause_attribution_v1",
        "thresholds": policy_thresholds,
        "aligned_mover_rows": int(any_label.size),
        "aligned_scenarios": int(aligned["scenario_count"]),
        "alignment_key": "split_code, scenario_index, mover_ordinal",
        "safety_gate": safety_metrics,
        "permanent_obstacle": permanent_metrics,
        "private_agent": private_metrics,
        "cause_classification": cause_report,
        "by_case": per_case,
        "joint_action_safety_gate": joint_action,
    }


def evaluate_predictions(
    bundle: PredictionBundle,
    thresholds: float | Mapping[str, float],
) -> Dict[str, object]:
    threshold_values = _threshold_vector(bundle.mode_codes, thresholds)
    predicted = bundle.probabilities >= threshold_values
    result: Dict[str, object] = _metrics_from_predictions(
        bundle.probabilities, bundle.labels, predicted
    )
    result["loss"] = bundle.loss
    result["graphs"] = bundle.graph_count
    result["thresholds"] = (
        float(thresholds)
        if isinstance(thresholds, (float, int))
        else {key: float(value) for key, value in thresholds.items()}
    )

    by_mode: Dict[str, object] = {}
    for mode, code in MODE_CODE.items():
        selected = bundle.mode_codes == code
        mode_threshold = (
            float(thresholds)
            if isinstance(thresholds, (float, int))
            else float(thresholds[mode])
        )
        by_mode[mode] = binary_metrics(
            bundle.probabilities[selected],
            bundle.labels[selected],
            mode_threshold,
        )
    result["by_mode"] = by_mode

    by_case: Dict[str, object] = {}
    for case, code in CASE_CODE.items():
        selected = bundle.case_codes == code
        by_case[case] = _metrics_from_predictions(
            bundle.probabilities[selected],
            bundle.labels[selected],
            predicted[selected],
        )
    result["by_case"] = by_case

    by_case_and_mode: Dict[str, object] = {}
    for case, case_code in CASE_CODE.items():
        case_result: Dict[str, object] = {}
        for mode, mode_code in MODE_CODE.items():
            selected = (
                (bundle.case_codes == case_code)
                & (bundle.mode_codes == mode_code)
            )
            mode_threshold = (
                float(thresholds)
                if isinstance(thresholds, (float, int))
                else float(thresholds[mode])
            )
            case_result[mode] = binary_metrics(
                bundle.probabilities[selected],
                bundle.labels[selected],
                mode_threshold,
            )
        by_case_and_mode[case] = case_result
    result["by_case_and_mode"] = by_case_and_mode
    result["deployed_policy"] = deployed_policy_metrics(bundle, thresholds)
    return result


def evaluate_dataset(
    model: torch.nn.Module,
    graphs: Sequence[Data] | torch.utils.data.Dataset,
    device: torch.device,
    thresholds: float | Mapping[str, float],
    *,
    batch_size: int = 64,
) -> Dict[str, object]:
    return evaluate_predictions(
        collect_predictions(
            model,
            graphs,
            device,
            batch_size=batch_size,
        ),
        thresholds,
    )


def _dense_thresholds() -> np.ndarray:
    return np.linspace(0.001, 0.999, 999, dtype=np.float64)


def _select_high_recall_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    minimum_recall: float,
    candidates: np.ndarray,
) -> Tuple[float, Dict[str, object]]:
    scored = [
        (
            float(threshold),
            _selection_metrics(probabilities, labels, float(threshold)),
        )
        for threshold in candidates
    ]
    feasible = [
        item for item in scored if float(item[1]["recall"]) >= minimum_recall
    ]
    pool = feasible or scored
    threshold, _ = max(
        pool,
        key=lambda item: (
            float(item[1]["f2"]) if feasible else float(item[1]["recall"]),
            float(item[1]["precision"]),
            float(item[0]),
        ),
    )
    return threshold, {
        **binary_metrics(probabilities, labels, threshold),
        "constraint": f"recall >= {minimum_recall:.6f}",
        "constraint_satisfied": bool(feasible),
        "selection": (
            "maximum_f2_then_precision_under_recall_floor"
            if feasible
            else "fallback_maximum_recall_then_precision"
        ),
    }


def _select_obstacle_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    minimum_precision: float,
    minimum_recall: float,
    candidates: np.ndarray,
) -> Tuple[float, Dict[str, object]]:
    scored = [
        (
            float(threshold),
            _selection_metrics(probabilities, labels, float(threshold)),
        )
        for threshold in candidates
    ]
    feasible = [
        item
        for item in scored
        if float(item[1]["precision"]) >= minimum_precision
        and float(item[1]["recall"]) >= minimum_recall
    ]
    pool = feasible or scored
    threshold, _ = max(
        pool,
        key=lambda item: (
            float(item[1]["recall"]) if feasible else float(item[1]["precision"]),
            float(item[1]["precision"]) if feasible else float(item[1]["recall"]),
            float(item[1]["f1"]),
            float(item[0]),
        ),
    )
    return threshold, {
        **binary_metrics(probabilities, labels, threshold),
        "constraint": (
            f"precision >= {minimum_precision:.6f} and "
            f"recall >= {minimum_recall:.6f}"
        ),
        "constraint_satisfied": bool(feasible),
        "selection": (
            "maximum_recall_then_precision_under_permanent_block_guards"
            if feasible
            else "fallback_maximum_precision_then_recall"
        ),
    }


def calibrate_thresholds_from_predictions(
    bundle: PredictionBundle,
    *,
    full_minimum_recall: float = 0.999,
    agent_minimum_recall: float = 0.995,
    obstacle_minimum_precision: float = 0.995,
    obstacle_minimum_recall: float = 0.980,
    candidates: np.ndarray | None = None,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Select three thresholds only from a declared calibration partition."""

    calibration_code = SPLIT_CODE["calibration"]
    observed_splits = set(int(value) for value in np.unique(bundle.split_codes))
    if observed_splits != {calibration_code}:
        raise ValueError(
            "Threshold selection is restricted to the calibration split; "
            f"observed split codes {sorted(observed_splits)}"
        )
    candidates = _dense_thresholds() if candidates is None else np.asarray(
        candidates, dtype=np.float64
    )
    if (
        candidates.ndim != 1
        or candidates.size == 0
        or bool(np.any(candidates <= 0.0))
        or bool(np.any(candidates >= 1.0))
    ):
        raise ValueError("Candidate thresholds must be a non-empty 1D array in (0, 1)")

    thresholds: Dict[str, float] = {}
    reports: Dict[str, object] = {}
    for mode in MESSAGE_MODES:
        selected = bundle.mode_codes == MODE_CODE[mode]
        probabilities = bundle.probabilities[selected]
        labels = bundle.labels[selected]
        if probabilities.size == 0:
            raise ValueError(f"Calibration data has no {mode!r} view")
        if not bool((labels >= 0.5).any()) or not bool((labels < 0.5).any()):
            raise ValueError(
                f"Calibration mode {mode!r} needs both positive and negative labels"
            )
        if mode == "obstacles_only":
            threshold, report = _select_obstacle_threshold(
                probabilities,
                labels,
                minimum_precision=obstacle_minimum_precision,
                minimum_recall=obstacle_minimum_recall,
                candidates=candidates,
            )
        else:
            recall_floor = (
                full_minimum_recall
                if mode == "full"
                else agent_minimum_recall
            )
            threshold, report = _select_high_recall_threshold(
                probabilities,
                labels,
                minimum_recall=recall_floor,
                candidates=candidates,
            )
        thresholds[mode] = threshold
        reports[mode] = report

    report: Dict[str, object] = {
        "partition": "calibration",
        "split_code": calibration_code,
        "candidate_count": int(candidates.size),
        "candidate_min": float(candidates.min()),
        "candidate_max": float(candidates.max()),
        "thresholds": thresholds,
        "policies": {
            "full": "high_recall_safety_gate",
            "agents_only": "high_recall_temporary_personal_block_attribution",
            "obstacles_only": "high_precision_permanent_shared_block_attribution",
        },
        "by_mode": reports,
        "calibration_nodes": int(bundle.labels.size),
        "calibration_graphs": bundle.graph_count,
        "deployed_policy": deployed_policy_metrics(bundle, thresholds),
    }
    return thresholds, report


def calibrate_thresholds(
    model: torch.nn.Module,
    calibration_graphs: Sequence[Data] | torch.utils.data.Dataset,
    device: torch.device,
    *,
    batch_size: int = 64,
    full_minimum_recall: float = 0.999,
    agent_minimum_recall: float = 0.995,
    obstacle_minimum_precision: float = 0.995,
    obstacle_minimum_recall: float = 0.980,
    candidates: np.ndarray | None = None,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    bundle = collect_predictions(
        model,
        calibration_graphs,
        device,
        batch_size=batch_size,
    )
    return calibrate_thresholds_from_predictions(
        bundle,
        full_minimum_recall=full_minimum_recall,
        agent_minimum_recall=agent_minimum_recall,
        obstacle_minimum_precision=obstacle_minimum_precision,
        obstacle_minimum_recall=obstacle_minimum_recall,
        candidates=candidates,
    )


__all__ = [
    "PredictionBundle",
    "average_precision",
    "binary_metrics",
    "calibrate_thresholds",
    "calibrate_thresholds_from_predictions",
    "collect_predictions",
    "deployed_policy_metrics",
    "evaluate_dataset",
    "evaluate_predictions",
    "expected_calibration_error",
]
