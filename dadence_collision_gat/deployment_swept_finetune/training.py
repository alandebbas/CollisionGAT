"""Deterministic fine-tuning, calibration, and checkpoint provenance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional

from ..collision_gnn.model import (
    MultiHeadPairwiseAttentionGAT,
    count_trainable_parameters,
)
from .contracts import (
    CANONICAL_ARCHITECTURE,
    CANONICAL_PARAMETER_COUNT,
    DATASET_CONTRACT_ID,
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    SOURCE_GRAPH_CONTRACT_IDS,
    VIEWS,
)
from .data import DatasetBundle, DatasetConfig, build_dataset
from .graph import GraphSample, collate_graphs


@dataclass(frozen=True)
class FineTuneConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 5.0e-5
    weight_decay: float = 1.0e-5
    gradient_clip: float = 5.0
    training_seed: int = 20_260_804
    num_threads: int = 4
    device: str = "cpu"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _translate_source_state(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    translated: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("message_mlps."):
            key = "pair_message_mlps." + key.removeprefix("message_mlps.")
        elif key.startswith("attention_mlps."):
            key = "pair_attention_mlps." + key.removeprefix("attention_mlps.")
        translated[key] = value
    return translated


def load_source_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[MultiHeadPairwiseAttentionGAT, dict[str, object]]:
    resolved = path.expanduser().resolve(strict=True)
    payload = torch.load(resolved, map_location=device, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("source checkpoint must contain a mapping")
    expected = {
        "model_contract_id": MODEL_CONTRACT_ID,
        "geometry_contract_id": GEOMETRY_CONTRACT_ID,
        "feature_names": list(FEATURE_NAMES),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"source checkpoint {key} mismatch: expected {value!r}, "
                f"got {payload.get(key)!r}"
            )
    if payload.get("graph_contract_id") not in SOURCE_GRAPH_CONTRACT_IDS:
        raise ValueError(
            "source checkpoint graph_contract_id mismatch: expected one of "
            f"{SOURCE_GRAPH_CONTRACT_IDS!r}, got "
            f"{payload.get('graph_contract_id')!r}"
        )
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("source checkpoint architecture is missing")
    for key, expected_value in CANONICAL_ARCHITECTURE.items():
        if architecture.get(key) != expected_value:
            raise ValueError(
                f"source architecture {key} must be {expected_value!r}"
            )
    model = MultiHeadPairwiseAttentionGAT(
        input_dim=7,
        hidden_dim=64,
        num_heads=4,
        dropout=0.10,
    ).to(device)
    raw_state = payload.get("state_dict")
    if not isinstance(raw_state, Mapping):
        raise ValueError("source checkpoint state_dict is missing")
    model.load_state_dict(_translate_source_state(raw_state), strict=True)
    if count_trainable_parameters(model) != CANONICAL_PARAMETER_COUNT:
        raise RuntimeError("source architecture parameter count drift")
    return model, dict(payload)


def _batches(
    graphs: Sequence[GraphSample],
    batch_size: int,
    seed: int | None,
):
    indices = list(range(len(graphs)))
    if seed is not None:
        random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [graphs[index] for index in indices[start : start + batch_size]]


def _positive_weights(graphs: Sequence[GraphSample]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for view in VIEWS:
        labels = torch.cat(
            [graph.labels[view][graph.receiver_mask] for graph in graphs]
        )
        positives = float(labels.sum())
        negatives = float(labels.numel() - positives)
        if positives <= 0.0:
            raise ValueError(f"training split has no positive {view} labels")
        # Avoid a tiny obstacle class dominating all other supervision.
        weights[view] = min(25.0, max(1.0, negatives / positives))
    return weights


def _train_epoch(
    model: MultiHeadPairwiseAttentionGAT,
    graphs: Sequence[GraphSample],
    optimizer: torch.optim.Optimizer,
    config: FineTuneConfig,
    device: torch.device,
    positive_weights: Mapping[str, float],
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_receivers = 0
    for samples in _batches(
        graphs,
        config.batch_size,
        config.training_seed + epoch,
    ):
        batch = collate_graphs(samples).to(device)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for view in VIEWS:
            logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
            labels = batch.labels[view][batch.receiver_mask]
            losses.append(
                functional.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                    pos_weight=torch.tensor(
                        positive_weights[view], dtype=logits.dtype, device=device
                    ),
                )
            )
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        receivers = int(batch.receiver_mask.sum())
        total_loss += float(loss.detach()) * receivers
        total_receivers += receivers
    return total_loss / max(total_receivers, 1)


@torch.no_grad()
def collect_outputs(
    model: MultiHeadPairwiseAttentionGAT,
    graphs: Sequence[GraphSample],
    batch_size: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    model.eval()
    probabilities: dict[str, list[torch.Tensor]] = {view: [] for view in VIEWS}
    labels: dict[str, list[torch.Tensor]] = {view: [] for view in VIEWS}
    for samples in _batches(graphs, batch_size, None):
        batch = collate_graphs(samples).to(device)
        for view in VIEWS:
            logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
            probabilities[view].append(torch.sigmoid(logits).cpu())
            labels[view].append(batch.labels[view][batch.receiver_mask].cpu())
    return {
        view: (torch.cat(probabilities[view]), torch.cat(labels[view]))
        for view in VIEWS
    }


def _metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> dict[str, float | int]:
    predicted = probabilities >= float(threshold)
    truth = labels.bool()
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    tn = int((~predicted & ~truth).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    beta2 = 4.0
    f2 = (
        (1.0 + beta2) * precision * recall / (beta2 * precision + recall)
        if beta2 * precision + recall
        else 0.0
    )
    loss = functional.binary_cross_entropy(
        probabilities.clamp(1.0e-7, 1.0 - 1.0e-7), labels
    )
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "loss": float(loss),
        "positives": int(truth.sum()),
        "nodes": int(truth.numel()),
    }


def zero_false_negative_threshold(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, dict[str, float | int | str]]:
    """Choose the highest inclusive threshold that recalls every positive."""

    positive_scores = probabilities[labels.bool()]
    if positive_scores.numel() == 0:
        raise ValueError("calibration split has no positive examples")
    threshold = float(positive_scores.min())
    report: dict[str, float | int | str] = {
        **_metrics(probabilities, labels, threshold),
        "policy": "highest_empirical_threshold_with_zero_false_negatives",
    }
    if int(report["fn"]) != 0:
        raise AssertionError("inclusive calibration threshold produced a false negative")
    return threshold, report


def bounded_false_negative_threshold(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_false_negatives: int,
) -> tuple[float, dict[str, float | int | str]]:
    """Choose an inclusive threshold with a deterministic FN allowance.

    The threshold is the ``max_false_negatives``-indexed positive score after
    sorting in ascending order.  Since predictions use ``score >= threshold``,
    this is the highest observed positive-score threshold that leaves at most
    the requested number of calibration positives below it.  Equal scores are
    handled conservatively and can therefore produce fewer false negatives
    than the allowance.
    """

    allowance = int(max_false_negatives)
    if allowance < 0:
        raise ValueError("max_false_negatives must be nonnegative")
    positive_scores = probabilities[labels.bool()].sort().values
    positives = int(positive_scores.numel())
    if positives == 0:
        raise ValueError("calibration split has no positive examples")
    if allowance >= positives:
        raise ValueError(
            "max_false_negatives must be smaller than the positive count"
        )
    threshold = float(positive_scores[allowance])
    report: dict[str, float | int | str] = {
        **_metrics(probabilities, labels, threshold),
        "max_false_negatives": allowance,
        "policy": (
            "highest_empirical_positive_score_threshold_with_at_most_"
            f"{allowance}_false_negatives"
        ),
    }
    if int(report["fn"]) > allowance:
        raise AssertionError("inclusive calibration threshold exceeded FN allowance")
    return threshold, report


def f2_optimal_threshold(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, dict[str, float | int | str]]:
    """Choose the calibration-only empirical threshold with maximum F2.

    Every distinct observed score is evaluated.  Ties are resolved by recall,
    then precision, then the higher threshold, in that order.  This fixed
    policy keeps the result deterministic and retains the safety emphasis of
    F2 without consulting controller outcomes.
    """

    if int(labels.bool().sum()) == 0:
        raise ValueError("calibration split has no positive examples")
    candidates = torch.unique(probabilities.detach().cpu()).sort().values
    best_threshold: float | None = None
    best_report: dict[str, float | int] | None = None
    best_key: tuple[float, float, float, float] | None = None
    for candidate in candidates.tolist():
        threshold = float(candidate)
        report = _metrics(probabilities, labels, threshold)
        key = (
            float(report["f2"]),
            float(report["recall"]),
            float(report["precision"]),
            threshold,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_report = report
    if best_threshold is None or best_report is None:
        raise AssertionError("calibration threshold candidate set is empty")
    return best_threshold, {
        **best_report,
        "beta": 2,
        "candidate_thresholds_evaluated": int(candidates.numel()),
        "policy": (
            "maximum_empirical_calibration_f2_then_recall_then_precision_"
            "then_higher_threshold"
        ),
    }


def _validation_report(
    model: MultiHeadPairwiseAttentionGAT,
    graphs: Sequence[GraphSample],
    config: FineTuneConfig,
    device: torch.device,
) -> tuple[dict[str, object], tuple[float, ...]]:
    outputs = collect_outputs(model, graphs, config.batch_size, device)
    report: dict[str, object] = {}
    rows = []
    for view in VIEWS:
        probabilities, labels = outputs[view]
        threshold, metrics = zero_false_negative_threshold(probabilities, labels)
        report[view] = metrics
        rows.append(metrics)
    minimum_f2 = min(float(row["f2"]) for row in rows)
    mean_f2 = sum(float(row["f2"]) for row in rows) / len(rows)
    minimum_precision = min(float(row["precision"]) for row in rows)
    mean_loss = sum(float(row["loss"]) for row in rows) / len(rows)
    report["selection"] = {
        "minimum_f2": minimum_f2,
        "mean_f2": mean_f2,
        "minimum_precision": minimum_precision,
        "mean_loss": mean_loss,
    }
    return report, (minimum_f2, mean_f2, minimum_precision, -mean_loss)


def _checkpoint_payload(
    model: MultiHeadPairwiseAttentionGAT,
    thresholds: Mapping[str, float],
    metadata: Mapping[str, object],
) -> dict[str, object]:
    if set(thresholds) != set(VIEWS):
        raise ValueError("all three view thresholds are required")
    if any(not math.isfinite(float(value)) for value in thresholds.values()):
        raise ValueError("thresholds must be finite")
    return {
        "model_contract_id": MODEL_CONTRACT_ID,
        "graph_contract_id": GRAPH_CONTRACT_ID,
        "geometry_contract_id": GEOMETRY_CONTRACT_ID,
        "feature_names": list(FEATURE_NAMES),
        "architecture": {
            **CANONICAL_ARCHITECTURE,
            "feature_names": list(FEATURE_NAMES),
            "head_aggregation": "concatenation",
            "engineered_relative_features": False,
        },
        "state_dict": model.state_dict(),
        "thresholds": {key: float(value) for key, value in thresholds.items()},
        "metadata": dict(metadata),
    }


def _save_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def evaluate(
    model: MultiHeadPairwiseAttentionGAT,
    graphs: Sequence[GraphSample],
    thresholds: Mapping[str, float],
    config: FineTuneConfig,
    device: torch.device,
) -> dict[str, object]:
    outputs = collect_outputs(model, graphs, config.batch_size, device)
    return {
        view: _metrics(*outputs[view], float(thresholds[view])) for view in VIEWS
    }


def run_finetune(
    output_directory: Path,
    source_checkpoint: Path,
    dataset_config: DatasetConfig = DatasetConfig(),
    fine_tune_config: FineTuneConfig = FineTuneConfig(),
) -> dict[str, object]:
    """Fine-tune, calibrate once, lock a checkpoint, then open the test split."""

    output = output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.set_num_threads(fine_tune_config.num_threads)
    torch.manual_seed(fine_tune_config.training_seed)
    np.random.seed(fine_tune_config.training_seed)
    random.seed(fine_tune_config.training_seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(fine_tune_config.device)

    source = source_checkpoint.expanduser().resolve(strict=True)
    source_sha256 = sha256_file(source)
    model, source_payload = load_source_checkpoint(source, device)
    dataset = build_dataset(dataset_config, progress=True)
    _write_json(output / "dataset_manifest.json", dataset.manifest)

    positive_weights = _positive_weights(dataset.graphs["train"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=fine_tune_config.learning_rate,
        weight_decay=fine_tune_config.weight_decay,
    )
    # The unchanged source weights are a real epoch-zero candidate.  They are
    # scored on the same target-contract validation graphs as every trained
    # epoch, even when the source checkpoint itself records an older graph
    # contract.  This prevents fine-tuning from being selected merely because
    # at least one optimizer step was taken.
    source_validation, best_key = _validation_report(
        model,
        dataset.graphs["validation"],
        fine_tune_config,
        device,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: list[dict[str, object]] = [
        {
            "epoch": 0,
            "role": "unchanged_source_weights_baseline",
            "validation_graph_contract_id": GRAPH_CONTRACT_ID,
            "source_checkpoint_graph_contract_id": source_payload[
                "graph_contract_id"
            ],
            "validation": source_validation,
            "selection_key": list(best_key),
        }
    ]
    for epoch in range(1, fine_tune_config.epochs + 1):
        train_loss = _train_epoch(
            model,
            dataset.graphs["train"],
            optimizer,
            fine_tune_config,
            device,
            positive_weights,
            epoch,
        )
        validation, selection_key = _validation_report(
            model,
            dataset.graphs["validation"],
            fine_tune_config,
            device,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation": validation,
                "selection_key": list(selection_key),
            }
        )
        if selection_key > best_key:
            best_key = selection_key
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    _write_json(
        output / "fine_tuning_history.json",
        {
            "fine_tune_config": asdict(fine_tune_config),
            "positive_weights": positive_weights,
            "epoch_selection_policy": {
                "candidate_epochs": "unchanged_source_epoch_0_and_trained_epochs",
                "selection_split": "validation",
                "selection_graph_contract_id": GRAPH_CONTRACT_ID,
                "source_checkpoint_graph_contract_id": source_payload[
                    "graph_contract_id"
                ],
                "source_weights_evaluated_on_target_graph_contract": True,
                "calibration_split_used_for_epoch_selection": False,
                "test_split_used_for_epoch_selection": False,
            },
            "selected_epoch": best_epoch,
            "selected_key": list(best_key),
            "epochs": history,
        },
    )

    calibration_outputs = collect_outputs(
        model,
        dataset.graphs["calibration"],
        fine_tune_config.batch_size,
        device,
    )
    thresholds: dict[str, float] = {}
    calibration_report: dict[str, object] = {}
    for view in VIEWS:
        threshold, report = zero_false_negative_threshold(
            *calibration_outputs[view]
        )
        thresholds[view] = threshold
        calibration_report[view] = report
    _write_json(
        output / "calibration.json",
        {
            "policy": "calibration_split_only_zero_false_negative_threshold",
            "thresholds": thresholds,
            "views": calibration_report,
        },
    )

    checkpoint = output / "deployment_swept_raw7_mh4.pt"
    payload = _checkpoint_payload(
        model,
        thresholds,
        metadata={
            "training_lineage": "deployment_matched_finetune_v5",
            "dataset_contract_id": DATASET_CONTRACT_ID,
            "dataset_manifest": "dataset_manifest.json",
            "dataset_manifest_sha256": dataset.manifest["manifest_sha256"],
            "source_checkpoint_path_recorded_for_provenance_only": str(source),
            "source_checkpoint_sha256": source_sha256,
            "source_model_contract_id": source_payload["model_contract_id"],
            "source_graph_contract_id": source_payload["graph_contract_id"],
            "source_geometry_contract_id": source_payload[
                "geometry_contract_id"
            ],
            "dataset_config": {
                **asdict(dataset_config),
                "fractions": asdict(dataset_config.fractions),
            },
            "fine_tune_config": asdict(fine_tune_config),
            "epoch_selection_policy": {
                "candidate_epochs": "unchanged_source_epoch_0_and_trained_epochs",
                "selection_split": "validation",
                "selection_graph_contract_id": GRAPH_CONTRACT_ID,
                "source_checkpoint_graph_contract_id": source_payload[
                    "graph_contract_id"
                ],
                "source_weights_evaluated_on_target_graph_contract": True,
                "calibration_split_used_for_epoch_selection": False,
                "test_split_used_for_epoch_selection": False,
            },
            "selected_epoch": best_epoch,
            "test_split_used_for_training_selection": False,
            "test_split_used_for_threshold_selection": False,
            "evaluation_benchmark_coordinates_or_maps_used": False,
            "development_diagnostics_informed_generator": True,
        },
    )
    _save_checkpoint(checkpoint, payload)

    # The test split remains untouched until both weights and thresholds exist
    # in the immutable checkpoint payload above.
    sealed_test = evaluate(
        model,
        dataset.graphs["test"],
        thresholds,
        fine_tune_config,
        device,
    )
    _write_json(
        output / "sealed_test_metrics.json",
        {
            "checkpoint_sha256": sha256_file(checkpoint),
            "thresholds": thresholds,
            "metrics": sealed_test,
        },
    )
    summary = {
        "status": "complete",
        "output_directory": str(output),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "source_checkpoint_sha256": source_sha256,
        "parameter_count": count_trainable_parameters(model),
        "selected_epoch": best_epoch,
        "source_baseline_included_in_epoch_selection": True,
        "selection_graph_contract_id": GRAPH_CONTRACT_ID,
        "source_checkpoint_graph_contract_id": source_payload[
            "graph_contract_id"
        ],
        "thresholds": thresholds,
        "sealed_test": sealed_test,
        "runtime_seconds": time.perf_counter() - started,
    }
    _write_json(output / "run_summary.json", summary)
    return summary


__all__ = [
    "bounded_false_negative_threshold",
    "FineTuneConfig",
    "collect_outputs",
    "evaluate",
    "f2_optimal_threshold",
    "load_source_checkpoint",
    "run_finetune",
    "sha256_file",
    "zero_false_negative_threshold",
]
