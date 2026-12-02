"""Large-world fine-tuning, calibration, and sealed evaluation.

The primary model remains the project's dense four-head raw-five GAT.  Exact
discrete geometry is used only to create labels and offline metrics; it is
never consulted by runtime inference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from torch_geometric.data import Batch

from discrete_dstar_gat_raw5.checkpoint import load_raw5_checkpoint
from discrete_dstar_gat_raw5.metrics import average_precision, binary_metrics
from discrete_dstar_gat_raw5.model import count_trainable_parameters

from .config import (
    BEST_CHECKPOINT,
    COORDINATE_FRAME,
    COORDINATE_SCALE,
    COORDINATE_SCALING,
    DEFAULT_SEED,
    GRAPH_CONTRACT,
    MESSAGE_MODES,
    OOD_INTERMEDIATE_SIZES,
    SAFETY_GATE_POLICY,
    SOURCE_CHECKPOINT,
    TRAINING_REPORT,
    TRAIN_SIZES,
    ensure_artifact_dirs,
)
from .dataset import (
    CASE_KINDS,
    DATASET_SCHEMA_VERSION,
    LargeWorldScenario,
    build_largeworld_scenario_graph,
    generate_largeworld_scenario,
    scenario_fingerprint,
)
from .model import ScaledDenseRaw5GAT, reparameterize_for_scaled_inputs


EPS = 1e-12

# The offline collision corpus is not the same distribution as proposals
# produced repeatedly by D* in a large quadtree world.  A zero-false-negative
# calibration anchor is therefore shifted by a fixed amount in log-odds
# space.  Subtracting 3 means the deployed collision-odds threshold is
# exp(3) ~= 20 times more conservative than the fitted anchor.  This policy
# was fixed after the first large-world engineering regression exposed
# threshold false negatives; it is validated on a new acceptance partition.
CALIBRATION_LOGIT_SAFETY_MARGIN = 3.0


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float
    full_positive_weight: float = 3.0
    agent_positive_weight: float = 3.0
    obstacle_positive_weight: float = 8.0
    focus_weight: float = 2.0
    weight_decay: float = 0.0

    def positive_weight(self, mode: str) -> float:
        return {
            "full": self.full_positive_weight,
            "agents_only": self.agent_positive_weight,
            "obstacles_only": self.obstacle_positive_weight,
        }[mode]


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    tuning_scenarios: int
    tuning_validation_scenarios: int
    tuning_epochs: int
    final_train_scenarios: int
    final_validation_scenarios: int
    calibration_scenarios: int
    acceptance_scenarios: int
    test_scenarios: int
    ood_scenarios: int
    final_epochs: int
    patience: int
    batch_size: int


PROFILES = {
    "smoke": TrainingProfile(
        name="smoke",
        tuning_scenarios=96,
        tuning_validation_scenarios=84,
        tuning_epochs=1,
        final_train_scenarios=320,
        final_validation_scenarios=126,
        calibration_scenarios=210,
        acceptance_scenarios=210,
        test_scenarios=210,
        ood_scenarios=105,
        final_epochs=4,
        patience=2,
        batch_size=8,
    ),
    "standard": TrainingProfile(
        name="standard",
        tuning_scenarios=252,
        tuning_validation_scenarios=126,
        tuning_epochs=2,
        final_train_scenarios=2_100,
        final_validation_scenarios=420,
        calibration_scenarios=840,
        acceptance_scenarios=840,
        test_scenarios=840,
        ood_scenarios=420,
        final_epochs=12,
        patience=4,
        batch_size=8,
    ),
    "thorough": TrainingProfile(
        name="thorough",
        tuning_scenarios=420,
        tuning_validation_scenarios=210,
        tuning_epochs=3,
        final_train_scenarios=3_200,
        final_validation_scenarios=630,
        calibration_scenarios=1_050,
        acceptance_scenarios=1_050,
        test_scenarios=1_050,
        ood_scenarios=525,
        final_epochs=20,
        patience=6,
        batch_size=8,
    ),
}


DEFAULT_TRIALS = (
    OptimizerConfig(learning_rate=3e-4),
    OptimizerConfig(learning_rate=1e-4),
    OptimizerConfig(
        learning_rate=3e-4,
        obstacle_positive_weight=12.0,
    ),
)


CALIBRATION_FLOORS = {
    "full": {"recall": 0.999, "precision": 0.90},
    "agents_only": {"recall": 0.990, "precision": 0.0},
    "obstacles_only": {"recall": 0.980, "precision": 0.990},
}


ACCEPTANCE_FLOORS = {
    "safety_gate": {
        "recall": 0.990,
        "precision": 0.900,
        "specificity": 0.900,
        "pr_auc": 0.950,
    },
    "private_agent": {"recall": 0.980},
    "permanent_obstacle": {"recall": 0.950, "precision": 0.980},
}


@dataclass(frozen=True)
class ModePredictions:
    probabilities: np.ndarray
    labels: np.ndarray
    sizes: np.ndarray
    obstacle_counts: np.ndarray
    regimes: tuple[str, ...]
    cases: tuple[str, ...]
    scenario_ids: np.ndarray
    loss: float


PredictionMap = dict[str, ModePredictions]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _warm_model(
    source_checkpoint: Path,
    device: torch.device,
) -> tuple[ScaledDenseRaw5GAT, Mapping[str, object]]:
    source_model, source_payload = load_raw5_checkpoint(
        Path(source_checkpoint),
        device,
    )
    model = reparameterize_for_scaled_inputs(source_model).to(device)
    return model, source_payload


def _scenes(
    count: int,
    *,
    seed: int,
    split: str,
    sizes: Sequence[int] | None = None,
) -> list[LargeWorldScenario]:
    return [
        generate_largeworld_scenario(
            index,
            seed=seed,
            split=split,
            sizes=sizes,
        )
        for index in range(count)
    ]


def _batched(values: Sequence[Any], size: int) -> Sequence[Sequence[Any]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def _weighted_mode_loss(
    model: ScaledDenseRaw5GAT,
    batch: Batch,
    *,
    positive_weight: float,
    focus_weight: float,
) -> tuple[torch.Tensor, int]:
    logits = model(batch.x, batch.edge_index)
    mask = batch.moving_mask
    labels = batch.y[mask].float()
    losses = functional.binary_cross_entropy_with_logits(
        logits[mask],
        labels,
        reduction="none",
    )
    weights = torch.where(
        labels >= 0.5,
        torch.full_like(labels, positive_weight),
        torch.ones_like(labels),
    )
    focus = batch.focus_mask[mask]
    weights = weights * torch.where(
        focus,
        torch.full_like(weights, focus_weight),
        torch.ones_like(weights),
    )
    loss = (losses * weights).sum() / weights.sum().clamp_min(1.0)
    return loss, int(labels.numel())


def train_epoch(
    model: ScaledDenseRaw5GAT,
    scenes: Sequence[LargeWorldScenario],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    config: OptimizerConfig,
    batch_size: int,
    shuffle_seed: int,
) -> dict[str, object]:
    model.train()
    order = list(range(len(scenes)))
    random.Random(shuffle_seed).shuffle(order)
    total_loss = {mode: 0.0 for mode in MESSAGE_MODES}
    total_nodes = {mode: 0 for mode in MESSAGE_MODES}
    steps = 0
    for index_batch in _batched(order, batch_size):
        selected = [scenes[index] for index in index_batch]
        optimizer.zero_grad(set_to_none=True)
        for mode in MESSAGE_MODES:
            graphs = [
                build_largeworld_scenario_graph(value, mode)
                for value in selected
            ]
            batch = Batch.from_data_list(graphs).to(device)
            loss, node_count = _weighted_mode_loss(
                model,
                batch,
                positive_weight=config.positive_weight(mode),
                focus_weight=config.focus_weight,
            )
            (loss / len(MESSAGE_MODES)).backward()
            total_loss[mode] += float(loss.detach().cpu()) * node_count
            total_nodes[mode] += node_count
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        steps += 1
    by_mode = {
        mode: total_loss[mode] / max(total_nodes[mode], 1)
        for mode in MESSAGE_MODES
    }
    return {
        "loss": float(np.mean(list(by_mode.values()))),
        "loss_by_mode": by_mode,
        "supervised_nodes_by_mode": total_nodes,
        "optimizer_steps": steps,
    }


@torch.no_grad()
def collect_predictions(
    model: ScaledDenseRaw5GAT,
    scenes: Sequence[LargeWorldScenario],
    device: torch.device,
    *,
    batch_size: int,
) -> PredictionMap:
    model.eval()
    result: PredictionMap = {}
    for mode in MESSAGE_MODES:
        probability_parts: list[np.ndarray] = []
        label_parts: list[np.ndarray] = []
        size_parts: list[np.ndarray] = []
        obstacle_count_parts: list[np.ndarray] = []
        scenario_parts: list[np.ndarray] = []
        regimes: list[str] = []
        cases: list[str] = []
        loss_sum = 0.0
        node_count = 0
        for selected in _batched(scenes, batch_size):
            graphs = [
                build_largeworld_scenario_graph(value, mode)
                for value in selected
            ]
            batch = Batch.from_data_list(graphs).to(device)
            logits = model(batch.x, batch.edge_index)
            mask = batch.moving_mask
            labels = batch.y[mask].float()
            selected_logits = logits[mask]
            probabilities = torch.sigmoid(selected_logits)
            loss_sum += float(
                functional.binary_cross_entropy_with_logits(
                    selected_logits,
                    labels,
                    reduction="sum",
                ).cpu()
            )
            node_count += int(labels.numel())
            probability_parts.append(probabilities.cpu().numpy())
            label_parts.append(labels.cpu().numpy())
            for value in selected:
                count = len(value.scenario.mover_ids)
                size_parts.append(
                    np.full(count, value.scenario.size, dtype=np.int64)
                )
                obstacle_count_parts.append(
                    np.full(
                        count,
                        len(value.scenario.obstacles),
                        dtype=np.int64,
                    )
                )
                scenario_parts.append(
                    np.full(
                        count,
                        value.scenario.scenario_id,
                        dtype=np.int64,
                    )
                )
                regimes.extend([value.metadata.obstacle_regime] * count)
                cases.extend([value.scenario.case_kind] * count)
        result[mode] = ModePredictions(
            probabilities=np.concatenate(probability_parts),
            labels=np.concatenate(label_parts),
            sizes=np.concatenate(size_parts),
            obstacle_counts=np.concatenate(obstacle_count_parts),
            regimes=tuple(regimes),
            cases=tuple(cases),
            scenario_ids=np.concatenate(scenario_parts),
            loss=loss_sum / max(node_count, 1),
        )
    return result


def _validation_metrics(bundle: PredictionMap) -> dict[str, object]:
    by_mode: dict[str, object] = {}
    pr_aucs = []
    for mode in MESSAGE_MODES:
        values = bundle[mode]
        pr_auc = average_precision(values.probabilities, values.labels)
        pr_aucs.append(pr_auc)
        by_mode[mode] = {
            "count": int(values.labels.size),
            "positives": int((values.labels >= 0.5).sum()),
            "loss": values.loss,
            "pr_auc": pr_auc,
        }
    score = 0.5 * min(pr_aucs) + 0.5 * float(np.mean(pr_aucs))
    return {"score": score, "by_mode": by_mode}


def train_candidate(
    config: OptimizerConfig,
    train_scenes: Sequence[LargeWorldScenario],
    validation_scenes: Sequence[LargeWorldScenario],
    *,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    source_checkpoint: Path,
    label: str,
) -> dict[str, object]:
    _seed_everything(seed)
    model, _ = _warm_model(source_checkpoint, device)
    if config.weight_decay != 0.0:
        raise ValueError(
            "The function-preserving coordinate reparameterization requires "
            "zero ordinary weight decay during this fine-tune"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, patience // 2),
        min_lr=1e-6,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_score = -math.inf
    best_epoch = 0
    best_validation: dict[str, object] = {}
    history: list[dict[str, object]] = []
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_result = train_epoch(
            model,
            train_scenes,
            optimizer,
            device,
            config=config,
            batch_size=batch_size,
            shuffle_seed=seed + epoch * 10_007,
        )
        predictions = collect_predictions(
            model,
            validation_scenes,
            device,
            batch_size=batch_size,
        )
        validation = _validation_metrics(predictions)
        score = float(validation["score"])
        scheduler.step(score)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train": train_result,
                "validation": validation,
            }
        )
        pr = {
            mode: float(validation["by_mode"][mode]["pr_auc"])  # type: ignore[index]
            for mode in MESSAGE_MODES
        }
        print(
            f"{label} epoch {epoch:02d}/{epochs}: "
            f"loss={float(train_result['loss']):.6f} "
            f"score={score:.6f} "
            "PR(full/agent/obstacle)="
            f"{pr['full']:.5f}/{pr['agents_only']:.5f}/"
            f"{pr['obstacles_only']:.5f}",
            flush=True,
        )
        if score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_validation = copy.deepcopy(validation)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"{label}: early stop at epoch {epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_validation": best_validation,
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
    }


def tune_hyperparameters(
    profile: TrainingProfile,
    *,
    seed: int,
    device: torch.device,
    source_checkpoint: Path,
    trials: Sequence[OptimizerConfig] = DEFAULT_TRIALS,
) -> tuple[OptimizerConfig, dict[str, object]]:
    train_scenes = _scenes(
        profile.tuning_scenarios,
        seed=seed + 11,
        split="train",
    )
    validation_scenes = _scenes(
        profile.tuning_validation_scenarios,
        seed=seed + 12,
        split="validation",
    )
    summaries = []
    for index, config in enumerate(trials, start=1):
        print(f"tuning trial {index}/{len(trials)}: {asdict(config)}", flush=True)
        trained = train_candidate(
            config,
            train_scenes,
            validation_scenes,
            epochs=profile.tuning_epochs,
            patience=profile.tuning_epochs,
            batch_size=profile.batch_size,
            seed=seed + 100,
            device=device,
            source_checkpoint=source_checkpoint,
            label=f"tune-{index}",
        )
        summaries.append(
            {
                "trial": index,
                "config": trained["config"],
                "best_epoch": trained["best_epoch"],
                "best_score": trained["best_score"],
                "best_validation": trained["best_validation"],
                "history": trained["history"],
                "elapsed_seconds": trained["elapsed_seconds"],
            }
        )
    winner_index = max(
        range(len(summaries)),
        key=lambda index: (
            float(summaries[index]["best_score"]),
            -index,
        ),
    )
    return trials[winner_index], {
        "protocol": "paired_warm_start_shared_scenes_shared_rng",
        "selection_metric": (
            "0.5 * minimum three-view PR-AUC + 0.5 * mean three-view PR-AUC"
        ),
        "trials": summaries,
        "winner_index": winner_index + 1,
        "winner_config": asdict(trials[winner_index]),
    }


def _candidate_thresholds(probabilities: np.ndarray) -> np.ndarray:
    values = np.unique(np.asarray(probabilities, dtype=np.float64))
    return np.unique(np.concatenate(([0.0], values, [1.0])))


def _select_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    base_prediction: np.ndarray | None,
    minimum_recall: float,
    minimum_precision: float,
    strata: Mapping[str, np.ndarray] | None = None,
    minimum_stratum_recall: float | None = None,
) -> tuple[float, dict[str, object]]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    positive = labels >= 0.5
    base = (
        np.ones(probabilities.shape, dtype=bool)
        if base_prediction is None
        else np.asarray(base_prediction, dtype=bool)
    )
    if probabilities.shape != labels.shape or base.shape != labels.shape:
        raise ValueError("calibration arrays must be aligned")
    stratum_masks = {
        str(name): np.asarray(mask, dtype=bool)
        for name, mask in (strata or {}).items()
    }
    for name, mask in stratum_masks.items():
        if mask.shape != labels.shape:
            raise ValueError(f"calibration stratum {name!r} is not aligned")
    if minimum_stratum_recall is not None and not (
        0.0 <= minimum_stratum_recall <= 1.0
    ):
        raise ValueError("minimum_stratum_recall must lie in [0, 1]")
    candidates = _candidate_thresholds(probabilities)
    records = []
    for threshold in candidates:
        predicted = base & (probabilities >= threshold)
        tp = int(np.logical_and(predicted, positive).sum())
        fp = int(np.logical_and(predicted, ~positive).sum())
        tn = int(np.logical_and(~predicted, ~positive).sum())
        fn = int(np.logical_and(~predicted, positive).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        stratum_recalls = {}
        for name, stratum_mask in stratum_masks.items():
            stratum_positive = positive & stratum_mask
            positives = int(stratum_positive.sum())
            if positives == 0:
                continue
            stratum_tp = int((predicted & stratum_positive).sum())
            stratum_recalls[name] = stratum_tp / positives
        minimum_observed_stratum_recall = min(
            stratum_recalls.values(),
            default=1.0,
        )
        records.append(
            (
                float(threshold),
                precision,
                recall,
                specificity,
                tp,
                fp,
                tn,
                fn,
                minimum_observed_stratum_recall,
                stratum_recalls,
            )
        )
    feasible = [
        record
        for record in records
        if record[2] + EPS >= minimum_recall
        and record[1] + EPS >= minimum_precision
        and (
            minimum_stratum_recall is None
            or record[8] + EPS >= minimum_stratum_recall
        )
    ]
    if feasible:
        selected = max(
            feasible,
            key=lambda record: (
                record[1],
                record[3],
                record[0],
            ),
        )
    else:
        selected = max(
            records,
            key=lambda record: (
                min(record[2] / max(minimum_recall, EPS), 1.0)
                + min(
                    record[1] / max(minimum_precision, EPS),
                    1.0,
                )
                if minimum_precision > 0
                else min(record[2] / max(minimum_recall, EPS), 1.0),
                (
                    min(
                        record[8] / max(minimum_stratum_recall, EPS),
                        1.0,
                    )
                    if minimum_stratum_recall is not None
                    else 1.0
                ),
                record[2],
                record[1],
                record[3],
            ),
        )
    (
        threshold,
        precision,
        recall,
        specificity,
        tp,
        fp,
        tn,
        fn,
        minimum_observed_stratum_recall,
        stratum_recalls,
    ) = selected
    return threshold, {
        "constraint_satisfied": bool(feasible),
        "minimum_recall": minimum_recall,
        "minimum_precision": minimum_precision,
        "minimum_stratum_recall": minimum_stratum_recall,
        "minimum_observed_stratum_recall": (
            minimum_observed_stratum_recall
        ),
        "stratum_recalls": stratum_recalls,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "candidate_count": len(candidates),
    }


def _apply_logit_safety_margin(
    anchor_threshold: float,
    *,
    margin: float = CALIBRATION_LOGIT_SAFETY_MARGIN,
) -> float:
    """Lower a probability threshold by a fixed log-odds safety margin."""

    anchor = float(anchor_threshold)
    margin = float(margin)
    if not math.isfinite(anchor) or not 0.0 <= anchor <= 1.0:
        raise ValueError("anchor_threshold must be finite and within [0, 1]")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("logit safety margin must be finite and non-negative")
    if anchor in (0.0, 1.0) or margin == 0.0:
        return anchor
    shifted_logit = (
        math.log(anchor)
        - math.log1p(-anchor)
        - margin
    )
    if shifted_logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-shifted_logit))
    exponential = math.exp(shifted_logit)
    return exponential / (1.0 + exponential)


def _report_fixed_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
    base_prediction: np.ndarray | None,
    minimum_recall: float,
    minimum_precision: float,
    strata: Mapping[str, np.ndarray] | None,
    minimum_stratum_recall: float | None,
) -> dict[str, object]:
    """Describe one already-fixed threshold without selecting it again."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    positive = labels >= 0.5
    base = (
        np.ones(probabilities.shape, dtype=bool)
        if base_prediction is None
        else np.asarray(base_prediction, dtype=bool)
    )
    if probabilities.shape != labels.shape or base.shape != labels.shape:
        raise ValueError("fixed-threshold arrays must be aligned")
    predicted = base & (probabilities >= float(threshold))
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    tn = int((~predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    stratum_recalls: dict[str, float] = {}
    for name, raw_mask in (strata or {}).items():
        mask = np.asarray(raw_mask, dtype=bool)
        if mask.shape != labels.shape:
            raise ValueError(f"calibration stratum {name!r} is not aligned")
        stratum_positive = mask & positive
        positives = int(stratum_positive.sum())
        if positives:
            stratum_recalls[str(name)] = (
                int((predicted & stratum_positive).sum()) / positives
            )
    minimum_observed_stratum_recall = min(
        stratum_recalls.values(),
        default=1.0,
    )
    constraint_satisfied = (
        recall + EPS >= minimum_recall
        and precision + EPS >= minimum_precision
        and (
            minimum_stratum_recall is None
            or minimum_observed_stratum_recall + EPS
            >= minimum_stratum_recall
        )
    )
    return {
        "constraint_satisfied": constraint_satisfied,
        "minimum_recall": minimum_recall,
        "minimum_precision": minimum_precision,
        "minimum_stratum_recall": minimum_stratum_recall,
        "minimum_observed_stratum_recall": (
            minimum_observed_stratum_recall
        ),
        "stratum_recalls": stratum_recalls,
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def calibrate_thresholds(
    bundle: PredictionMap,
) -> tuple[dict[str, float], dict[str, object]]:
    full = bundle["full"]
    agent = bundle["agents_only"]
    obstacle = bundle["obstacles_only"]
    if not (
        np.array_equal(full.sizes, agent.sizes)
        and np.array_equal(full.sizes, obstacle.sizes)
        and np.array_equal(full.obstacle_counts, agent.obstacle_counts)
        and np.array_equal(full.obstacle_counts, obstacle.obstacle_counts)
        and np.array_equal(full.scenario_ids, agent.scenario_ids)
        and np.array_equal(full.scenario_ids, obstacle.scenario_ids)
        and full.regimes == agent.regimes == obstacle.regimes
        and full.cases == agent.cases == obstacle.cases
    ):
        raise ValueError("three calibration views are not mover-aligned")
    for mode, values in bundle.items():
        if not bool((values.labels >= 0.5).any()):
            raise ValueError(
                f"calibration mode {mode!r} contains no positive support"
            )
        if not bool(np.isfinite(values.probabilities).all()):
            raise ValueError(
                f"calibration mode {mode!r} contains non-finite probabilities"
            )
    if bool((agent.labels > full.labels + EPS).any()) or bool(
        (obstacle.labels > full.labels + EPS).any()
    ):
        raise ValueError(
            "agent/obstacle collision labels must be subsets of full labels"
        )
    size_strata = {
        f"size_{size}": full.sizes == size
        for size in sorted(set(int(value) for value in full.sizes))
    }
    regime_array = np.asarray(full.regimes)
    regime_strata = {
        f"regime_{regime}": regime_array == regime
        for regime in sorted(set(full.regimes))
    }
    calibration_strata = {**size_strata, **regime_strata}
    full_anchor, full_anchor_report = _select_threshold(
        full.probabilities,
        full.labels,
        base_prediction=None,
        minimum_recall=1.0,
        minimum_precision=CALIBRATION_FLOORS["full"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=1.0,
    )
    full_threshold = _apply_logit_safety_margin(full_anchor)
    obstacle_anchor, obstacle_anchor_report = _select_threshold(
        obstacle.probabilities,
        obstacle.labels,
        base_prediction=None,
        minimum_recall=1.0,
        minimum_precision=CALIBRATION_FLOORS["obstacles_only"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=1.0,
    )
    obstacle_threshold = _apply_logit_safety_margin(obstacle_anchor)
    full_hit = full.probabilities >= full_threshold
    obstacle_hit = obstacle.probabilities >= obstacle_threshold
    safety_hit = full_hit | obstacle_hit
    agent_anchor, agent_anchor_report = _select_threshold(
        agent.probabilities,
        agent.labels,
        base_prediction=safety_hit,
        minimum_recall=1.0,
        minimum_precision=CALIBRATION_FLOORS["agents_only"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=1.0,
    )
    agent_threshold = _apply_logit_safety_margin(agent_anchor)
    thresholds = {
        "full": full_threshold,
        "agents_only": agent_threshold,
        "obstacles_only": obstacle_threshold,
    }
    full_report = _report_fixed_threshold(
        full.probabilities,
        full.labels,
        threshold=full_threshold,
        base_prediction=None,
        minimum_recall=CALIBRATION_FLOORS["full"]["recall"],
        minimum_precision=CALIBRATION_FLOORS["full"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=0.990,
    )
    agent_report = _report_fixed_threshold(
        agent.probabilities,
        agent.labels,
        threshold=agent_threshold,
        base_prediction=safety_hit,
        minimum_recall=CALIBRATION_FLOORS["agents_only"]["recall"],
        minimum_precision=CALIBRATION_FLOORS["agents_only"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=0.950,
    )
    obstacle_report = _report_fixed_threshold(
        obstacle.probabilities,
        obstacle.labels,
        threshold=obstacle_threshold,
        base_prediction=None,
        minimum_recall=CALIBRATION_FLOORS["obstacles_only"]["recall"],
        minimum_precision=CALIBRATION_FLOORS["obstacles_only"]["precision"],
        strata=calibration_strata,
        minimum_stratum_recall=0.950,
    )
    for report, anchor, anchor_report in (
        (full_report, full_anchor, full_anchor_report),
        (agent_report, agent_anchor, agent_anchor_report),
        (obstacle_report, obstacle_anchor, obstacle_anchor_report),
    ):
        report.update(
            {
                "anchor_threshold": anchor,
                "anchor_selection": anchor_report,
                "logit_safety_margin": CALIBRATION_LOGIT_SAFETY_MARGIN,
            }
        )
    reports = {
        "full": full_report,
        "agents_only": agent_report,
        "obstacles_only": obstacle_report,
    }
    return thresholds, {
        "partition": "calibration",
        "policy": (
            "select a zero-false-negative anchor in every observed size and "
            "obstacle regime, then subtract a fixed 3.0 log-odds safety "
            "margin; safety is full-hit OR obstacle-only veto, while the "
            "agent-only view cannot veto by itself"
        ),
        "safety_gate_policy": SAFETY_GATE_POLICY,
        "logit_safety_margin": CALIBRATION_LOGIT_SAFETY_MARGIN,
        "safety_margin_selection": (
            "fixed after engineering-regression threshold false negatives; "
            "not selected on the post-repair acceptance partition"
        ),
        "floors": copy.deepcopy(CALIBRATION_FLOORS),
        "by_mode": reports,
        "passed": all(
            bool(value["constraint_satisfied"])
            and bool(value["anchor_selection"]["constraint_satisfied"])
            for value in reports.values()
        ),
    }


def _metrics_for_prediction(
    probabilities: np.ndarray,
    labels: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int]:
    # binary_metrics takes a scalar threshold, so represent an already-composed
    # decision as exact 0/1 probabilities at threshold 0.5.
    result = binary_metrics(
        np.asarray(predicted, dtype=np.float64),
        labels,
        0.5,
    )
    result["pr_auc"] = average_precision(probabilities, labels)
    return result


def evaluate_deployed_policy(
    bundle: PredictionMap,
    thresholds: Mapping[str, float],
) -> dict[str, object]:
    full = bundle["full"]
    agent = bundle["agents_only"]
    obstacle = bundle["obstacles_only"]
    full_hit = full.probabilities >= thresholds["full"]
    raw_obstacle_hit = (
        obstacle.probabilities >= thresholds["obstacles_only"]
    )
    safety_hit = full_hit | raw_obstacle_hit
    agent_hit = safety_hit & (
        agent.probabilities >= thresholds["agents_only"]
    )
    obstacle_hit = safety_hit & raw_obstacle_hit
    policy = {
        "safety_gate": _metrics_for_prediction(
            np.maximum(full.probabilities, obstacle.probabilities),
            full.labels,
            safety_hit,
        ),
        "private_agent": _metrics_for_prediction(
            np.minimum(full.probabilities, agent.probabilities),
            agent.labels,
            agent_hit,
        ),
        "permanent_obstacle": _metrics_for_prediction(
            obstacle.probabilities,
            obstacle.labels,
            obstacle_hit,
        ),
    }
    standalone = {
        mode: binary_metrics(
            values.probabilities,
            values.labels,
            float(thresholds[mode]),
        )
        for mode, values in bundle.items()
    }
    by_size: dict[str, object] = {}
    for size in sorted(set(int(value) for value in full.sizes)):
        selected = full.sizes == size
        by_size[str(size)] = {
            "safety_gate": _metrics_for_prediction(
                np.maximum(
                    full.probabilities[selected],
                    obstacle.probabilities[selected],
                ),
                full.labels[selected],
                safety_hit[selected],
            ),
            "permanent_obstacle": _metrics_for_prediction(
                obstacle.probabilities[selected],
                obstacle.labels[selected],
                obstacle_hit[selected],
            ),
        }
    by_regime: dict[str, object] = {}
    regime_array = np.asarray(full.regimes)
    for regime in sorted(set(full.regimes)):
        selected = regime_array == regime
        by_regime[regime] = {
            "count": int(selected.sum()),
            "mean_obstacle_count": float(
                full.obstacle_counts[selected].mean()
            ),
            "safety_gate": _metrics_for_prediction(
                np.maximum(
                    full.probabilities[selected],
                    obstacle.probabilities[selected],
                ),
                full.labels[selected],
                safety_hit[selected],
            ),
            "permanent_obstacle": _metrics_for_prediction(
                obstacle.probabilities[selected],
                obstacle.labels[selected],
                obstacle_hit[selected],
            ),
        }
    return {
        "thresholds": dict(thresholds),
        "standalone": standalone,
        "deployed_policy": policy,
        "by_size": by_size,
        "by_obstacle_regime": by_regime,
    }


def acceptance_gate(metrics: Mapping[str, object]) -> dict[str, object]:
    deployed = metrics["deployed_policy"]
    checks = []
    for decision, floors in ACCEPTANCE_FLOORS.items():
        for metric, minimum in floors.items():
            observed = float(deployed[decision][metric])  # type: ignore[index]
            checks.append(
                {
                    "decision": decision,
                    "metric": metric,
                    "minimum": minimum,
                    "observed": observed,
                    "passed": observed + EPS >= minimum,
                }
            )
    # A failure confined to one trained size or dense-sender regime must not be
    # hidden by a strong aggregate.
    stratified = []
    for grouping in ("by_size", "by_obstacle_regime"):
        for key, values in metrics[grouping].items():  # type: ignore[union-attr]
            for decision, metric, minimum in (
                ("safety_gate", "recall", 0.95),
                ("permanent_obstacle", "recall", 0.90),
            ):
                observed = float(values[decision][metric])
                positives = int(values[decision]["positives"])
                if positives == 0:
                    continue
                stratified.append(
                    {
                        "grouping": grouping,
                        "group": key,
                        "decision": decision,
                        "metric": metric,
                        "minimum": minimum,
                        "observed": observed,
                        "positives": positives,
                        "passed": observed + EPS >= minimum,
                    }
                )
    passed = all(bool(check["passed"]) for check in (*checks, *stratified))
    return {
        "passed": passed,
        "partition": "acceptance",
        "floors": copy.deepcopy(ACCEPTANCE_FLOORS),
        "checks": checks,
        "stratified_checks": stratified,
    }


def _compact_training_result(result: Mapping[str, object]) -> dict[str, object]:
    return {
        "config": result["config"],
        "best_epoch": result["best_epoch"],
        "best_score": result["best_score"],
        "best_validation": result["best_validation"],
        "history": result["history"],
        "elapsed_seconds": result["elapsed_seconds"],
    }


def run_training_pipeline(
    *,
    profile_name: str = "standard",
    seed: int = DEFAULT_SEED,
    source_checkpoint: Path = SOURCE_CHECKPOINT,
    output_checkpoint: Path = BEST_CHECKPOINT,
    report_path: Path = TRAINING_REPORT,
    device_name: str = "cpu",
) -> dict[str, object]:
    if profile_name not in PROFILES:
        raise ValueError(
            f"profile must be one of {tuple(PROFILES)}, got {profile_name!r}"
        )
    if device_name != "cpu":
        raise ValueError(
            "This deterministic large-world release pipeline currently "
            "supports device_name='cpu' only"
        )
    profile = PROFILES[profile_name]
    device = torch.device("cpu")
    _seed_everything(seed)
    ensure_artifact_dirs()
    started = time.perf_counter()
    print(
        f"large-world raw5 profile={profile.name} seed={seed} device={device}",
        flush=True,
    )

    best_config, tuning = tune_hyperparameters(
        profile,
        seed=seed,
        device=device,
        source_checkpoint=source_checkpoint,
    )
    train_scenes = _scenes(
        profile.final_train_scenarios,
        seed=seed + 1_001,
        split="train",
    )
    validation_scenes = _scenes(
        profile.final_validation_scenarios,
        seed=seed + 1_002,
        split="validation",
    )
    final = train_candidate(
        best_config,
        train_scenes,
        validation_scenes,
        epochs=profile.final_epochs,
        patience=profile.patience,
        batch_size=profile.batch_size,
        seed=seed + 2_000,
        device=device,
        source_checkpoint=source_checkpoint,
        label="final",
    )
    model = final["model"]
    if not isinstance(model, ScaledDenseRaw5GAT):
        raise TypeError("training returned an unexpected model")

    calibration_scenes = _scenes(
        profile.calibration_scenarios,
        seed=seed + 1_003,
        split="calibration",
    )
    calibration_predictions = collect_predictions(
        model,
        calibration_scenes,
        device,
        batch_size=profile.batch_size,
    )
    thresholds, calibration = calibrate_thresholds(calibration_predictions)
    calibration_metrics = evaluate_deployed_policy(
        calibration_predictions,
        thresholds,
    )

    acceptance_scenes = _scenes(
        profile.acceptance_scenarios,
        seed=seed + 1_004,
        split="acceptance",
    )
    acceptance_predictions = collect_predictions(
        model,
        acceptance_scenes,
        device,
        batch_size=profile.batch_size,
    )
    acceptance_metrics = evaluate_deployed_policy(
        acceptance_predictions,
        thresholds,
    )
    acceptance = acceptance_gate(acceptance_metrics)
    promotion = {
        "passed": bool(calibration["passed"] and acceptance["passed"]),
        "calibration": calibration,
        "acceptance": acceptance,
        "sealed_test_used_for_decision": False,
    }

    # Only after the promotion decision is frozen do we instantiate the
    # descriptive test and intermediate-size OOD partitions.
    test_scenes = _scenes(
        profile.test_scenarios,
        seed=seed + 1_005,
        split="test",
    )
    test_metrics = evaluate_deployed_policy(
        collect_predictions(
            model,
            test_scenes,
            device,
            batch_size=profile.batch_size,
        ),
        thresholds,
    )
    ood_scenes = _scenes(
        profile.ood_scenarios,
        seed=seed + 1_006,
        split="ood",
        sizes=OOD_INTERMEDIATE_SIZES,
    )
    ood_metrics = evaluate_deployed_policy(
        collect_predictions(
            model,
            ood_scenes,
            device,
            batch_size=profile.batch_size,
        ),
        thresholds,
    )

    dataset_contract = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "case_kinds": list(CASE_KINDS),
        "message_modes": list(MESSAGE_MODES),
        "train_sizes": list(TRAIN_SIZES),
        "ood_intermediate_sizes": list(OOD_INTERMEDIATE_SIZES),
        "obstacle_sender_regimes": [
            "legacy_cap",
            "medium_count",
            "large_count",
            "benchmark_density",
        ],
        "all_obstacle_cells_are_graph_nodes": True,
        "obstacles_are_sender_only": True,
        "exact_geometry_runtime_shield": False,
    }
    source_payload = load_raw5_checkpoint(source_checkpoint, device)[1]
    metadata = {
        "schema_version": "scaled_raw5_checkpoint_v1",
        "decision_threshold": thresholds["full"],
        "threshold": thresholds["full"],
        "cause_thresholds": thresholds,
        "graph_contract": GRAPH_CONTRACT,
        "message_modes": list(MESSAGE_MODES),
        "safety_gate_policy": SAFETY_GATE_POLICY,
        "dataset_contract": dataset_contract,
        "promotion_gate": promotion,
        "coordinate_frame": COORDINATE_FRAME,
        "coordinate_scaling": COORDINATE_SCALING,
        "coordinate_scale": COORDINATE_SCALE,
        "label_semantics": (
            "per-active-mover exact one-step discrete collision; exact "
            "geometry used for offline labels/audit only"
        ),
        "training_profile": asdict(profile),
        "optimizer_config": asdict(best_config),
        "training_seed": seed,
        "best_epoch": final["best_epoch"],
        "best_validation_score": final["best_score"],
        "trainable_parameters": count_trainable_parameters(model),
        "warm_start": {
            "source_checkpoint": str(Path(source_checkpoint)),
            "source_model_type": source_payload["model_type"],
            "function_preserving_coordinate_reparameterization": True,
            "coordinate_first_layer_multiplier": COORDINATE_SCALE,
        },
        "threshold_calibration": calibration,
        "acceptance_metrics": acceptance_metrics,
        "test_metrics": test_metrics,
        "ood_metrics": ood_metrics,
    }
    from .checkpoint import save_scaled_checkpoint

    save_scaled_checkpoint(output_checkpoint, model, metadata)
    report: dict[str, object] = {
        "format_version": 1,
        "status": "promoted" if promotion["passed"] else "rejected",
        "profile": asdict(profile),
        "seed": seed,
        "source_checkpoint": str(Path(source_checkpoint)),
        "output_checkpoint": str(Path(output_checkpoint)),
        "coordinate_contract": {
            "node_features": [
                "current_x",
                "current_y",
                "future_x",
                "future_y",
                "is_obstacle",
            ],
            "coordinate_frame": COORDINATE_FRAME,
            "coordinate_scaling": COORDINATE_SCALING,
            "coordinate_scale": COORDINATE_SCALE,
            "engineered_edge_features": False,
        },
        "dataset_contract": dataset_contract,
        "split_seeds": {
            "tuning_train": seed + 11,
            "tuning_validation": seed + 12,
            "final_train": seed + 1_001,
            "final_validation": seed + 1_002,
            "calibration": seed + 1_003,
            "acceptance": seed + 1_004,
            "sealed_test": seed + 1_005,
            "ood": seed + 1_006,
        },
        "representative_fingerprints": {
            split: [
                scenario_fingerprint(
                    generate_largeworld_scenario(
                        index,
                        seed=seed + offset,
                        split=split,
                    )
                )
                for index in range(8)
            ]
            for split, offset in (
                ("train", 1_001),
                ("validation", 1_002),
                ("calibration", 1_003),
                ("acceptance", 1_004),
                ("test", 1_005),
                ("ood", 1_006),
            )
        },
        "tuning": tuning,
        "training": _compact_training_result(final),
        "thresholds": thresholds,
        "calibration": calibration,
        "calibration_metrics": calibration_metrics,
        "acceptance_metrics": acceptance_metrics,
        "promotion_gate": promotion,
        "sealed_test_metrics": test_metrics,
        "ood_intermediate_metrics": ood_metrics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_json(report_path, report)
    print(
        f"promotion_passed={promotion['passed']} "
        f"checkpoint={output_checkpoint} report={report_path}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune the dense MH4 raw-five GAT for 50--100 grids."
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="standard",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=SOURCE_CHECKPOINT,
    )
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=BEST_CHECKPOINT,
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=TRAINING_REPORT,
    )
    args = parser.parse_args(argv)
    report = run_training_pipeline(
        profile_name=args.profile,
        seed=args.seed,
        source_checkpoint=args.source_checkpoint,
        output_checkpoint=args.output_checkpoint,
        report_path=args.report,
    )
    return 0 if report["promotion_gate"]["passed"] else 2  # type: ignore[index]


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ACCEPTANCE_FLOORS",
    "CALIBRATION_LOGIT_SAFETY_MARGIN",
    "CALIBRATION_FLOORS",
    "DEFAULT_TRIALS",
    "PROFILES",
    "ModePredictions",
    "OptimizerConfig",
    "TrainingProfile",
    "acceptance_gate",
    "_apply_logit_safety_margin",
    "calibrate_thresholds",
    "collect_predictions",
    "evaluate_deployed_policy",
    "run_training_pipeline",
    "train_candidate",
    "train_epoch",
    "tune_hyperparameters",
]
