"""Deterministic multi-view optimization and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import random
from typing import Iterable, Sequence

import torch
import torch.nn.functional as functional

from .contracts import VIEWS
from .graph import GraphSample, collate_graphs
from .metrics import binary_metrics, highest_zero_false_negative_threshold
from .model import SweptCollisionGAT


@dataclass(frozen=True)
class TrainingConfig:
    stage1_epochs: int = 30
    stage2_epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-5
    gradient_clip: float = 5.0
    primitive_replay_fraction: float = 0.25
    training_seed: int = 20260731

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _ordered_batches(
    graphs: Sequence[GraphSample],
    batch_size: int,
    shuffle_seed: int | None,
) -> Iterable[list[GraphSample]]:
    indices = list(range(len(graphs)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [graphs[index] for index in indices[start : start + batch_size]]


def positive_weights(graphs: Sequence[GraphSample]) -> dict[str, float]:
    result = {}
    for view in VIEWS:
        labels = torch.cat(
            [graph.labels(view)[graph.receiver_mask] for graph in graphs]
        )
        positives = float(labels.sum())
        negatives = float(labels.numel() - positives)
        result[view] = max(1.0, negatives / max(positives, 1.0))
    return result


def train_epoch(
    model: SweptCollisionGAT,
    graphs: Sequence[GraphSample],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    pos_weights: dict[str, float],
    shuffle_seed: int,
    gradient_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    batches = 0
    for samples in _ordered_batches(graphs, batch_size, shuffle_seed):
        batch = collate_graphs(samples).to(device)
        optimizer.zero_grad(set_to_none=True)
        view_losses = []
        for view in VIEWS:
            logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
            labels = batch.labels(view)[batch.receiver_mask]
            view_losses.append(
                functional.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                    pos_weight=torch.tensor(pos_weights[view], device=device),
                )
            )
        loss = torch.stack(view_losses).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += float(loss.detach())
        batches += 1
    return total_loss / max(batches, 1)


@torch.no_grad()
def collect_outputs(
    model: SweptCollisionGAT,
    graphs: Sequence[GraphSample],
    batch_size: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    if not graphs:
        raise ValueError("Evaluation graph sequence cannot be empty")
    model.eval()
    probabilities = {view: [] for view in VIEWS}
    labels = {view: [] for view in VIEWS}
    for samples in _ordered_batches(graphs, batch_size, shuffle_seed=None):
        batch = collate_graphs(samples).to(device)
        for view in VIEWS:
            logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
            probabilities[view].append(torch.sigmoid(logits).cpu())
            labels[view].append(batch.labels(view)[batch.receiver_mask].cpu())
    return {
        view: (torch.cat(probabilities[view]), torch.cat(labels[view]))
        for view in VIEWS
    }


@torch.no_grad()
def evaluate(
    model: SweptCollisionGAT,
    graphs: Sequence[GraphSample],
    batch_size: int,
    device: torch.device,
    thresholds: dict[str, float] | None = None,
) -> dict[str, object]:
    thresholds = thresholds or {view: 0.5 for view in VIEWS}
    outputs = collect_outputs(model, graphs, batch_size, device)
    result: dict[str, object] = {}
    losses = []
    for view in VIEWS:
        probabilities, labels = outputs[view]
        loss = functional.binary_cross_entropy(
            probabilities.clamp(1.0e-7, 1.0 - 1.0e-7), labels
        )
        losses.append(float(loss))
        result[view] = {
            "loss": float(loss),
            **binary_metrics(probabilities, labels, thresholds[view]),
        }
    result["mean_loss"] = sum(losses) / len(losses)
    return result


@torch.no_grad()
def validation_selection_metrics(
    model: SweptCollisionGAT,
    primary_graphs: Sequence[GraphSample],
    replay_graphs: Sequence[GraphSample],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, float], bool]:
    """Evaluate one epoch without using calibration or test data.

    Each primary-validation view receives its highest threshold with zero
    observed false negatives. Those *same* thresholds are then applied to the
    replay validation graphs. This makes checkpoint selection consistent with
    conservative deployment while keeping the calibration split untouched.
    """

    primary_outputs = collect_outputs(model, primary_graphs, batch_size, device)
    thresholds: dict[str, float] = {}
    primary: dict[str, object] = {}
    primary_losses: list[float] = []
    all_views_supported = True
    for view in VIEWS:
        probabilities, labels = primary_outputs[view]
        threshold, metrics = highest_zero_false_negative_threshold(
            probabilities, labels
        )
        loss = functional.binary_cross_entropy(
            probabilities.clamp(1.0e-7, 1.0 - 1.0e-7), labels
        )
        thresholds[view] = threshold
        primary[view] = {"loss": float(loss), **metrics}
        primary_losses.append(float(loss))
        if int(metrics["positives"]) == 0:
            all_views_supported = False
    primary["mean_loss"] = sum(primary_losses) / len(primary_losses)

    replay: dict[str, object] | None = None
    if replay_graphs:
        replay_outputs = collect_outputs(model, replay_graphs, batch_size, device)
        replay = {}
        replay_losses: list[float] = []
        for view in VIEWS:
            probabilities, labels = replay_outputs[view]
            loss = functional.binary_cross_entropy(
                probabilities.clamp(1.0e-7, 1.0 - 1.0e-7), labels
            )
            replay[view] = {
                "loss": float(loss),
                **binary_metrics(probabilities, labels, thresholds[view]),
            }
            replay_losses.append(float(loss))
        replay["mean_loss"] = sum(replay_losses) / len(replay_losses)
    return primary, replay, thresholds, all_views_supported


def _stage_train(
    model: SweptCollisionGAT,
    train_graphs: Sequence[GraphSample],
    validation_primary: Sequence[GraphSample],
    validation_replay: Sequence[GraphSample],
    epochs: int,
    config: TrainingConfig,
    device: torch.device,
    seed_offset: int,
) -> tuple[list[dict[str, object]], dict[str, torch.Tensor], dict[str, object]]:
    if not train_graphs or not validation_primary:
        raise ValueError("Training and validation graphs must be nonempty")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    weights = positive_weights(train_graphs)
    history = []
    best_key = (-1, -1.0, -1.0, -float("inf"))
    best_state = copy.deepcopy(model.state_dict())
    best_selection: dict[str, object] | None = None
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model,
            train_graphs,
            optimizer,
            config.batch_size,
            device,
            weights,
            config.training_seed + seed_offset + epoch,
            config.gradient_clip,
        )
        (
            primary_metrics,
            replay_metrics,
            validation_thresholds,
            primary_supported,
        ) = validation_selection_metrics(
            model,
            validation_primary,
            validation_replay,
            config.batch_size,
            device,
        )
        positive_views = [primary_metrics[view] for view in VIEWS]
        mean_f2 = sum(float(row["f2"]) for row in positive_views) / len(
            positive_views
        )
        minimum_f2 = min(float(row["f2"]) for row in positive_views)
        mean_precision = sum(
            float(row["precision"]) for row in positive_views
        ) / len(positive_views)
        minimum_precision = min(
            float(row["precision"]) for row in positive_views
        )
        minimum_recall = min(float(row["recall"]) for row in positive_views)
        full_recall = float(primary_metrics["all"]["recall"])
        replay_positive_views = (
            [
                replay_metrics[view]
                for view in VIEWS
                if int(replay_metrics[view]["positives"]) > 0
            ]
            if replay_metrics is not None
            else []
        )
        replay_minimum_recall = min(
            (float(row["recall"]) for row in replay_positive_views),
            default=1.0,
        )
        replay_full_recall = (
            float(replay_metrics["all"]["recall"])
            if replay_metrics is not None
            else 1.0
        )
        replay_recall_guard = replay_minimum_recall >= 0.90
        recall_guard = (
            primary_supported
            and minimum_recall >= 1.0 - 1.0e-12
            and replay_recall_guard
        )
        loss_score = float(primary_metrics["mean_loss"])
        if replay_metrics is not None:
            loss_score += 0.25 * float(replay_metrics["mean_loss"])
        # Safety/replay guard first, then worst-view and mean F2/precision.
        # BCE is deliberately only the final tie-breaker.
        selection_key = (
            int(recall_guard),
            minimum_f2,
            mean_f2,
            minimum_precision,
            mean_precision,
            replay_minimum_recall,
            -loss_score,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "selection": {
                "recall_guard_passed": recall_guard,
                "mean_positive_view_f2": mean_f2,
                "minimum_positive_view_f2": minimum_f2,
                "mean_positive_view_precision": mean_precision,
                "minimum_positive_view_precision": minimum_precision,
                "minimum_positive_view_recall": minimum_recall,
                "full_recall": full_recall,
                "replay_full_recall": replay_full_recall,
                "replay_minimum_positive_view_recall": replay_minimum_recall,
                "replay_recall_guard_passed": replay_recall_guard,
                "primary_all_views_supported": primary_supported,
                "validation_thresholds": validation_thresholds,
                "loss_tiebreak": loss_score,
            },
            "primary_validation": primary_metrics,
            "replay_validation": replay_metrics,
        }
        history.append(row)
        if selection_key > best_key:
            best_key = selection_key
            best_state = copy.deepcopy(model.state_dict())
            best_selection = {
                "selected_epoch": epoch,
                "selection_key": list(selection_key),
                **row["selection"],
            }
    model.load_state_dict(best_state)
    if best_selection is None:
        raise RuntimeError("No epoch was available for checkpoint selection")
    return history, best_state, best_selection


def train_two_stage(
    model: SweptCollisionGAT,
    primitive_train: Sequence[GraphSample],
    primitive_validation: Sequence[GraphSample],
    controller_train: Sequence[GraphSample],
    controller_validation: Sequence[GraphSample],
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, object]:
    model.to(device)
    stage1_history, _, stage1_selection = _stage_train(
        model,
        primitive_train,
        primitive_validation,
        (),
        config.stage1_epochs,
        config,
        device,
        seed_offset=0,
    )

    replay_count = min(
        len(primitive_train),
        max(1, round(len(controller_train) * config.primitive_replay_fraction)),
    )
    replay_indices = list(range(len(primitive_train)))
    random.Random(config.training_seed + 20_000).shuffle(replay_indices)
    replay = [primitive_train[index] for index in replay_indices[:replay_count]]
    stage2_train = list(controller_train) + replay
    stage2_history, _, stage2_selection = _stage_train(
        model,
        stage2_train,
        controller_validation,
        primitive_validation,
        config.stage2_epochs,
        config,
        device,
        seed_offset=10_000,
    )
    return {
        "stage1": stage1_history,
        "stage2": stage2_history,
        "stage1_selection": stage1_selection,
        "stage2_selection": stage2_selection,
        "primitive_replay_graphs": replay_count,
    }
