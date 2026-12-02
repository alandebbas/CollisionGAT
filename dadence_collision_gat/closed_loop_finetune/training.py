"""Recall-preserving fine-tuning on controller-state hard negatives."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional

from ..collision_gnn.model import count_trainable_parameters
from ..deployment_swept_finetune.contracts import (
    CANONICAL_ARCHITECTURE,
    CANONICAL_PARAMETER_COUNT,
    DATASET_CONTRACT_ID,
    FEATURE_NAMES,
    GENERATOR_VERSION,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    SPLIT_VERSION,
    VIEWS,
)
from ..deployment_swept_finetune.data import (
    VARIANTS,
    DatasetConfig,
    _build_world,
    _scene_payload,
    _scenes_for_world,
    _sha256,
    _split_assignments,
)
from ..deployment_swept_finetune.graph import (
    GraphSample,
    build_graph,
    collate_graphs,
)
from ..deployment_swept_finetune.threshold_candidates import (
    _calibration_graphs,
    _dataset_config,
    _verify_manifest,
)
from ..deployment_swept_finetune.training import (
    collect_outputs,
    load_source_checkpoint,
    sha256_file,
    zero_false_negative_threshold,
)
from .contracts import (
    MINING_CONTRACT_ID,
    TRAINING_CONTRACT_ID,
    TRAIN_EPISODE_INDICES,
    VALIDATION_EPISODE_INDICES,
)
from .mining import (
    _label_hash,
    _proposal_hash,
    deserialize_graph,
    load_mined_dataset,
)


GENERIC_REPLAY_SELECTOR_VERSION = (
    "source_train_whole_group_layout_stratified_sha256_v1"
)


@dataclass(frozen=True)
class ClosedLoopFineTuneConfig:
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 1.0e-5
    weight_decay: float = 1.0e-5
    gradient_clip: float = 5.0
    hard_false_positive_weight: float = 8.0
    ordinary_negative_weight: float = 1.0
    positive_weight: float = 4.0
    false_negative_weight: float = 8.0
    positive_class_loss_weight: float = 2.0
    negative_class_loss_weight: float = 1.0
    generic_replay_loss_weight: float = 1.0
    generic_train_replay_groups: int = 8
    positive_hinge_weight: float = 1.0
    source_positive_retention_weight: float = 1.0
    positive_logit_margin: float = 0.15
    occurrence_weight_cap: int = 4
    maximum_validation_recall_drop: float = 0.0
    training_seed: int = 20_260_805
    num_threads: int = 4
    device: str = "cpu"


@dataclass
class _MinedSample:
    graph: GraphSample
    source_probabilities: dict[str, torch.Tensor]
    occurrence_count: int
    episode_index: int
    suite: str
    proposal_sha256: str


@dataclass(frozen=True)
class _PositiveBatchPlan:
    batches: tuple[tuple[_MinedSample, ...], ...]
    metrics: dict[str, object]


def fixed_node_weights(
    labels: torch.Tensor,
    source_probabilities: torch.Tensor,
    *,
    threshold: float,
    config: ClosedLoopFineTuneConfig,
) -> torch.Tensor:
    """Return explicit, count-independent weights for each receiver.

    Unlike ``pos_weight = negatives / positives``, these weights do not change
    when another negative is added.  A mined safe false positive therefore
    adds exactly ``hard_false_positive_weight`` units of optimization pressure
    instead of being cancelled by a proportionally larger positive weight.
    """

    if labels.shape != source_probabilities.shape:
        raise ValueError("labels and source probabilities must align")
    truth = labels >= 0.5
    predicted = source_probabilities >= float(threshold)
    weights = torch.full_like(labels, float(config.ordinary_negative_weight))
    weights[truth] = float(config.positive_weight)
    weights[predicted & ~truth] = float(config.hard_false_positive_weight)
    weights[~predicted & truth] = float(config.false_negative_weight)
    return weights


def class_normalized_binary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    node_weights: torch.Tensor,
    *,
    positive_class_weight: float,
    negative_class_weight: float,
) -> torch.Tensor:
    """Average BCE inside each class before combining the two classes.

    The normalization is performed independently for every graph view. Thus,
    duplicating hard negatives cannot increase the aggregate negative-class
    mass relative to the positive class. ``node_weights`` still distinguish
    hard from ordinary examples *within* a class.
    """

    if logits.shape != labels.shape or labels.shape != node_weights.shape:
        raise ValueError("logits, labels, and node weights must align")
    if logits.numel() == 0:
        raise ValueError("class-normalized loss requires at least one node")
    class_weights = (
        float(positive_class_weight),
        float(negative_class_weight),
    )
    if any(not math.isfinite(value) or value < 0.0 for value in class_weights):
        raise ValueError("class loss weights must be finite and nonnegative")
    if sum(class_weights) <= 0.0:
        raise ValueError("at least one class loss weight must be positive")
    if bool((node_weights < 0.0).any()):
        raise ValueError("node weights must be nonnegative")

    per_node = functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    truth = labels >= 0.5
    weighted_terms: list[torch.Tensor] = []
    present_weight = 0.0
    for mask, class_weight in (
        (truth, class_weights[0]),
        (~truth, class_weights[1]),
    ):
        if class_weight <= 0.0 or not bool(mask.any()):
            continue
        selected_weights = node_weights[mask]
        denominator = selected_weights.sum()
        if float(denominator.detach()) <= 0.0:
            continue
        class_mean = (selected_weights * per_node[mask]).sum() / denominator
        weighted_terms.append(float(class_weight) * class_mean)
        present_weight += float(class_weight)
    if not weighted_terms:
        raise ValueError("no positively weighted class is present in the batch")
    return torch.stack(weighted_terms).sum() / present_weight


def _validate_config(config: ClosedLoopFineTuneConfig) -> None:
    if config.epochs < 1:
        raise ValueError("epochs must be positive")
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if config.generic_train_replay_groups < 1:
        raise ValueError("generic_train_replay_groups must be positive")
    positive_values = {
        "learning_rate": config.learning_rate,
        "gradient_clip": config.gradient_clip,
        "hard_false_positive_weight": config.hard_false_positive_weight,
        "ordinary_negative_weight": config.ordinary_negative_weight,
        "positive_weight": config.positive_weight,
        "false_negative_weight": config.false_negative_weight,
        "positive_class_loss_weight": config.positive_class_loss_weight,
        "negative_class_loss_weight": config.negative_class_loss_weight,
        "generic_replay_loss_weight": config.generic_replay_loss_weight,
        "positive_hinge_weight": config.positive_hinge_weight,
        "source_positive_retention_weight": (
            config.source_positive_retention_weight
        ),
    }
    for name, value in positive_values.items():
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(config.weight_decay) or config.weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not math.isfinite(config.positive_logit_margin):
        raise ValueError("positive_logit_margin must be finite")
    if (
        not math.isfinite(config.maximum_validation_recall_drop)
        or config.maximum_validation_recall_drop < 0.0
    ):
        raise ValueError(
            "maximum_validation_recall_drop must be finite and nonnegative"
        )
    if config.occurrence_weight_cap < 1:
        raise ValueError("occurrence_weight_cap must be positive")


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def _save_checkpoint_atomic(path: Path, payload: Mapping[str, object]) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_samples(records: Sequence[Mapping[str, object]]) -> list[_MinedSample]:
    samples: list[_MinedSample] = []
    for record in records:
        graph = deserialize_graph(record["graph"])  # type: ignore[arg-type]
        source_probabilities = {
            view: torch.as_tensor(
                record["source_probabilities"][view],  # type: ignore[index]
                dtype=torch.float32,
            ).clone()
            for view in VIEWS
        }
        receiver_count = int(graph.receiver_mask.sum())
        if any(
            source_probabilities[view].shape != (receiver_count,)
            for view in VIEWS
        ):
            raise ValueError("stored source probabilities do not align")
        samples.append(
            _MinedSample(
                graph=graph,
                source_probabilities=source_probabilities,
                occurrence_count=int(record["occurrence_count"]),
                episode_index=int(record["episode_index"]),
                suite=str(record["suite"]),
                proposal_sha256=str(record["proposal_sha256"]),
            )
        )
    return samples


def _batches(
    samples: Sequence[_MinedSample],
    batch_size: int,
    *,
    seed: int | None,
):
    indices = list(range(len(samples)))
    if seed is not None:
        random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [samples[index] for index in indices[start : start + batch_size]]


def _positive_views(sample: _MinedSample) -> frozenset[str]:
    receiver_mask = sample.graph.receiver_mask
    return frozenset(
        view
        for view in VIEWS
        if bool(sample.graph.labels[view][receiver_mask].bool().any())
    )


def _positive_support_by_view(
    samples: Sequence[_MinedSample],
) -> dict[str, dict[str, int]]:
    """Count independent graphs and receiver nodes supporting each view."""

    support: dict[str, dict[str, int]] = {}
    for view in VIEWS:
        positive_graphs = 0
        positive_nodes = 0
        for sample in samples:
            labels = sample.graph.labels[view][sample.graph.receiver_mask].bool()
            count = int(labels.sum())
            positive_graphs += int(count > 0)
            positive_nodes += count
        support[view] = {
            "positive_graphs": positive_graphs,
            "positive_nodes": positive_nodes,
        }
    return support


def _positive_supported_closed_loop_views(
    samples: Sequence[_MinedSample],
    replay_samples: Sequence[_MinedSample],
) -> tuple[tuple[str, ...], dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Select identifiable controller views and verify replay anchors others."""

    closed_loop_support = _positive_support_by_view(samples)
    replay_support = _positive_support_by_view(replay_samples)
    closed_loop_views = tuple(
        view
        for view in VIEWS
        if closed_loop_support[view]["positive_nodes"] > 0
    )
    if not closed_loop_views:
        raise ValueError("closed-loop TRAIN split has no exact-positive view")
    unanchored_skipped_views = [
        view
        for view in VIEWS
        if view not in closed_loop_views
        and replay_support[view]["positive_nodes"] == 0
    ]
    if unanchored_skipped_views:
        raise ValueError(
            "negative-only closed-loop views require positive generic TRAIN "
            f"replay support: {unanchored_skipped_views}"
        )
    return closed_loop_views, closed_loop_support, replay_support


def _positive_stratified_batches(
    samples: Sequence[_MinedSample],
    batch_size: int,
    *,
    seed: int,
    mode: str,
    batch_count: int | None = None,
) -> _PositiveBatchPlan:
    """Build deterministic batches with explicit positive-graph anchors."""

    if not samples:
        raise ValueError("positive-stratified batching requires samples")
    if batch_size < 1:
        raise ValueError("positive-stratified batch_size must be positive")
    positive_views = [_positive_views(sample) for sample in samples]
    if mode == "closed_loop_agent_or_all":
        requirements = frozenset(("agent_or_all",))
        coverage = [
            frozenset(("agent_or_all",))
            if views.intersection(("agent", "all"))
            else frozenset()
            for views in positive_views
        ]
    elif mode == "every_positive_replay_view":
        requirements = frozenset().union(*positive_views)
        if not requirements:
            raise ValueError("generic TRAIN replay has no positive-bearing view")
        coverage = positive_views
    else:
        raise ValueError(f"unknown positive-stratified batching mode: {mode}")
    if any(not any(requirement in item for item in coverage) for requirement in requirements):
        raise ValueError("a required positive stratum has no graph")

    order = list(range(len(samples)))
    random.Random(int(seed)).shuffle(order)

    def construct(count: int):
        batches: list[list[int]] = []
        anchors: list[list[int]] = []
        globally_used: set[int] = set()
        for batch_index in range(count):
            offset = (batch_index * 104_729) % len(order)
            rotated = order[offset:] + order[:offset]
            uncovered = set(requirements)
            chosen: list[int] = []
            while uncovered:
                candidates = [
                    index
                    for index in rotated
                    if index not in chosen and coverage[index].intersection(uncovered)
                ]
                if not candidates:
                    raise ValueError("positive strata cannot be covered")
                selected = max(
                    candidates,
                    key=lambda index: len(coverage[index].intersection(uncovered)),
                )
                chosen.append(selected)
                uncovered.difference_update(coverage[selected])
            if len(chosen) > batch_size:
                raise ValueError(
                    "batch_size is too small to cover all positive strata"
                )
            batches.append(list(chosen))
            anchors.append(list(chosen))
            globally_used.update(chosen)

        unused = [index for index in order if index not in globally_used]
        cursor = 0
        for index in unused:
            placed = False
            for _ in range(count):
                destination = cursor % count
                cursor += 1
                if len(batches[destination]) < batch_size:
                    batches[destination].append(index)
                    placed = True
                    break
            if not placed:
                return None

        target_size = min(batch_size, len(samples))
        for batch_index, batch in enumerate(batches):
            rotated = order[batch_index % len(order):] + order[: batch_index % len(order)]
            for index in rotated:
                if len(batch) >= target_size:
                    break
                if index not in batch:
                    batch.append(index)
        return batches, anchors

    if batch_count is None:
        candidate_count = max(1, math.ceil(len(samples) / batch_size))
        while True:
            constructed = construct(candidate_count)
            if constructed is not None:
                break
            candidate_count += 1
            if candidate_count > len(samples) + 1:
                raise ValueError("could not construct positive-stratified batches")
    else:
        candidate_count = int(batch_count)
        if candidate_count < 1:
            raise ValueError("positive-stratified batch_count must be positive")
        constructed = construct(candidate_count)
        if constructed is None:
            raise ValueError(
                "requested batch_count cannot cover every unique sample"
            )
    index_batches, anchor_batches = constructed
    if set(index for batch in index_batches for index in batch) != set(
        range(len(samples))
    ):
        raise AssertionError("positive-stratified batching omitted a sample")
    for batch in index_batches:
        union = frozenset().union(*(coverage[index] for index in batch))
        if not requirements.issubset(union):
            raise AssertionError("positive-stratified batch lost a requirement")
    repeated_anchor_occurrences = sum(map(len, anchor_batches)) - len(
        set(index for batch in anchor_batches for index in batch)
    )
    proposal_batches = [
        [samples[index].proposal_sha256 for index in batch]
        for batch in index_batches
    ]
    metrics = {
        "policy": "deterministic_graph_positive_stratification_v1",
        "mode": mode,
        "seed": int(seed),
        "batch_count": len(index_batches),
        "batch_size_limit": int(batch_size),
        "minimum_batch_size": min(map(len, index_batches)),
        "maximum_batch_size": max(map(len, index_batches)),
        "unique_sample_count": len(samples),
        "positive_graph_count_by_view": {
            view: sum(view in views for views in positive_views)
            for view in VIEWS
        },
        "required_positive_strata": sorted(requirements),
        "all_batches_satisfy_positive_strata": True,
        "all_unique_samples_covered": True,
        "repeated_anchor_occurrences": repeated_anchor_occurrences,
        "batch_membership_sha256": hashlib.sha256(
            json.dumps(
                proposal_batches,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest(),
    }
    return _PositiveBatchPlan(
        batches=tuple(
            tuple(samples[index] for index in batch)
            for batch in index_batches
        ),
        metrics=metrics,
    )


def _threshold_logit(threshold: float) -> float:
    clipped = min(max(float(threshold), 1.0e-7), 1.0 - 1.0e-7)
    return math.log(clipped / (1.0 - clipped))


def source_positive_logit_retention_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    source_probabilities: torch.Tensor,
    *,
    threshold: float,
    logit_margin: float,
) -> torch.Tensor:
    """Penalize only the worst source-positive logit regression.

    This regularizer is intended only for provenance-locked generic TRAIN
    replay.  The maximum prevents one tail-positive regression from being
    diluted by additional easy positives, while the one-sided hinge leaves
    negatives and improving positive logits unconstrained.
    """

    if logits.shape != labels.shape or logits.shape != source_probabilities.shape:
        raise ValueError("retention logits, labels, and source scores must align")
    positives = labels >= 0.5
    if not bool(positives.any()):
        return logits.sum() * 0.0
    clipped_source = source_probabilities.detach().clamp(1.0e-7, 1.0 - 1.0e-7)
    source_floor = torch.logit(clipped_source[positives])
    threshold_floor = logits.new_full(
        source_floor.shape,
        _threshold_logit(float(threshold)) + float(logit_margin),
    )
    floor = torch.maximum(source_floor, threshold_floor)
    violations = torch.relu(floor - logits[positives])
    return torch.square(violations).max()


def _batch_objective(
    model,
    selected: Sequence[_MinedSample],
    thresholds: Mapping[str, float],
    config: ClosedLoopFineTuneConfig,
    device: torch.device,
    *,
    views: Sequence[str] = VIEWS,
    retain_source_positive_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    optimized_views = tuple(views)
    if not optimized_views:
        raise ValueError("batch objective requires a positive-supported view")
    if len(set(optimized_views)) != len(optimized_views) or any(
        view not in VIEWS for view in optimized_views
    ):
        raise ValueError("batch objective views must be unique known views")
    batch = collate_graphs([sample.graph for sample in selected]).to(device)
    source = {
        view: torch.cat(
            [sample.source_probabilities[view] for sample in selected]
        ).to(device)
        for view in VIEWS
    }
    occurrence = torch.cat(
        [
            torch.full(
                (int(sample.graph.receiver_mask.sum()),),
                math.sqrt(
                    min(
                        sample.occurrence_count,
                        config.occurrence_weight_cap,
                    )
                ),
                dtype=torch.float32,
            )
            for sample in selected
        ]
    ).to(device)

    classification_losses: list[torch.Tensor] = []
    hinge_losses: list[torch.Tensor] = []
    retention_losses: list[torch.Tensor] = []
    for view in optimized_views:
        logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
        labels = batch.labels[view][batch.receiver_mask]
        weights = fixed_node_weights(
            labels,
            source[view],
            threshold=float(thresholds[view]),
            config=config,
        ) * occurrence
        classification_losses.append(
            class_normalized_binary_loss(
                logits,
                labels,
                weights,
                positive_class_weight=config.positive_class_loss_weight,
                negative_class_weight=config.negative_class_loss_weight,
            )
        )
        positives = labels >= 0.5
        if bool(positives.any()):
            floor = (
                _threshold_logit(float(thresholds[view]))
                + config.positive_logit_margin
            )
            hinge_losses.append(
                torch.square(
                    torch.relu(float(floor) - logits[positives])
                ).mean()
            )
            if retain_source_positive_logits:
                retention_losses.append(
                    source_positive_logit_retention_loss(
                        logits,
                        labels,
                        source[view],
                        threshold=float(thresholds[view]),
                        logit_margin=config.positive_logit_margin,
                    )
                )
    classification = torch.stack(classification_losses).mean()
    hinge = (
        torch.stack(hinge_losses).mean()
        if hinge_losses
        else classification.new_zeros(())
    )
    retention = (
        torch.stack(retention_losses).mean()
        if retention_losses
        else classification.new_zeros(())
    )
    return classification, hinge, retention


def _train_epoch(
    model,
    samples: Sequence[_MinedSample],
    replay_samples: Sequence[_MinedSample],
    optimizer: torch.optim.Optimizer,
    thresholds: Mapping[str, float],
    config: ClosedLoopFineTuneConfig,
    device: torch.device,
    epoch: int,
) -> dict[str, object]:
    model.train()
    (
        closed_loop_views,
        closed_loop_support,
        replay_support,
    ) = _positive_supported_closed_loop_views(samples, replay_samples)
    total_loss = 0.0
    total_classification = 0.0
    total_hinge = 0.0
    total_source_positive_retention = 0.0
    total_closed_loop_classification = 0.0
    total_replay_classification = 0.0
    batches = 0
    closed_loop_seed = config.training_seed + epoch
    replay_seed = config.training_seed + 1_000_003 + epoch
    closed_loop_plan = _positive_stratified_batches(
        samples,
        config.batch_size,
        seed=closed_loop_seed,
        mode="closed_loop_agent_or_all",
    )
    replay_plan = _positive_stratified_batches(
        replay_samples,
        config.batch_size,
        seed=replay_seed,
        mode="every_positive_replay_view",
    )
    update_count = max(
        len(closed_loop_plan.batches),
        len(replay_plan.batches),
    )
    if len(closed_loop_plan.batches) != update_count:
        closed_loop_plan = _positive_stratified_batches(
            samples,
            config.batch_size,
            seed=closed_loop_seed,
            mode="closed_loop_agent_or_all",
            batch_count=update_count,
        )
    if len(replay_plan.batches) != update_count:
        replay_plan = _positive_stratified_batches(
            replay_samples,
            config.batch_size,
            seed=replay_seed,
            mode="every_positive_replay_view",
            batch_count=update_count,
        )
    for selected, replay_selected in zip(
        closed_loop_plan.batches,
        replay_plan.batches,
    ):
        optimizer.zero_grad(set_to_none=True)
        (
            closed_loop_classification,
            closed_loop_hinge,
            closed_loop_retention,
        ) = _batch_objective(
            model,
            selected,
            thresholds,
            config,
            device,
            views=closed_loop_views,
        )
        replay_classification, replay_hinge, replay_retention = _batch_objective(
            model,
            replay_selected,
            thresholds,
            config,
            device,
            retain_source_positive_logits=True,
        )
        if float(closed_loop_retention.detach()) != 0.0:
            raise AssertionError("source retention must be TRAIN-replay-only")
        stream_denominator = 1.0 + config.generic_replay_loss_weight
        classification = (
            closed_loop_classification
            + config.generic_replay_loss_weight * replay_classification
        ) / stream_denominator
        hinge = (
            closed_loop_hinge
            + config.generic_replay_loss_weight * replay_hinge
        ) / stream_denominator
        loss = (
            classification
            + config.positive_hinge_weight * hinge
            + config.source_positive_retention_weight * replay_retention
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        total_loss += float(loss.detach())
        total_classification += float(classification.detach())
        total_hinge += float(hinge.detach())
        total_source_positive_retention += float(replay_retention.detach())
        total_closed_loop_classification += float(
            closed_loop_classification.detach()
        )
        total_replay_classification += float(replay_classification.detach())
        batches += 1
    denominator = max(batches, 1)
    return {
        "loss": total_loss / denominator,
        "classification_loss": total_classification / denominator,
        "positive_hinge_loss": total_hinge / denominator,
        "source_positive_logit_retention_loss": (
            total_source_positive_retention / denominator
        ),
        "closed_loop_classification_loss": (
            total_closed_loop_classification / denominator
        ),
        "generic_train_replay_classification_loss": (
            total_replay_classification / denominator
        ),
        "view_support": {
            "closed_loop": closed_loop_support,
            "generic_train_replay": replay_support,
            "closed_loop_optimized_views": list(closed_loop_views),
            "closed_loop_skipped_views": [
                view for view in VIEWS if view not in closed_loop_views
            ],
            "skip_policy": (
                "a_closed_loop_view_without_any_exact_positive_is_trained_"
                "only_by_positive_bearing_generic_train_replay"
            ),
        },
        "positive_stratified_batching": {
            "paired_update_count": batches,
            "closed_loop": closed_loop_plan.metrics,
            "generic_train_replay": replay_plan.metrics,
        },
    }


@torch.no_grad()
def _evaluate(
    model,
    samples: Sequence[_MinedSample],
    thresholds: Mapping[str, float],
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    probabilities: dict[str, list[torch.Tensor]] = {view: [] for view in VIEWS}
    labels: dict[str, list[torch.Tensor]] = {view: [] for view in VIEWS}
    for selected in _batches(samples, batch_size, seed=None):
        batch = collate_graphs([sample.graph for sample in selected]).to(device)
        for view in VIEWS:
            logits = model(batch.x, batch.edges[view])[batch.receiver_mask]
            probabilities[view].append(torch.sigmoid(logits).cpu())
            labels[view].append(batch.labels[view][batch.receiver_mask].cpu())
    report: dict[str, object] = {}
    for view in VIEWS:
        probability = torch.cat(probabilities[view])
        truth = torch.cat(labels[view]).bool()
        predicted = probability >= float(thresholds[view])
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        tn = int((~predicted & ~truth).sum())
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 1.0
        report[view] = {
            "threshold": float(thresholds[view]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "positive_nodes": int(truth.sum()),
            "negative_nodes": int((~truth).sum()),
            "mean_probability_on_exact_safe": (
                float(probability[~truth].mean()) if bool((~truth).any()) else 0.0
            ),
        }
    return report


def _selection_key(
    dev_report: Mapping[str, object],
    source_dev_report: Mapping[str, object],
    calibration_report: Mapping[str, object],
    source_calibration_report: Mapping[str, object],
    calibration_at_original_source_thresholds: Mapping[str, object],
    maximum_recall_drop: float,
) -> tuple[int, int, int, float, float]:
    dev_recalls = [
        float(dev_report[view]["recall"]) for view in VIEWS  # type: ignore[index]
    ]
    source_dev_recalls = [
        float(source_dev_report[view]["recall"]) for view in VIEWS  # type: ignore[index]
    ]
    calibration_recalls = [
        float(calibration_report[view]["recall"]) for view in VIEWS  # type: ignore[index]
    ]
    source_calibration_recalls = [
        float(source_calibration_report[view]["recall"])  # type: ignore[index]
        for view in VIEWS
    ]
    dev_eligible = all(
        recall + float(maximum_recall_drop) + 1.0e-12 >= source
        for recall, source in zip(dev_recalls, source_dev_recalls)
    )
    calibration_eligible = all(
        recall + float(maximum_recall_drop) + 1.0e-12 >= source
        for recall, source in zip(
            calibration_recalls, source_calibration_recalls
        )
    )
    original_source_threshold_eligible = all(
        int(calibration_at_original_source_thresholds[view]["fn"]) == 0  # type: ignore[index]
        for view in VIEWS
    )
    development_false_positives = sum(
        int(dev_report[view]["fp"]) for view in VIEWS  # type: ignore[index]
    )
    calibration_false_positives = sum(
        int(calibration_report[view]["fp"])  # type: ignore[index]
        for view in VIEWS
    )
    mean_safe_probability = sum(
        float(dev_report[view]["mean_probability_on_exact_safe"])  # type: ignore[index]
        for view in VIEWS
    ) / len(VIEWS)
    return (
        int(
            dev_eligible
            and calibration_eligible
            and original_source_threshold_eligible
        ),
        -development_false_positives,
        -calibration_false_positives,
        min((*dev_recalls, *calibration_recalls)),
        -mean_safe_probability,
    )


def _reconstruct_source_calibration(
    source_checkpoint: Path,
    source_payload: Mapping[str, object],
) -> tuple[list[GraphSample], dict[str, object], dict[str, object]]:
    """Rebuild and verify only the source run's calibration provenance."""

    metadata = source_payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("source checkpoint metadata is missing")
    raw_config = metadata.get("dataset_config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("source checkpoint dataset_config is missing")
    raw_fractions = raw_config.get("fractions")
    if not isinstance(raw_fractions, Mapping):
        raise ValueError("source checkpoint split fractions are missing")
    config = _dataset_config(source_payload)
    manifest_name = metadata.get("dataset_manifest")
    manifest_sha256 = str(metadata.get("dataset_manifest_sha256", ""))
    if not isinstance(manifest_name, str) or not manifest_sha256:
        raise ValueError("source dataset manifest provenance is missing")
    manifest_path = source_checkpoint.parent / manifest_name
    recorded_manifest = json.loads(
        manifest_path.resolve(strict=True).read_text(encoding="utf-8")
    )
    if not isinstance(recorded_manifest, Mapping):
        raise ValueError("source dataset manifest must contain an object")
    _verify_manifest(recorded_manifest)
    if str(recorded_manifest.get("manifest_sha256")) != manifest_sha256:
        raise ValueError("source dataset manifest metadata mismatch")
    if recorded_manifest.get("dataset_contract_id") != metadata.get(
        "dataset_contract_id"
    ):
        raise ValueError("source checkpoint and dataset contracts disagree")
    if recorded_manifest.get("graph_contract_id") != GRAPH_CONTRACT_ID:
        raise ValueError("source calibration graph contract mismatch")
    expected_config = {
        **asdict(config),
        "fractions": asdict(config.fractions),
    }
    if recorded_manifest.get("config") != expected_config:
        raise ValueError("source checkpoint and dataset configurations disagree")
    calibration_graphs, group_ids, scene_hashes = _calibration_graphs(
        recorded_manifest,
        config,
    )
    provenance = {
        "dataset_contract_id": metadata.get("dataset_contract_id"),
        "dataset_config": {
            **dict(raw_config),
            "fractions": dict(raw_fractions),
        },
        "dataset_manifest": manifest_name,
        "dataset_manifest_sha256": manifest_sha256,
        "dataset_manifest_file_sha256": sha256_file(manifest_path),
        "calibration_group_ids": group_ids,
        "calibration_scene_hashes": scene_hashes,
        "calibration_graph_count": len(calibration_graphs),
        "calibration_reconstruction": {
            "source_split": "calibration",
            "all_recorded_calibration_groups_generated": True,
            "purpose": "epoch_selection_and_post_selection_thresholds",
        },
    }
    return calibration_graphs, provenance, dict(recorded_manifest)


def _reconstruct_source_train_replay(
    manifest: Mapping[str, object],
    config: DatasetConfig,
    *,
    group_count: int,
    selection_seed: int,
) -> tuple[list[GraphSample], dict[str, object]]:
    """Regenerate a hash-selected subset of whole source TRAIN groups only."""

    _verify_manifest(manifest)
    if manifest.get("dataset_contract_id") != DATASET_CONTRACT_ID:
        raise ValueError("generic replay dataset contract mismatch")
    if manifest.get("graph_contract_id") != GRAPH_CONTRACT_ID:
        raise ValueError("generic replay graph contract mismatch")
    if manifest.get("generator_version") != GENERATOR_VERSION:
        raise ValueError("generic replay generator version mismatch")
    if manifest.get("split_version") != SPLIT_VERSION:
        raise ValueError("generic replay split version mismatch")
    expected_config = {
        **asdict(config),
        "fractions": asdict(config.fractions),
    }
    if manifest.get("config") != expected_config:
        raise ValueError("generic replay dataset configuration mismatch")
    records = manifest.get("groups")
    assignments = manifest.get("split_assignments")
    if not isinstance(records, list) or not isinstance(assignments, Mapping):
        raise ValueError("generic replay manifest group records are missing")
    expected_group_ids = [
        f"deployment-world-{index:06d}"
        for index in range(config.world_groups)
    ]
    expected_assignments = _split_assignments(
        expected_group_ids,
        config.split_seed,
        config.fractions,
    )
    if dict(assignments) != expected_assignments:
        raise ValueError("generic replay split assignments drifted")

    by_id: dict[str, Mapping[str, object]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("generic replay group record must be an object")
        group_id = str(record.get("group_id", ""))
        if group_id in by_id:
            raise ValueError(f"duplicate generic replay group: {group_id}")
        if group_id not in expected_assignments:
            raise ValueError(f"unknown generic replay group: {group_id}")
        if record.get("split") != expected_assignments[group_id]:
            raise ValueError(f"recorded split drifted for {group_id}")
        by_id[group_id] = record
    if set(by_id) != set(expected_group_ids):
        raise ValueError("generic replay manifest group inventory drifted")

    train_records = [
        record for record in by_id.values() if record.get("split") == "train"
    ]
    requested = int(group_count)
    if requested < 1:
        raise ValueError("generic replay group_count must be positive")
    if requested > len(train_records):
        raise ValueError(
            "generic replay requested more groups than the source TRAIN split"
        )

    manifest_sha = str(manifest["manifest_sha256"])

    def rank(value: str) -> bytes:
        return hashlib.sha256(
            (
                f"{GENERIC_REPLAY_SELECTOR_VERSION}\0{manifest_sha}\0"
                f"{int(selection_seed)}\0{value}"
            ).encode("utf-8")
        ).digest()

    by_layout: dict[str, list[Mapping[str, object]]] = {}
    for record in train_records:
        by_layout.setdefault(str(record.get("layout_type", "")), []).append(
            record
        )
    if "" in by_layout:
        raise ValueError("generic replay group layout type is missing")
    layout_order = sorted(by_layout, key=lambda layout: rank(f"layout:{layout}"))
    for layout in layout_order:
        by_layout[layout].sort(
            key=lambda record: rank(f"group:{record['group_id']}")
        )
    selected_records: list[Mapping[str, object]] = []
    cursors = {layout: 0 for layout in layout_order}
    while len(selected_records) < requested:
        made_progress = False
        for layout in layout_order:
            cursor = cursors[layout]
            if cursor >= len(by_layout[layout]):
                continue
            selected_records.append(by_layout[layout][cursor])
            cursors[layout] += 1
            made_progress = True
            if len(selected_records) == requested:
                break
        if not made_progress:
            raise AssertionError("generic replay selector exhausted unexpectedly")

    graphs: list[GraphSample] = []
    selected_group_ids: list[str] = []
    selected_scene_hashes: list[str] = []
    proposal_hashes: list[str] = []
    label_hashes: list[str] = []
    selected_layouts: dict[str, int] = {}
    for record in selected_records:
        group_id = str(record["group_id"])
        prefix = "deployment-world-"
        if not group_id.startswith(prefix):
            raise ValueError(f"unsupported generic replay group id: {group_id}")
        suffix = group_id.removeprefix(prefix)
        if len(suffix) != 6 or not suffix.isdigit():
            raise ValueError(f"malformed generic replay group id: {group_id}")
        index = int(suffix)
        if not 0 <= index < config.world_groups:
            raise ValueError(f"generic replay group index is out of range: {group_id}")
        world = _build_world(index, config)
        if world.group_id != group_id:
            raise AssertionError("regenerated generic replay group id drift")
        expected_world_fields = {
            "seed": world.seed,
            "world_size": world.world_size,
            "agent_count": len(world.starts),
            "goal_count": len(world.goals),
            "obstacle_count": len(world.obstacles),
            "layout_type": world.layout_type,
        }
        if any(record.get(key) != value for key, value in expected_world_fields.items()):
            raise ValueError(f"regenerated world metadata drifted for {group_id}")
        expected_variants = list(VARIANTS[: config.proposals_per_group])
        if record.get("variants") != expected_variants:
            raise ValueError(f"generic replay variants drifted for {group_id}")
        scenes = _scenes_for_world(world, config.proposals_per_group)
        regenerated_hashes = [_sha256(_scene_payload(scene)) for scene in scenes]
        recorded_hashes = [str(value) for value in record.get("scene_sha256", [])]
        if regenerated_hashes != recorded_hashes:
            raise ValueError(f"generic replay scenes drifted for {group_id}")
        selected_group_ids.append(group_id)
        selected_scene_hashes.extend(regenerated_hashes)
        selected_layouts[world.layout_type] = (
            selected_layouts.get(world.layout_type, 0) + 1
        )
        for scene in scenes:
            graph = build_graph(scene)
            graphs.append(graph)
            proposal_hashes.append(_proposal_hash(graph))
            label_hashes.append(_label_hash(graph))

    provenance = {
        "selector_version": GENERIC_REPLAY_SELECTOR_VERSION,
        "selection_seed": int(selection_seed),
        "source_split": "train",
        "whole_world_groups": True,
        "selection_uses_model_outputs": False,
        "eligible_train_group_count": len(train_records),
        "requested_group_count": requested,
        "selected_group_count": len(selected_group_ids),
        "selected_graph_count": len(graphs),
        "selected_group_ids": selected_group_ids,
        "selected_layout_counts": dict(sorted(selected_layouts.items())),
        "selected_group_ids_sha256": hashlib.sha256(
            "\0".join(selected_group_ids).encode("utf-8")
        ).hexdigest(),
        "selected_scene_hashes": selected_scene_hashes,
        "proposal_hashes": proposal_hashes,
        "exact_label_hashes": label_hashes,
        "unselected_train_groups_generated": False,
        "validation_groups_generated": False,
        "calibration_groups_generated_for_replay": False,
        "test_groups_generated": False,
    }
    return graphs, provenance


@torch.no_grad()
def _generic_replay_samples(
    model,
    graphs: Sequence[GraphSample],
    device: torch.device,
) -> list[_MinedSample]:
    """Attach frozen-source probabilities to exact generic TRAIN graphs."""

    model.eval()
    samples: list[_MinedSample] = []
    for graph in graphs:
        receiver_mask = graph.receiver_mask.to(device)
        source_probabilities = {
            view: torch.sigmoid(
                model(
                    graph.x.to(device),
                    graph.edges[view].to(device),
                )[receiver_mask]
            ).detach().cpu()
            for view in VIEWS
        }
        samples.append(
            _MinedSample(
                graph=graph,
                source_probabilities=source_probabilities,
                occurrence_count=1,
                episode_index=-1,
                suite="source_generic_train_replay",
                proposal_sha256=_proposal_hash(graph),
            )
        )
    return samples


def _fresh_zero_fn_thresholds(
    model,
    calibration_graphs: Sequence[GraphSample],
    config: ClosedLoopFineTuneConfig,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, object]]:
    outputs = collect_outputs(
        model,
        calibration_graphs,
        config.batch_size,
        device,
    )
    thresholds: dict[str, float] = {}
    reports: dict[str, object] = {}
    for view in VIEWS:
        threshold, report = zero_false_negative_threshold(*outputs[view])
        thresholds[view] = threshold
        reports[view] = report
    return thresholds, reports


def run_closed_loop_finetune(
    *,
    mining_manifest: Path,
    source_checkpoint: Path,
    output_directory: Path,
    config: ClosedLoopFineTuneConfig = ClosedLoopFineTuneConfig(),
) -> dict[str, object]:
    """Fine-tune on dev proposals and recalibrate on the source cal split."""

    _validate_config(config)
    output = output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    source = source_checkpoint.expanduser().resolve(strict=True)
    mining_path = mining_manifest.expanduser().resolve(strict=True)
    mining, raw_records = load_mined_dataset(mining_path)
    if str(mining["source_checkpoint_sha256"]) != sha256_file(source):
        raise ValueError("fine-tuning source differs from mining source")
    samples = _load_samples(raw_records)
    training = [
        sample
        for sample in samples
        if sample.episode_index in TRAIN_EPISODE_INDICES
    ]
    validation = [
        sample
        for sample in samples
        if sample.episode_index in VALIDATION_EPISODE_INDICES
    ]
    if not training or not validation:
        raise ValueError("both dev-train and dev-validation proposals are required")
    if any(sample.episode_index >= 5 for sample in samples):
        raise ValueError("held-out proposal use is forbidden")

    started = time.perf_counter()
    torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.training_seed)
    np.random.seed(config.training_seed)
    random.seed(config.training_seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(config.device)
    model, source_payload = load_source_checkpoint(source, device)
    checkpoint_thresholds = source_payload.get("thresholds")
    if not isinstance(checkpoint_thresholds, Mapping):
        raise ValueError("source checkpoint thresholds are missing")
    mined_thresholds = mining.get("source_thresholds")
    if not isinstance(mined_thresholds, Mapping):
        raise ValueError("mining manifest effective thresholds are missing")
    thresholds = {view: float(mined_thresholds[view]) for view in VIEWS}
    (
        source_calibration_graphs,
        source_dataset_provenance,
        source_dataset_manifest,
    ) = (
        _reconstruct_source_calibration(source, source_payload)
    )
    source_train_replay_graphs, replay_provenance = (
        _reconstruct_source_train_replay(
            source_dataset_manifest,
            _dataset_config(source_payload),
            group_count=config.generic_train_replay_groups,
            selection_seed=config.training_seed,
        )
    )
    replay_samples = _generic_replay_samples(
        model,
        source_train_replay_graphs,
        device,
    )
    source_dataset_provenance.update(
        {
            "generated_source_split_roles": [
                "calibration_full",
                "train_replay_subset",
            ],
            "generic_train_replay": replay_provenance,
            "source_split_usage": {
                "train": "deterministic_whole_group_replay_subset_only",
                "validation": "unused",
                "calibration": (
                    "epoch_selection_and_post_selection_thresholding"
                ),
                "test": "unused",
            },
            "full_train_split_generated": False,
            "validation_split_generated": False,
            "test_split_generated": False,
        }
    )
    calibration_samples = [
        _MinedSample(
            graph=graph,
            source_probabilities={
                view: torch.empty(int(graph.receiver_mask.sum()))
                for view in VIEWS
            },
            occurrence_count=1,
            episode_index=-1,
            suite="source_generic_calibration",
            proposal_sha256="not_mined",
        )
        for graph in source_calibration_graphs
    ]

    source_validation_at_mining_thresholds = _evaluate(
        model, validation, thresholds, config.batch_size, device
    )
    source_calibration_at_mining_thresholds = _evaluate(
        model, calibration_samples, thresholds, config.batch_size, device
    )
    (
        source_selection_thresholds,
        source_calibration_at_selection_thresholds,
    ) = _fresh_zero_fn_thresholds(
        model,
        source_calibration_graphs,
        config,
        device,
    )
    if any(
        not math.isclose(
            float(source_selection_thresholds[view]),
            float(checkpoint_thresholds[view]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        for view in VIEWS
    ):
        raise ValueError(
            "reconstructed source zero-FN thresholds do not match checkpoint"
        )
    source_validation_at_selection_thresholds = _evaluate(
        model,
        validation,
        source_selection_thresholds,
        config.batch_size,
        device,
    )
    best_key = _selection_key(
        source_validation_at_selection_thresholds,
        source_validation_at_selection_thresholds,
        source_calibration_at_selection_thresholds,
        source_calibration_at_selection_thresholds,
        source_calibration_at_selection_thresholds,
        config.maximum_validation_recall_drop,
    )
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_thresholds = dict(source_selection_thresholds)
    history: list[dict[str, object]] = [
        {
            "epoch": 0,
            "role": "unchanged_source_baseline",
            "selection_thresholds": source_selection_thresholds,
            "validation_at_selection_thresholds": (
                source_validation_at_selection_thresholds
            ),
            "calibration_at_selection_thresholds": (
                source_calibration_at_selection_thresholds
            ),
            "calibration_at_original_source_thresholds": (
                source_calibration_at_selection_thresholds
            ),
            "original_source_threshold_zero_fn_eligible": True,
            "diagnostic_at_mining_thresholds": {
                "validation": source_validation_at_mining_thresholds,
                "calibration": source_calibration_at_mining_thresholds,
            },
            "selection_key": list(best_key),
        }
    ]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    for epoch in range(1, config.epochs + 1):
        losses = _train_epoch(
            model,
            training,
            replay_samples,
            optimizer,
            thresholds,
            config,
            device,
            epoch,
        )
        validation_at_mining_thresholds = _evaluate(
            model, validation, thresholds, config.batch_size, device
        )
        calibration_at_mining_thresholds = _evaluate(
            model,
            calibration_samples,
            thresholds,
            config.batch_size,
            device,
        )
        calibration_at_original_source_thresholds = _evaluate(
            model,
            calibration_samples,
            source_selection_thresholds,
            config.batch_size,
            device,
        )
        epoch_thresholds, calibration_at_epoch_thresholds = (
            _fresh_zero_fn_thresholds(
                model,
                source_calibration_graphs,
                config,
                device,
            )
        )
        validation_at_epoch_thresholds = _evaluate(
            model,
            validation,
            epoch_thresholds,
            config.batch_size,
            device,
        )
        key = _selection_key(
            validation_at_epoch_thresholds,
            source_validation_at_selection_thresholds,
            calibration_at_epoch_thresholds,
            source_calibration_at_selection_thresholds,
            calibration_at_original_source_thresholds,
            config.maximum_validation_recall_drop,
        )
        original_source_threshold_zero_fn_eligible = all(
            int(calibration_at_original_source_thresholds[view]["fn"]) == 0
            for view in VIEWS
        )
        history.append(
            {
                "epoch": epoch,
                "training": losses,
                "selection_thresholds": epoch_thresholds,
                "validation_at_selection_thresholds": (
                    validation_at_epoch_thresholds
                ),
                "calibration_at_selection_thresholds": (
                    calibration_at_epoch_thresholds
                ),
                "calibration_at_original_source_thresholds": (
                    calibration_at_original_source_thresholds
                ),
                "original_source_threshold_zero_fn_eligible": (
                    original_source_threshold_zero_fn_eligible
                ),
                "diagnostic_at_mining_thresholds": {
                    "validation": validation_at_mining_thresholds,
                    "calibration": calibration_at_mining_thresholds,
                },
                "selection_key": list(key),
            }
        )
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = dict(epoch_thresholds)
    model.load_state_dict(best_state)
    selected_validation_at_mining_thresholds = _evaluate(
        model, validation, thresholds, config.batch_size, device
    )
    selected_calibration_at_mining_thresholds = _evaluate(
        model,
        calibration_samples,
        thresholds,
        config.batch_size,
        device,
    )
    selected_calibration_at_original_source_thresholds = _evaluate(
        model,
        calibration_samples,
        source_selection_thresholds,
        config.batch_size,
        device,
    )
    if any(
        int(selected_calibration_at_original_source_thresholds[view]["fn"]) != 0
        for view in VIEWS
    ):
        raise RuntimeError(
            "selected epoch violates original source-threshold zero-FN guard"
        )
    calibrated_thresholds, fresh_calibration_report = (
        _fresh_zero_fn_thresholds(
            model,
            source_calibration_graphs,
            config,
            device,
        )
    )
    if any(
        not math.isclose(
            float(calibrated_thresholds[view]),
            float(best_thresholds[view]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        for view in VIEWS
    ):
        raise RuntimeError("selected epoch threshold reconstruction drifted")
    selected_validation_at_selection_thresholds = _evaluate(
        model,
        validation,
        calibrated_thresholds,
        config.batch_size,
        device,
    )
    calibration_comparison = {
        view: {
            "source_pair_at_its_zero_fn_threshold": {
                "threshold": float(source_selection_thresholds[view]),
                "fp": int(
                    source_calibration_at_selection_thresholds[view]["fp"]  # type: ignore[index]
                ),
                "fn": int(
                    source_calibration_at_selection_thresholds[view]["fn"]  # type: ignore[index]
                ),
            },
            "selected_pair_at_its_zero_fn_threshold": {
                "threshold": float(calibrated_thresholds[view]),
                "fp": int(fresh_calibration_report[view]["fp"]),  # type: ignore[index]
                "fn": int(fresh_calibration_report[view]["fn"]),  # type: ignore[index]
            },
            "selected_weights_at_original_mining_threshold": {
                "threshold": float(thresholds[view]),
                "fp": int(
                    selected_calibration_at_mining_thresholds[view]["fp"]  # type: ignore[index]
                ),
                "fn": int(
                    selected_calibration_at_mining_thresholds[view]["fn"]  # type: ignore[index]
                ),
            },
            "selected_weights_at_original_source_threshold": {
                "threshold": float(source_selection_thresholds[view]),
                "fp": int(
                    selected_calibration_at_original_source_thresholds[view]["fp"]  # type: ignore[index]
                ),
                "fn": int(
                    selected_calibration_at_original_source_thresholds[view]["fn"]  # type: ignore[index]
                ),
            },
        }
        for view in VIEWS
    }
    _write_json_atomic(
        output / "calibration.json",
        {
            "policy": (
                "epochwise_weight_threshold_pair_selection__thresholds_"
                "fit_only_on_source_calibration__epoch_selected_on_dev"
            ),
            "source_dataset_provenance": source_dataset_provenance,
            "mining_runtime_thresholds_for_diagnostics_only": thresholds,
            "source_pair_zero_fn_thresholds": source_selection_thresholds,
            "selected_pair_zero_fn_thresholds": calibrated_thresholds,
            "comparison": calibration_comparison,
            "selected_pair_calibration_views": fresh_calibration_report,
            "selected_weights_at_original_source_thresholds": (
                selected_calibration_at_original_source_thresholds
            ),
        },
    )
    copied_dataset_manifest_name = "source_dataset_manifest.json"
    _write_json_atomic(
        output / copied_dataset_manifest_name,
        source_dataset_manifest,
    )

    checkpoint_path = output / "closed_loop_swept_raw7_mh4.pt"
    checkpoint_payload = {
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
        "thresholds": calibrated_thresholds,
        "metadata": {
            "training_lineage": (
                "closed_loop_dev_hard_negative_with_generic_train_replay_"
                "positive_support_guard_source_logit_retention_and_"
                "original_threshold_eligibility_v6"
            ),
            "training_contract_id": TRAINING_CONTRACT_ID,
            "parent_dataset_contract_id": DATASET_CONTRACT_ID,
            "dataset_contract_id": source_dataset_provenance[
                "dataset_contract_id"
            ],
            "dataset_config": source_dataset_provenance["dataset_config"],
            "dataset_manifest": copied_dataset_manifest_name,
            "dataset_manifest_sha256": source_dataset_provenance[
                "dataset_manifest_sha256"
            ],
            "mining_contract_id": MINING_CONTRACT_ID,
            "mining_manifest_sha256": str(mining["manifest_sha256"]),
            "mined_proposals_file_sha256": str(
                mining["mined_proposals_file_sha256"]
            ),
            "source_checkpoint_sha256": sha256_file(source),
            "source_model_contract_id": source_payload["model_contract_id"],
            "source_graph_contract_id": source_payload["graph_contract_id"],
            "source_geometry_contract_id": source_payload[
                "geometry_contract_id"
            ],
            "source_dataset_provenance": source_dataset_provenance,
            "data_usage": {
                "suites": sorted({sample.suite for sample in samples}),
                "training_episode_indices_per_suite": list(
                    TRAIN_EPISODE_INDICES
                ),
                "validation_episode_indices_per_suite": list(
                    VALIDATION_EPISODE_INDICES
                ),
                "held_out_episode_indices_used": [],
                "maximum_episode_index_used": max(
                    sample.episode_index for sample in samples
                ),
                "proposal_hashes": sorted(
                    sample.proposal_sha256 for sample in samples
                ),
                "generic_train_replay": replay_provenance,
            },
            "loss_contract": {
                "dynamic_pos_weight": False,
                "reason": (
                    "negatives/positives pos_weight equalizes aggregate class "
                    "mass, so adding negatives increases positive weight and "
                    "partly cancels their intended pressure"
                ),
                "explicit_fixed_node_weights": {
                    "hard_false_positive": config.hard_false_positive_weight,
                    "ordinary_negative": config.ordinary_negative_weight,
                    "positive": config.positive_weight,
                    "false_negative": config.false_negative_weight,
                },
                "per_view_class_normalization": {
                    "positive_class_weight": (
                        config.positive_class_loss_weight
                    ),
                    "negative_class_weight": (
                        config.negative_class_loss_weight
                    ),
                    "normalization": (
                        "independent_weighted_mean_within_positive_and_"
                        "negative_classes_before_class_weighted_average"
                    ),
                    "guarantee": (
                        "hard_negative_count_cannot_change_negative_to_"
                        "positive_class_mass"
                    ),
                },
                "stream_mixture": {
                    "closed_loop_weight": 1.0,
                    "generic_train_replay_weight": (
                        config.generic_replay_loss_weight
                    ),
                    "generic_train_replay_groups": (
                        config.generic_train_replay_groups
                    ),
                },
                "positive_stratified_batching": {
                    "policy": (
                        "deterministic_graph_positive_stratification_v1"
                    ),
                    "closed_loop_requirement": (
                        "every_update_contains_a_graph_with_an_agent_or_"
                        "all_view_exact_positive"
                    ),
                    "generic_train_replay_requirement": (
                        "every_paired_update_contains_graphs_covering_every_"
                        "positive_bearing_replay_view"
                    ),
                    "obstacle_positive_replay_required_when_present": True,
                    "controller_held_out_data_used": False,
                },
                "positive_threshold_hinge": {
                    "weight": config.positive_hinge_weight,
                    "logit_margin": config.positive_logit_margin,
                    "purpose": "retain exact-positive recall at frozen thresholds",
                },
                "closed_loop_view_support_guard": {
                    "policy": (
                        "skip_negative_only_closed_loop_views_and_retain_their_"
                        "positive_bearing_generic_train_replay_objective"
                    ),
                    "purpose": (
                        "prevent_an_unidentifiable_negative_only_controller_"
                        "view_from_collapsing_its_zero_fn_threshold"
                    ),
                },
                "source_positive_logit_retention": {
                    "weight": config.source_positive_retention_weight,
                    "data": "provenance_locked_generic_TRAIN_replay_only",
                    "direction": "one_sided_no_positive_logit_regression",
                    "aggregation": "worst_positive_per_view_then_mean_views",
                    "floor": (
                        "max_frozen_source_positive_logit_and_original_"
                        "threshold_plus_margin"
                    ),
                    "negative_logits_constrained": False,
                },
            },
            "mining_runtime_thresholds_used_for_loss": thresholds,
            "thresholds_calibrated_per_epoch_before_selection": True,
            "epoch_selection_policy": {
                "threshold_fit_split": "source_generic_calibration",
                "threshold_rule": (
                    "highest_empirical_per_view_threshold_with_zero_"
                    "calibration_false_negatives"
                ),
                "epoch_selection_split": (
                    "locked_controller_development_episode_index_4"
                ),
                "selection_unit": "model_weights_and_thresholds_together",
                "development_recall_floor": (
                    "unchanged_source_weights_with_the_same_zero_fn_"
                    "calibration_policy"
                ),
                "original_source_threshold_eligibility": (
                    "every_source_calibration_view_must_retain_zero_false_"
                    "negatives_at_the_original_source_threshold"
                ),
                "epoch_zero_fallback": True,
                "mining_thresholds_used_for_selection": False,
            },
            "selected_pair_thresholds": calibrated_thresholds,
            "selected_epoch": best_epoch,
            "test_or_held_out_benchmark_used": False,
        },
    }
    if count_trainable_parameters(model) != CANONICAL_PARAMETER_COUNT:
        raise RuntimeError("raw7 four-head architecture parameter count drift")
    _save_checkpoint_atomic(checkpoint_path, checkpoint_payload)

    history_payload = {
        "training_contract_id": TRAINING_CONTRACT_ID,
        "config": asdict(config),
        "training_unique_proposals": len(training),
        "validation_unique_proposals": len(validation),
        "generic_train_replay_graphs": len(replay_samples),
        "generic_train_replay": replay_provenance,
        "mining_runtime_thresholds": thresholds,
        "source_pair_thresholds": source_selection_thresholds,
        "selected_pair_thresholds": calibrated_thresholds,
        "training_batching_contract": (
            "deterministic_graph_positive_stratification_v1"
        ),
        "source_validation_at_selection_thresholds": (
            source_validation_at_selection_thresholds
        ),
        "selected_validation_at_selection_thresholds": (
            selected_validation_at_selection_thresholds
        ),
        "source_validation_at_mining_thresholds_diagnostic": (
            source_validation_at_mining_thresholds
        ),
        "selected_validation_at_mining_thresholds_diagnostic": (
            selected_validation_at_mining_thresholds
        ),
        "source_calibration_at_selection_thresholds": (
            source_calibration_at_selection_thresholds
        ),
        "selected_calibration_at_selection_thresholds": (
            fresh_calibration_report
        ),
        "selected_calibration_at_original_source_thresholds": (
            selected_calibration_at_original_source_thresholds
        ),
        "source_calibration_at_mining_thresholds_diagnostic": (
            source_calibration_at_mining_thresholds
        ),
        "selected_calibration_at_mining_thresholds_diagnostic": (
            selected_calibration_at_mining_thresholds
        ),
        "calibration_fp_fn_comparison": calibration_comparison,
        "source_dataset_provenance": source_dataset_provenance,
        "selected_epoch": best_epoch,
        "selected_key": list(best_key),
        "epochs": history,
    }
    _write_json_atomic(output / "fine_tuning_history.json", history_payload)
    summary = {
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(source),
        "mining_manifest_sha256": str(mining["manifest_sha256"]),
        "parameter_count": count_trainable_parameters(model),
        "selected_epoch": best_epoch,
        "mining_runtime_thresholds": thresholds,
        "source_pair_thresholds": source_selection_thresholds,
        "selected_pair_thresholds": calibrated_thresholds,
        "training_batching_contract": (
            "deterministic_graph_positive_stratification_v1"
        ),
        "source_validation_at_selection_thresholds": (
            source_validation_at_selection_thresholds
        ),
        "selected_validation_at_selection_thresholds": (
            selected_validation_at_selection_thresholds
        ),
        "source_validation_at_mining_thresholds_diagnostic": (
            source_validation_at_mining_thresholds
        ),
        "selected_validation_at_mining_thresholds_diagnostic": (
            selected_validation_at_mining_thresholds
        ),
        "selected_calibration_at_selection_thresholds": (
            fresh_calibration_report
        ),
        "selected_calibration_at_original_source_thresholds": (
            selected_calibration_at_original_source_thresholds
        ),
        "calibration_fp_fn_comparison": calibration_comparison,
        "source_dataset_provenance": source_dataset_provenance,
        "generic_train_replay_graphs": len(replay_samples),
        "generic_train_replay": replay_provenance,
        "held_out_episode_indices_used": [],
        "runtime_seconds": time.perf_counter() - started,
    }
    _write_json_atomic(output / "run_summary.json", summary)
    return summary


__all__ = [
    "ClosedLoopFineTuneConfig",
    "class_normalized_binary_loss",
    "fixed_node_weights",
    "run_closed_loop_finetune",
]
