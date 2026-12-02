from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import softmax

from .checkpoint import load_multihead_checkpoint
from .config import (
    AGENT_CASE_NAMES,
    BEST_CHECKPOINT,
    BOUNDARY_TEST_PATH,
    EVALUATION_DIR,
    FRESH_GOAL_TEST_PATH,
    OBSTACLE_CASE_NAMES,
    RANDOM_TEST_PATH,
    resolve_experiment_output,
)
from .metrics import metrics_from_tensors


DEFAULT_CHECKPOINT = BEST_CHECKPOINT
DEFAULT_OUTPUT = EVALUATION_DIR / "attention_interpretation.json"

CORRECTNESS_NAMES = ("true_negative", "false_positive", "false_negative", "true_positive")
TARGET_INTERACTION_NAMES = ("none", "agent_agent", "agent_obstacle", "mixed")
EDGE_INTERACTION_NAMES = ("agent_agent", "agent_obstacle")
GEOMETRY_BINS = (
    (-math.inf, 0.0, "collision"),
    (0.0, 0.05, "clear_0_to_0.05"),
    (0.05, 0.20, "clear_0.05_to_0.20"),
    (0.20, 1.00, "clear_0.20_to_1.00"),
    (1.00, 3.00, "clear_1.00_to_3.00"),
    (3.00, math.inf, "clear_over_3.00"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interpret held-out multi-head attention using exact endpoint labels "
            "and post-hoc geometry. Geometry is never passed to the model."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--target-test", type=Path, default=BOUNDARY_TEST_PATH)
    parser.add_argument("--random-test", type=Path, default=RANDOM_TEST_PATH)
    parser.add_argument("--fresh-goal-test", type=Path, default=FRESH_GOAL_TEST_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _describe(values: torch.Tensor) -> Dict[str, float | int | None]:
    values = values.detach().cpu().double().reshape(-1)
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "median": None,
            "p90": None,
            "max": None,
        }
    quantiles = torch.quantile(
        values,
        torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64),
    )
    return {
        "count": int(values.numel()),
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "min": float(values.min()),
        "p10": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "max": float(values.max()),
    }


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left = left.detach().cpu().double().reshape(-1)
    right = right.detach().cpu().double().reshape(-1)
    valid = torch.isfinite(left) & torch.isfinite(right)
    left = left[valid]
    right = right[valid]
    if left.numel() < 2:
        return None
    left = left - left.mean()
    right = right - right.mean()
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if float(denominator) <= 0.0:
        return 0.0
    return float(torch.dot(left, right) / denominator)


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Return one-based average ranks, including deterministic tie handling."""
    values = values.detach().cpu().double().reshape(-1)
    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    ranks = torch.empty_like(values)
    if values.numel() == 0:
        return ranks

    starts = torch.cat(
        (
            torch.tensor([0], dtype=torch.long),
            torch.nonzero(sorted_values[1:] != sorted_values[:-1], as_tuple=False).view(-1)
            + 1,
        )
    )
    stops = torch.cat((starts[1:], torch.tensor([values.numel()], dtype=torch.long)))
    for start, stop in zip(starts.tolist(), stops.tolist()):
        average = 0.5 * ((start + 1) + stop)
        ranks[order[start:stop]] = average
    return ranks


def _spearman(
    left: torch.Tensor,
    right: torch.Tensor,
    max_observations: int = 200_000,
) -> tuple[float | None, int]:
    left = left.detach().cpu().double().reshape(-1)
    right = right.detach().cpu().double().reshape(-1)
    valid = torch.isfinite(left) & torch.isfinite(right)
    left = left[valid]
    right = right[valid]
    if left.numel() > max_observations:
        # Evenly spaced deterministic sampling preserves coverage and reproducibility.
        indices = torch.linspace(
            0,
            left.numel() - 1,
            max_observations,
            dtype=torch.float64,
        ).long()
        left = left[indices]
        right = right[indices]
    return _pearson(_average_ranks(left), _average_ranks(right)), int(left.numel())


def _segment_sum(values: torch.Tensor, destination: torch.Tensor, nodes: int) -> torch.Tensor:
    output_shape = (nodes, *values.shape[1:])
    output = torch.zeros(output_shape, dtype=values.dtype, device=values.device)
    output.index_add_(0, destination, values)
    return output


def _segment_max(values: torch.Tensor, destination: torch.Tensor, nodes: int) -> torch.Tensor:
    output_shape = (nodes, *values.shape[1:])
    output = torch.full(
        output_shape,
        -torch.inf,
        dtype=values.dtype,
        device=values.device,
    )
    expanded_destination = destination.view(-1, *([1] * (values.ndim - 1))).expand_as(values)
    output.scatter_reduce_(0, expanded_destination, values, reduce="amax", include_self=True)
    return output


def _segment_min(values: torch.Tensor, destination: torch.Tensor, nodes: int) -> torch.Tensor:
    output_shape = (nodes, *values.shape[1:])
    output = torch.full(
        output_shape,
        torch.inf,
        dtype=values.dtype,
        device=values.device,
    )
    expanded_destination = destination.view(-1, *([1] * (values.ndim - 1))).expand_as(values)
    output.scatter_reduce_(0, expanded_destination, values, reduce="amin", include_self=True)
    return output


def _edge_geometry(x: torch.Tensor, edge_index: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute diagnostics from raw x after inference; none enter the model."""
    source, target = edge_index
    positions = x[:, :2]
    steps = x[:, 2:4] * x[:, 4:5]
    current_delta = positions[source] - positions[target]
    future_delta = (positions[source] + steps[source]) - (
        positions[target] + steps[target]
    )
    required = x[source, 5] + x[target, 5]
    source_is_obstacle = x[source, 6] > 0.5

    current_agent = torch.linalg.vector_norm(current_delta, dim=1) - required
    future_agent = torch.linalg.vector_norm(future_delta, dim=1) - required
    current_obstacle = (current_delta.abs() - required.unsqueeze(1)).amax(dim=1)
    future_obstacle = (future_delta.abs() - required.unsqueeze(1)).amax(dim=1)

    current_clearance = torch.where(source_is_obstacle, current_obstacle, current_agent)
    future_clearance = torch.where(source_is_obstacle, future_obstacle, future_agent)
    return {
        "source_is_obstacle": source_is_obstacle,
        "current_clearance": current_clearance,
        "future_clearance": future_clearance,
        "closing_amount": current_clearance - future_clearance,
        "responsible": future_clearance <= 0.0,
    }


def _forward_attention_interventions(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Keep learned messages fixed and alter only normalized attention weights."""
    source, target = edge_index
    pair_input = torch.cat((x[source], x[target]), dim=1)
    messages = [mlp(pair_input) for mlp in model.pair_message_mlps]
    attention = torch.stack(
        [softmax(mlp(pair_input).view(-1), target) for mlp in model.pair_attention_mlps],
        dim=1,
    )
    uniform = softmax(torch.zeros_like(target, dtype=x.dtype), target)

    attention_modes: Dict[str, torch.Tensor] = {
        "original": attention,
        "shared_mean_attention": attention.mean(dim=1, keepdim=True).expand_as(attention),
        "shared_head_0_attention": attention[:, :1].expand_as(attention),
        "all_uniform_attention": uniform.unsqueeze(1).expand_as(attention),
    }
    for head in range(model.num_heads):
        modified = attention.clone()
        modified[:, head] = uniform
        attention_modes[f"head_{head}_uniform_attention"] = modified

    logits: Dict[str, torch.Tensor] = {}
    self_embedding = model.node_encoder(x)
    for name, weights in attention_modes.items():
        aggregates = []
        for head, message in enumerate(messages):
            weighted = message * weights[:, head].unsqueeze(1)
            aggregates.append(_segment_sum(weighted, target, x.size(0)))
        mixed = torch.cat(aggregates, dim=1)
        updated = model.update_mlp(torch.cat((self_embedding, mixed), dim=1))
        hidden = model.norm(updated + self_embedding)
        logits[name] = model.classifier(hidden).view(-1)
    return logits, attention


def _cat(parts: Sequence[torch.Tensor], columns: int | None = None) -> torch.Tensor:
    if parts:
        return torch.cat(parts, dim=0)
    if columns is None:
        return torch.empty(0)
    return torch.empty((0, columns))


def _pairwise_head_summary(
    attention: torch.Tensor,
    top_source: torch.Tensor,
    moving_mask: torch.Tensor,
) -> Dict[str, object]:
    pairs = []
    for first in range(attention.size(1)):
        for second in range(first + 1, attention.size(1)):
            difference = (attention[:, first] - attention[:, second]).abs()
            pair_mask = moving_mask & (top_source[:, first] >= 0) & (top_source[:, second] >= 0)
            pairs.append(
                {
                    "head_a": first,
                    "head_b": second,
                    "attention_pearson": _pearson(attention[:, first], attention[:, second]),
                    "attention_mean_absolute_difference": float(difference.mean()),
                    "attention_max_absolute_difference": float(difference.max()),
                    "top_source_agreement_rate": float(
                        (top_source[pair_mask, first] == top_source[pair_mask, second])
                        .double()
                        .mean()
                    )
                    if bool(pair_mask.any())
                    else None,
                }
            )
    return {
        "pairs": pairs,
        "mean_attention_pearson": sum(float(pair["attention_pearson"]) for pair in pairs)
        / max(len(pairs), 1),
        "mean_attention_mad": sum(
            float(pair["attention_mean_absolute_difference"]) for pair in pairs
        )
        / max(len(pairs), 1),
        "mean_top_source_agreement_rate": sum(
            float(pair["top_source_agreement_rate"])
            for pair in pairs
            if pair["top_source_agreement_rate"] is not None
        )
        / max(sum(pair["top_source_agreement_rate"] is not None for pair in pairs), 1),
    }


def _metrics_with_deltas(
    probabilities: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    threshold: float,
) -> Dict[str, object]:
    original_probabilities = probabilities["original"]
    original_predictions = original_probabilities >= threshold
    original_metrics = metrics_from_tensors(original_probabilities, labels, threshold)
    output: Dict[str, object] = {}
    for name, values in probabilities.items():
        metrics = metrics_from_tensors(values, labels, threshold)
        decisions = values >= threshold
        output[name] = {
            "metrics": metrics,
            "delta_from_original": {
                metric: float(metrics[metric]) - float(original_metrics[metric])
                for metric in ("precision", "recall", "f1", "f2", "accuracy")
            },
            "probability_mean_absolute_change": float(
                (values - original_probabilities).abs().mean()
            ),
            "probability_max_absolute_change": float(
                (values - original_probabilities).abs().max()
            ),
            "decision_flip_count": int((decisions != original_predictions).sum()),
            "original_negative_to_positive": int(
                ((~original_predictions) & decisions).sum()
            ),
            "original_positive_to_negative": int(
                (original_predictions & (~decisions)).sum()
            ),
        }
    return output


def _geometry_summary(
    attention: torch.Tensor,
    current: torch.Tensor,
    future: torch.Tensor,
    closing: torch.Tensor,
    responsible: torch.Tensor,
) -> Dict[str, object]:
    per_head = []
    for head in range(attention.size(1)):
        future_spearman, future_sample = _spearman(attention[:, head], future)
        current_spearman, current_sample = _spearman(attention[:, head], current)
        closing_spearman, closing_sample = _spearman(attention[:, head], closing)
        per_head.append(
            {
                "head": head,
                "attention_vs_future_clearance": {
                    "pearson": _pearson(attention[:, head], future),
                    "spearman": future_spearman,
                    "spearman_observations": future_sample,
                },
                "attention_vs_current_clearance": {
                    "pearson": _pearson(attention[:, head], current),
                    "spearman": current_spearman,
                    "spearman_observations": current_sample,
                },
                "attention_vs_closing_amount": {
                    "pearson": _pearson(attention[:, head], closing),
                    "spearman": closing_spearman,
                    "spearman_observations": closing_sample,
                },
                "responsible_edge_attention": _describe(attention[responsible, head]),
                "nonresponsible_edge_attention": _describe(attention[~responsible, head]),
            }
        )

    bins = []
    for lower, upper, name in GEOMETRY_BINS:
        if math.isinf(lower):
            mask = future <= upper
        elif math.isinf(upper):
            mask = future > lower
        else:
            mask = (future > lower) & (future <= upper)
        bins.append(
            {
                "name": name,
                "lower_exclusive": _finite(lower),
                "upper_inclusive": _finite(upper),
                "edges": int(mask.sum()),
                "mean_attention_per_head": [
                    float(attention[mask, head].mean()) if bool(mask.any()) else None
                    for head in range(attention.size(1))
                ],
            }
        )
    return {
        "edges": int(attention.size(0)),
        "responsible_edges": int(responsible.sum()),
        "clearance_definition": (
            "Signed boundary clearance: radial distance minus summed radii for "
            "agent-agent; max axis clearance from the expanded square for "
            "agent-obstacle. Values <= 0 are exact endpoint collisions."
        ),
        "per_head": per_head,
        "future_clearance_bins": bins,
    }


def _group_target_metrics(
    mask: torch.Tensor,
    responsible_mass: torch.Tensor,
    obstacle_mass: torch.Tensor,
    max_attention: torch.Tensor,
    normalized_entropy: torch.Tensor,
    top_responsible: torch.Tensor,
    top_obstacle: torch.Tensor,
) -> Dict[str, object]:
    if not bool(mask.any()):
        return {"targets": 0, "per_head": []}
    per_head = []
    for head in range(responsible_mass.size(1)):
        per_head.append(
            {
                "head": head,
                "responsible_attention_mass": _describe(responsible_mass[mask, head]),
                "obstacle_source_attention_mass": _describe(obstacle_mass[mask, head]),
                "maximum_incoming_attention": _describe(max_attention[mask, head]),
                "normalized_entropy": _describe(normalized_entropy[mask, head]),
                "top_source_is_responsible_rate": float(
                    top_responsible[mask, head].double().mean()
                ),
                "top_source_is_obstacle_rate": float(top_obstacle[mask, head].double().mean()),
            }
        )
    return {"targets": int(mask.sum()), "per_head": per_head}


def _targeted_case_summary(
    focus: Mapping[str, torch.Tensor],
    heads: int,
) -> Dict[str, object] | None:
    if not focus or focus["label"].numel() == 0:
        return None
    result = []
    interaction_labels = ("agent_obstacle", "agent_agent")
    case_name_sets = (OBSTACLE_CASE_NAMES, AGENT_CASE_NAMES)
    for interaction in range(2):
        for case in range(8):
            mask = (focus["interaction"] == interaction) & (focus["case"] == case)
            if not bool(mask.any()):
                continue
            labels = focus["label"][mask]
            predictions = focus["prediction"][mask]
            entry = {
                "interaction": interaction_labels[interaction],
                "case_code": case,
                "case_name": case_name_sets[interaction][case],
                "targets": int(mask.sum()),
                "exact_positive_rate": float(labels.double().mean()),
                "prediction_accuracy": float((labels == predictions).double().mean()),
                "prediction_positive_rate": float(predictions.double().mean()),
                "partner_current_clearance": _describe(focus["partner_current"][mask]),
                "partner_future_clearance": _describe(focus["partner_future"][mask]),
                "per_head": [],
            }
            for head in range(heads):
                entry["per_head"].append(
                    {
                        "head": head,
                        "partner_attention": _describe(focus["partner_attention"][mask, head]),
                        "partner_is_top_source_rate": float(
                            focus["partner_is_top"][mask, head].double().mean()
                        ),
                    }
                )
            result.append(entry)

    correlations = []
    for interaction in range(2):
        mask = focus["interaction"] == interaction
        head_entries = []
        for head in range(heads):
            spearman, observations = _spearman(
                focus["partner_attention"][mask, head],
                focus["partner_future"][mask],
            )
            head_entries.append(
                {
                    "head": head,
                    "pearson_attention_vs_partner_future_clearance": _pearson(
                        focus["partner_attention"][mask, head],
                        focus["partner_future"][mask],
                    ),
                    "spearman_attention_vs_partner_future_clearance": spearman,
                    "spearman_observations": observations,
                }
            )
        correlations.append(
            {"interaction": interaction_labels[interaction], "per_head": head_entries}
        )
    return {
        "partner_definition": (
            "The deliberately controlled counterpart for each focus target. It is "
            "identified only for this analysis and is not a model feature."
        ),
        "cases": result,
        "partner_attention_clearance_correlations": correlations,
    }


@torch.no_grad()
def analyze_dataset(
    model,
    graphs: List[object],
    threshold: float,
    batch_size: int,
    device: torch.device,
    controlled_target_dataset: bool,
) -> Dict[str, object]:
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    heads = model.num_heads

    edge_attention_parts: List[torch.Tensor] = []
    edge_type_parts: List[torch.Tensor] = []
    edge_current_parts: List[torch.Tensor] = []
    edge_future_parts: List[torch.Tensor] = []
    edge_closing_parts: List[torch.Tensor] = []
    edge_responsible_parts: List[torch.Tensor] = []

    moving_parts: List[torch.Tensor] = []
    labels_parts: List[torch.Tensor] = []
    predictions_parts: List[torch.Tensor] = []
    target_kind_parts: List[torch.Tensor] = []
    correctness_parts: List[torch.Tensor] = []
    responsible_mass_parts: List[torch.Tensor] = []
    obstacle_mass_parts: List[torch.Tensor] = []
    max_attention_parts: List[torch.Tensor] = []
    normalized_entropy_parts: List[torch.Tensor] = []
    top_responsible_parts: List[torch.Tensor] = []
    top_obstacle_parts: List[torch.Tensor] = []
    top_closest_parts: List[torch.Tensor] = []
    top_source_parts: List[torch.Tensor] = []

    intervention_probabilities: Dict[str, List[torch.Tensor]] = {}
    reconstruction_max_logit_difference = 0.0
    label_geometry_mismatches = 0

    focus_parts: Dict[str, List[torch.Tensor]] = {
        "interaction": [],
        "case": [],
        "label": [],
        "prediction": [],
        "partner_attention": [],
        "partner_is_top": [],
        "partner_current": [],
        "partner_future": [],
    }

    for batch in loader:
        batch = batch.to(device)
        logits_by_mode, attention = _forward_attention_interventions(
            model,
            batch.x,
            batch.edge_index,
        )
        reference_logits = model(batch.x, batch.edge_index)
        reconstruction_max_logit_difference = max(
            reconstruction_max_logit_difference,
            float((reference_logits - logits_by_mode["original"]).abs().max()),
        )
        probabilities_by_mode = {
            name: torch.sigmoid(logits) for name, logits in logits_by_mode.items()
        }
        probabilities = probabilities_by_mode["original"]
        predictions = probabilities >= threshold
        source, target = batch.edge_index
        nodes = batch.x.size(0)
        moving = batch.moving_mask.bool()
        labels = batch.y.long()

        geometry = _edge_geometry(batch.x, batch.edge_index)
        source_obstacle = geometry["source_is_obstacle"]
        responsible = geometry["responsible"]
        source_agent = ~source_obstacle

        responsible_agent_count = _segment_sum(
            (responsible & source_agent).long(), target, nodes
        )
        responsible_obstacle_count = _segment_sum(
            (responsible & source_obstacle).long(), target, nodes
        )
        derived_positive = (responsible_agent_count + responsible_obstacle_count) > 0
        label_geometry_mismatches += int(
            (derived_positive[moving] != labels[moving].bool()).sum()
        )

        target_kind = torch.zeros(nodes, dtype=torch.long, device=device)
        target_kind[(responsible_agent_count > 0) & (responsible_obstacle_count == 0)] = 1
        target_kind[(responsible_agent_count == 0) & (responsible_obstacle_count > 0)] = 2
        target_kind[(responsible_agent_count > 0) & (responsible_obstacle_count > 0)] = 3

        responsible_mass = _segment_sum(
            attention * responsible.unsqueeze(1), target, nodes
        )
        obstacle_mass = _segment_sum(
            attention * source_obstacle.unsqueeze(1), target, nodes
        )
        max_attention = _segment_max(attention, target, nodes)
        degree = _segment_sum(torch.ones_like(target, dtype=torch.float32), target, nodes)
        entropy = _segment_sum(
            -attention * attention.clamp_min(1e-15).log(), target, nodes
        )
        normalized_entropy = entropy / degree.clamp_min(2.0).log().unsqueeze(1)

        top_edge = attention >= (max_attention[target] - 1e-12)
        top_responsible = _segment_sum(
            (top_edge & responsible.unsqueeze(1)).long(), target, nodes
        ) > 0
        top_obstacle = _segment_sum(
            (top_edge & source_obstacle.unsqueeze(1)).long(), target, nodes
        ) > 0
        minimum_future = _segment_min(geometry["future_clearance"], target, nodes)
        top_closest = _segment_sum(
            (
                top_edge
                & (
                    geometry["future_clearance"].unsqueeze(1)
                    <= minimum_future[target].unsqueeze(1) + 1e-7
                )
            ).long(),
            target,
            nodes,
        ) > 0

        top_source = torch.full(
            (nodes, heads),
            -1,
            dtype=torch.long,
            device=device,
        )
        source_candidates = source.unsqueeze(1).expand(-1, heads)
        source_candidates = torch.where(
            top_edge,
            source_candidates,
            torch.full_like(source_candidates, -1),
        )
        expanded_target = target.unsqueeze(1).expand(-1, heads)
        top_source.scatter_reduce_(
            0,
            expanded_target,
            source_candidates,
            reduce="amax",
            include_self=True,
        )

        correctness = torch.zeros(nodes, dtype=torch.long, device=device)
        correctness[(labels == 0) & predictions] = 1
        correctness[(labels == 1) & (~predictions)] = 2
        correctness[(labels == 1) & predictions] = 3

        edge_attention_parts.append(attention.detach().cpu())
        edge_type_parts.append(source_obstacle.detach().cpu().long())
        edge_current_parts.append(geometry["current_clearance"].detach().cpu())
        edge_future_parts.append(geometry["future_clearance"].detach().cpu())
        edge_closing_parts.append(geometry["closing_amount"].detach().cpu())
        edge_responsible_parts.append(responsible.detach().cpu())

        moving_parts.append(moving.detach().cpu())
        labels_parts.append(labels.detach().cpu())
        predictions_parts.append(predictions.detach().cpu())
        target_kind_parts.append(target_kind.detach().cpu())
        correctness_parts.append(correctness.detach().cpu())
        responsible_mass_parts.append(responsible_mass.detach().cpu())
        obstacle_mass_parts.append(obstacle_mass.detach().cpu())
        max_attention_parts.append(max_attention.detach().cpu())
        normalized_entropy_parts.append(normalized_entropy.detach().cpu())
        top_responsible_parts.append(top_responsible.detach().cpu())
        top_obstacle_parts.append(top_obstacle.detach().cpu())
        top_closest_parts.append(top_closest.detach().cpu())
        # Batch-local node indices are made unique before concatenation.
        top_source_parts.append((top_source + len(top_source_parts) * 1_000_000).detach().cpu())

        for name, mode_probabilities in probabilities_by_mode.items():
            intervention_probabilities.setdefault(name, []).append(
                mode_probabilities[moving].detach().cpu()
            )

        if controlled_target_dataset:
            graph_index = batch.batch
            focus = batch.focus_mask.bool()
            interaction = batch.interaction_code[graph_index]
            case = batch.case_code[graph_index]
            partner_id = batch.focus_partner_id[batch.batch[source]]
            source_id = batch.active_ids[source]
            designated_agent = (
                (interaction[target] == 1)
                & focus[source]
                & focus[target]
                & source_agent
            )
            designated_obstacle = (
                (interaction[target] == 0)
                & source_obstacle
                & (source_id == partner_id)
                & focus[target]
            )
            designated = designated_agent | designated_obstacle
            partner_count = _segment_sum(designated.long(), target, nodes)
            focus_targets = moving & focus
            if not bool((partner_count[focus_targets] == 1).all()):
                raise RuntimeError("Each targeted focus node must have one controlled partner edge")
            partner_attention = _segment_sum(
                attention * designated.unsqueeze(1), target, nodes
            )
            partner_is_top = _segment_sum(
                (top_edge & designated.unsqueeze(1)).long(), target, nodes
            ) > 0
            partner_current = _segment_sum(
                geometry["current_clearance"] * designated, target, nodes
            )
            partner_future = _segment_sum(
                geometry["future_clearance"] * designated, target, nodes
            )
            focus_parts["interaction"].append(interaction[focus_targets].detach().cpu())
            focus_parts["case"].append(case[focus_targets].detach().cpu())
            focus_parts["label"].append(labels[focus_targets].detach().cpu())
            focus_parts["prediction"].append(predictions[focus_targets].detach().cpu().long())
            focus_parts["partner_attention"].append(
                partner_attention[focus_targets].detach().cpu()
            )
            focus_parts["partner_is_top"].append(partner_is_top[focus_targets].detach().cpu())
            focus_parts["partner_current"].append(partner_current[focus_targets].detach().cpu())
            focus_parts["partner_future"].append(partner_future[focus_targets].detach().cpu())

    attention = _cat(edge_attention_parts, heads)
    edge_type = _cat(edge_type_parts).long()
    current = _cat(edge_current_parts)
    future = _cat(edge_future_parts)
    closing = _cat(edge_closing_parts)
    responsible = _cat(edge_responsible_parts).bool()
    moving = _cat(moving_parts).bool()
    labels = _cat(labels_parts).long()
    predictions = _cat(predictions_parts).bool()
    target_kind = _cat(target_kind_parts).long()
    correctness = _cat(correctness_parts).long()
    responsible_mass = _cat(responsible_mass_parts, heads)
    obstacle_mass = _cat(obstacle_mass_parts, heads)
    max_attention = _cat(max_attention_parts, heads)
    normalized_entropy = _cat(normalized_entropy_parts, heads)
    top_responsible = _cat(top_responsible_parts, heads).bool()
    top_obstacle = _cat(top_obstacle_parts, heads).bool()
    top_closest = _cat(top_closest_parts, heads).bool()
    top_source = _cat(top_source_parts, heads).long()
    focus = {
        name: _cat(parts, heads if name in ("partner_attention", "partner_is_top") else None)
        for name, parts in focus_parts.items()
    }

    positive = moving & (labels == 1)
    unique_responsible_top = top_responsible[positive].sum(dim=1)
    head_summaries = []
    for head in range(heads):
        head_summaries.append(
            {
                "head": head,
                "all_edge_attention": _describe(attention[:, head]),
                "positive_target_responsible_attention_mass": _describe(
                    responsible_mass[positive, head]
                ),
                "positive_target_top_source_is_responsible_rate": float(
                    top_responsible[positive, head].double().mean()
                )
                if bool(positive.any())
                else None,
                "positive_target_unique_top_responsibility_rescues": int(
                    (
                        top_responsible[positive, head]
                        & (unique_responsible_top == 1)
                    ).sum()
                ),
                "all_target_top_source_is_closest_endpoint_neighbor_rate": float(
                    top_closest[moving, head].double().mean()
                ),
            }
        )

    correctness_groups = {
        name: _group_target_metrics(
            moving & (correctness == code),
            responsible_mass,
            obstacle_mass,
            max_attention,
            normalized_entropy,
            top_responsible,
            top_obstacle,
        )
        for code, name in enumerate(CORRECTNESS_NAMES)
    }
    interaction_groups = {
        name: _group_target_metrics(
            moving & (target_kind == code),
            responsible_mass,
            obstacle_mass,
            max_attention,
            normalized_entropy,
            top_responsible,
            top_obstacle,
        )
        for code, name in enumerate(TARGET_INTERACTION_NAMES)
    }

    probabilities = {
        name: _cat(parts) for name, parts in intervention_probabilities.items()
    }
    moving_labels = labels[moving]
    exact_recall_union = (
        float(top_responsible[positive].any(dim=1).double().mean())
        if bool(positive.any())
        else None
    )
    all_heads_same_source = (
        (top_source[moving] == top_source[moving, :1]).all(dim=1)
    )

    return {
        "graphs": len(graphs),
        "nodes": int(labels.numel()),
        "moving_targets": int(moving.sum()),
        "positive_targets": int(positive.sum()),
        "edges": int(attention.size(0)),
        "exact_geometry_validation": {
            "label_geometry_mismatch_count": label_geometry_mismatches,
            "labels_exactly_reconstructed_from_posthoc_endpoint_geometry": (
                label_geometry_mismatches == 0
            ),
        },
        "original_prediction_metrics": metrics_from_tensors(
            probabilities["original"], moving_labels, threshold
        ),
        "head_summaries": head_summaries,
        "head_similarity": {
            **_pairwise_head_summary(attention, top_source, moving),
            "all_four_heads_choose_same_top_source_rate": float(
                all_heads_same_source.double().mean()
            ),
            "positive_target_any_head_top_source_responsible_rate": exact_recall_union,
        },
        "target_groups_by_exact_responsible_interaction": interaction_groups,
        "target_groups_by_prediction_correctness": correctness_groups,
        "posthoc_edge_geometry": {
            EDGE_INTERACTION_NAMES[0]: _geometry_summary(
                attention[edge_type == 0],
                current[edge_type == 0],
                future[edge_type == 0],
                closing[edge_type == 0],
                responsible[edge_type == 0],
            ),
            EDGE_INTERACTION_NAMES[1]: _geometry_summary(
                attention[edge_type == 1],
                current[edge_type == 1],
                future[edge_type == 1],
                closing[edge_type == 1],
                responsible[edge_type == 1],
            ),
        },
        "attention_weight_interventions": {
            "method": (
                "Evaluation-only interventions keep every learned message MLP and "
                "downstream layer fixed, changing only normalized attention weights."
            ),
            "scope_warning": (
                "Shared attention tests head-specific weight diversity, not the value "
                "of the four distinct message subspaces or a retrained single-head model."
            ),
            "forward_reconstruction_max_logit_difference": reconstruction_max_logit_difference,
            "results": _metrics_with_deltas(probabilities, moving_labels, threshold),
        },
        "controlled_target_cases": _targeted_case_summary(focus, heads),
    }


def _cross_dataset_conclusion(datasets: Mapping[str, Mapping[str, object]]) -> Dict[str, object]:
    correlations = []
    same_source_rates = []
    shared_mean_flips = []
    shared_mean_changes = []
    uniform_f1_deltas = []
    for result in datasets.values():
        similarity = result["head_similarity"]
        correlations.append(float(similarity["mean_attention_pearson"]))
        same_source_rates.append(float(similarity["all_four_heads_choose_same_top_source_rate"]))
        intervention = result["attention_weight_interventions"]["results"]
        shared = intervention["shared_mean_attention"]
        shared_mean_flips.append(int(shared["decision_flip_count"]))
        shared_mean_changes.append(float(shared["probability_mean_absolute_change"]))
        uniform_f1_deltas.append(
            float(intervention["all_uniform_attention"]["delta_from_original"]["f1"])
        )
    return {
        "descriptive_assessment": "mild_global_divergence_with_rare_large_local_disagreements",
        "attention_is_a_causal_explanation": False,
        "mean_pairwise_attention_correlation_range": [min(correlations), max(correlations)],
        "all_heads_same_top_source_rate_range": [min(same_source_rates), max(same_source_rates)],
        "shared_mean_attention_total_decision_flips": sum(shared_mean_flips),
        "shared_mean_attention_mean_probability_change_range": [
            min(shared_mean_changes),
            max(shared_mean_changes),
        ],
        "all_uniform_attention_f1_delta_range": [
            min(uniform_f1_deltas),
            max(uniform_f1_deltas),
        ],
        "interpretation_rule": (
            "High correlation and few shared-mean flips imply that head-specific "
            "weight maps add limited independent semantic evidence. A performance "
            "drop under uniform weights only shows that neighbor weighting matters."
        ),
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    model, payload = load_multihead_checkpoint(args.checkpoint, device)
    threshold = float(payload.get("threshold", 0.5))

    dataset_specs: Iterable[tuple[str, Path, bool]] = (
        ("controlled_target_test", args.target_test, True),
        ("random_endpoint_test", args.random_test, False),
        ("fresh_goal_motion_test", args.fresh_goal_test, False),
    )
    datasets = {}
    dataset_paths = {}
    for name, path, controlled in dataset_specs:
        graphs = torch.load(path, weights_only=False)
        datasets[name] = analyze_dataset(
            model,
            graphs,
            threshold,
            args.batch_size,
            device,
            controlled,
        )
        dataset_paths[name] = str(path.resolve())

    result = {
        "format_version": 1,
        "purpose": (
            "Describe what the four normalized attention maps select on held-out "
            "collision data without treating attention as a causal explanation."
        ),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "threshold": threshold,
        "num_heads": model.num_heads,
        "raw_model_inputs": model.architecture_metadata()["node_features"],
        "engineered_pair_features_used_by_model": False,
        "diagnostics_are_posthoc_only": True,
        "attention_semantics": (
            "For each moving target and head, incoming source-to-target weights sum "
            "to one. A weight scales that head's learned source-target message."
        ),
        "limitations": [
            "Attention is a normalized routing coefficient, not a causal explanation.",
            "Weights are only comparable among sources competing for the same target and head.",
            "Different message MLPs mean equal weights need not imply equal head contributions.",
            "Post-hoc geometric correlations can be confounded by source count and scene composition.",
            "Attention interventions are out-of-distribution perturbations, not retrained ablations.",
        ],
        "datasets": dataset_paths,
        "results": datasets,
        "cross_dataset_conclusion": _cross_dataset_conclusion(datasets),
    }

    output = resolve_experiment_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["cross_dataset_conclusion"], indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
