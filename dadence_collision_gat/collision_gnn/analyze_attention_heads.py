from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from torch_geometric.loader import DataLoader

from .checkpoint import (
    build_multihead_from_legacy_checkpoint,
    load_multihead_checkpoint,
)
from .config import (
    BEST_CHECKPOINT,
    BOUNDARY_TEST_PATH,
    EVALUATION_DIR,
    LEGACY_CHECKPOINT,
    RANDOM_TEST_PATH,
    resolve_experiment_output,
)


DEFAULT_CANDIDATE = BEST_CHECKPOINT
DEFAULT_OUTPUT = EVALUATION_DIR / "head_diversity.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare attention-head diversity before and after raw-seven "
            "multi-head fine-tuning."
        )
    )
    parser.add_argument("--legacy-checkpoint", type=Path, default=LEGACY_CHECKPOINT)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--target-test", type=Path, default=BOUNDARY_TEST_PATH)
    parser.add_argument("--random-test", type=Path, default=RANDOM_TEST_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _pairwise_statistics(values: torch.Tensor) -> Dict[str, object]:
    """Compare columns of an [observations, heads] tensor."""
    if values.ndim != 2:
        raise ValueError(f"Expected a two-dimensional tensor, got {values.shape}")

    pairs: List[Dict[str, float | int]] = []
    for first in range(values.size(1)):
        for second in range(first + 1, values.size(1)):
            left = values[:, first].double()
            right = values[:, second].double()
            left_centered = left - left.mean()
            right_centered = right - right.mean()
            denominator = torch.linalg.vector_norm(left_centered) * torch.linalg.vector_norm(
                right_centered
            )
            correlation = (
                float(torch.dot(left_centered, right_centered) / denominator)
                if float(denominator) > 0.0
                else 1.0 if torch.equal(left, right) else 0.0
            )
            difference = (left - right).abs()
            pairs.append(
                {
                    "head_a": first,
                    "head_b": second,
                    "pearson_correlation": correlation,
                    "mean_absolute_difference": float(difference.mean()),
                    "max_absolute_difference": float(difference.max()),
                }
            )

    return {
        "pairs": pairs,
        "mean_pairwise_correlation": sum(
            float(pair["pearson_correlation"]) for pair in pairs
        )
        / max(len(pairs), 1),
        "min_pairwise_correlation": min(
            (float(pair["pearson_correlation"]) for pair in pairs),
            default=1.0,
        ),
        "mean_pairwise_mad": sum(
            float(pair["mean_absolute_difference"]) for pair in pairs
        )
        / max(len(pairs), 1),
        "max_pairwise_mad": max(
            (float(pair["mean_absolute_difference"]) for pair in pairs),
            default=0.0,
        ),
        "max_observed_absolute_difference": max(
            (float(pair["max_absolute_difference"]) for pair in pairs),
            default=0.0,
        ),
    }


@torch.no_grad()
def analyze_dataset(
    model,
    graphs: List[object],
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    all_attention: List[torch.Tensor] = []
    entropy_sum = torch.zeros(model.num_heads, dtype=torch.float64)
    normalized_entropy_sum = torch.zeros(model.num_heads, dtype=torch.float64)
    destination_count = 0
    edge_count = 0

    for batch in loader:
        batch = batch.to(device)
        _, attention = model(batch.x, batch.edge_index, return_attention=True)
        attention = attention.detach().cpu().double()
        destination = batch.edge_index[1].detach().cpu()
        edge_count += int(attention.size(0))
        all_attention.append(attention)

        degree = torch.zeros(batch.num_nodes, dtype=torch.float64)
        degree.index_add_(0, destination, torch.ones_like(destination, dtype=torch.float64))
        entropy = torch.zeros(batch.num_nodes, model.num_heads, dtype=torch.float64)
        entropy.index_add_(
            0,
            destination,
            -attention * attention.clamp_min(1e-15).log(),
        )
        valid = degree > 1.0
        entropy_sum += entropy[valid].sum(dim=0)
        normalized_entropy_sum += (
            entropy[valid] / degree[valid].log().unsqueeze(1)
        ).sum(dim=0)
        destination_count += int(valid.sum())

    attention_values = torch.cat(all_attention, dim=0)
    mean_entropy = entropy_sum / max(destination_count, 1)
    mean_normalized_entropy = normalized_entropy_sum / max(destination_count, 1)
    return {
        "graphs": len(graphs),
        "edges": edge_count,
        "destinations_with_multiple_inputs": destination_count,
        "per_head": [
            {
                "head": head,
                "mean_entropy_nats": float(mean_entropy[head]),
                "mean_normalized_entropy": float(mean_normalized_entropy[head]),
                "mean_attention": float(attention_values[:, head].mean()),
                "attention_std": float(attention_values[:, head].std(unbiased=False)),
            }
            for head in range(model.num_heads)
        ],
        "output_diversity": _pairwise_statistics(attention_values),
    }


def attention_parameter_diversity(model) -> Dict[str, object]:
    flattened = torch.stack(
        [
            torch.cat([parameter.detach().cpu().double().view(-1) for parameter in mlp.parameters()])
            for mlp in model.pair_attention_mlps
        ],
        dim=1,
    )
    statistics = _pairwise_statistics(flattened)
    for pair in statistics["pairs"]:
        first = int(pair["head_a"])
        second = int(pair["head_b"])
        difference = flattened[:, first] - flattened[:, second]
        pair["parameter_rms_difference"] = float(
            torch.sqrt(torch.mean(difference.square()))
        )
    statistics["mean_pairwise_parameter_rms_difference"] = sum(
        float(pair["parameter_rms_difference"]) for pair in statistics["pairs"]
    ) / max(len(statistics["pairs"]), 1)
    return statistics


def analyze_model(
    model,
    datasets: Iterable[Tuple[str, List[object]]],
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    return {
        "attention_parameter_diversity": attention_parameter_diversity(model),
        "held_out_attention": {
            name: analyze_dataset(model, graphs, device, batch_size)
            for name, graphs in datasets
        },
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")

    target_graphs = torch.load(args.target_test, weights_only=False)
    random_graphs = torch.load(args.random_test, weights_only=False)
    datasets = (("target_test", target_graphs), ("random_test", random_graphs))

    untrained, _ = build_multihead_from_legacy_checkpoint(
        args.legacy_checkpoint,
        device=device,
        num_heads=4,
        head_noise_std=0.0,
    )
    candidate, candidate_payload = load_multihead_checkpoint(args.candidate, device)
    if candidate.num_heads != 4:
        raise ValueError(f"Expected four candidate heads, got {candidate.num_heads}")

    untrained_result = analyze_model(untrained, datasets, device, args.batch_size)
    candidate_result = analyze_model(candidate, datasets, device, args.batch_size)

    baseline_max_mad = max(
        dataset["output_diversity"]["max_pairwise_mad"]
        for dataset in untrained_result["held_out_attention"].values()
    )
    candidate_min_mad = min(
        dataset["output_diversity"]["mean_pairwise_mad"]
        for dataset in candidate_result["held_out_attention"].values()
    )
    candidate_parameter_rms = candidate_result["attention_parameter_diversity"][
        "mean_pairwise_parameter_rms_difference"
    ]

    result = {
        "purpose": "Measure whether independently trained attention heads remain clones.",
        "held_out_datasets": {
            "target_test": str(args.target_test.resolve()),
            "random_test": str(args.random_test.resolve()),
        },
        "models": {
            "function_preserving_untrained_conversion": {
                "source_checkpoint": str(args.legacy_checkpoint.resolve()),
                **untrained_result,
            },
            "calibrated_checkpoint": {
                "checkpoint": str(args.candidate.resolve()),
                "checkpoint_epoch": candidate_payload.get("epoch"),
                "calibrated_threshold": candidate_payload.get("threshold"),
                **candidate_result,
            },
        },
        "conclusion": {
            "untrained_attention_heads_are_clones": baseline_max_mad <= 1e-12,
            "trained_attention_outputs_are_not_clones_on_each_dataset": (
                candidate_min_mad > 1e-8
            ),
            "trained_attention_parameters_are_not_clones": candidate_parameter_rms > 1e-8,
            "baseline_max_pairwise_output_mad": baseline_max_mad,
            "trained_min_dataset_mean_pairwise_output_mad": candidate_min_mad,
            "trained_mean_pairwise_parameter_rms_difference": candidate_parameter_rms,
        },
    }

    output = resolve_experiment_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["conclusion"], indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
