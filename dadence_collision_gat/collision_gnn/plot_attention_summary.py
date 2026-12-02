from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "goal-motion-matplotlib-cache"),
)

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import EVALUATION_DIR, resolve_experiment_output


DEFAULT_INPUT = EVALUATION_DIR / "attention_interpretation.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "attention_summary.png"
DATASETS = (
    ("controlled_target_test", "Controlled"),
    ("random_endpoint_test", "Random"),
    ("fresh_goal_motion_test", "Fresh goal"),
)
COLORS = ("#2b6cb0", "#dd6b20", "#319795")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the held-out attention audit summary.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _head_values(result: dict, key: str, subkey: str | None = None) -> list[float]:
    values = []
    for head in result["head_summaries"]:
        value = head[key]
        if subkey is not None:
            value = value[subkey]
        values.append(float(value))
    return values


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    results = payload["results"]
    heads = np.arange(int(payload["num_heads"]))

    figure, axes = plt.subplots(2, 2, figsize=(13.0, 9.5), constrained_layout=False)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12, hspace=0.38, wspace=0.26)
    figure.suptitle(
        "Four-head attention audit: useful routing, mild specialization",
        fontsize=18,
        fontweight="bold",
    )

    # A: responsible attention mass.
    axis = axes[0, 0]
    for (key, label), color in zip(DATASETS, COLORS):
        values = _head_values(
            results[key],
            "positive_target_responsible_attention_mass",
            "mean",
        )
        axis.plot(heads, values, marker="o", linewidth=2.2, color=color, label=label)
    axis.set_title("A. Attention mass on exact responsible edges")
    axis.set_xlabel("Head")
    axis.set_ylabel("Mean mass on positive targets")
    axis.set_xticks(heads)
    axis.set_ylim(0.85, 1.005)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, loc="lower left")
    axis.text(
        0.98,
        0.05,
        "Geometry reconstructed\nall labels with 0 mismatches",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#4a5568",
    )

    # B: responsible top-source rate, including false negatives.
    axis = axes[0, 1]
    for (key, label), color in zip(DATASETS, COLORS):
        positive = _head_values(
            results[key],
            "positive_target_top_source_is_responsible_rate",
        )
        false_negative = [
            float(head["top_source_is_responsible_rate"])
            for head in results[key]["target_groups_by_prediction_correctness"][
                "false_negative"
            ]["per_head"]
        ]
        axis.plot(
            heads,
            positive,
            marker="o",
            linewidth=2.2,
            color=color,
            label=f"{label}: all positives",
        )
        if len(false_negative) == len(heads):
            axis.plot(
                heads,
                false_negative,
                marker="x",
                linewidth=1.6,
                linestyle="--",
                color=color,
                label=f"{label}: false negatives",
            )
    axis.set_title("B. Is the exact responsible edge ranked first?")
    axis.set_xlabel("Head")
    axis.set_ylabel("Top-source rate")
    axis.set_xticks(heads)
    axis.set_ylim(0.80, 1.005)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")

    # C: redundancy between heads.
    axis = axes[1, 0]
    positions = np.arange(len(DATASETS))
    width = 0.34
    correlations = [
        float(results[key]["head_similarity"]["mean_attention_pearson"])
        for key, _ in DATASETS
    ]
    same_top = [
        float(
            results[key]["head_similarity"][
                "all_four_heads_choose_same_top_source_rate"
            ]
        )
        for key, _ in DATASETS
    ]
    axis.bar(
        positions - width / 2,
        correlations,
        width,
        color="#805ad5",
        label="Mean pairwise correlation",
    )
    axis.bar(
        positions + width / 2,
        same_top,
        width,
        color="#4a5568",
        label="All 4 choose same source",
    )
    axis.set_title("C. Heads mostly route to the same neighbor")
    axis.set_ylabel("Rate / correlation")
    axis.set_xticks(positions, [label for _, label in DATASETS])
    axis.set_ylim(0.85, 1.005)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=9, loc="lower left")

    # D: frozen-model attention interventions.
    axis = axes[1, 1]
    intervention_names = (
        ("original", "Original", "#2b6cb0"),
        ("shared_mean_attention", "Shared mean map", "#38a169"),
        ("all_uniform_attention", "Uniform", "#c53030"),
    )
    width = 0.24
    for index, (intervention, label, color) in enumerate(intervention_names):
        f1_values = [
            float(
                results[key]["attention_weight_interventions"]["results"][intervention][
                    "metrics"
                ]["f1"]
            )
            for key, _ in DATASETS
        ]
        axis.bar(
            positions + (index - 1) * width,
            f1_values,
            width,
            color=color,
            label=label,
        )
    flip_text = []
    for key, label in DATASETS:
        result = results[key]
        shared = result["attention_weight_interventions"]["results"][
            "shared_mean_attention"
        ]
        flip_text.append(
            f"{label}: {shared['decision_flip_count']}/{result['moving_targets']:,} flips"
        )
    axis.set_title("D. Frozen-model attention controls")
    axis.set_ylabel("F1")
    axis.set_xticks(positions, [label for _, label in DATASETS])
    axis.set_ylim(0.0, 1.03)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=9, loc="upper right")
    axis.text(
        0.02,
        0.04,
        "Shared mean decision changes:\n" + "\n".join(flip_text),
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="#2d3748",
    )

    figure.text(
        0.5,
        0.035,
        "Post-hoc geometry is diagnostic only. Attention is a routing coefficient, not a causal explanation. "
        "The shared-mean control retains all four message MLPs.",
        ha="center",
        fontsize=9.5,
        color="#4a5568",
    )

    output = resolve_experiment_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
