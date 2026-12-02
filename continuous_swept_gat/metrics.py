"""Binary metrics and conservative threshold calibration."""

from __future__ import annotations

from typing import Iterable

import torch


def binary_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> dict[str, float | int]:
    probabilities = probabilities.detach().cpu().reshape(-1)
    labels = labels.detach().cpu().bool().reshape(-1)
    if probabilities.numel() != labels.numel():
        raise ValueError("probabilities and labels must have equal length")
    predictions = probabilities >= threshold
    tp = int((predictions & labels).sum())
    fp = int((predictions & ~labels).sum())
    tn = int((~predictions & ~labels).sum())
    fn = int((~predictions & labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    f2 = 5.0 * precision * recall / (4.0 * precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "samples": int(labels.numel()),
        "positives": int(labels.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "accuracy": (tp + tn) / max(int(labels.numel()), 1),
    }


def highest_zero_false_negative_threshold(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, dict[str, object]]:
    """Highest inclusive threshold with no observed calibration false negative."""

    probabilities = probabilities.detach().cpu().to(torch.float64).reshape(-1)
    labels = labels.detach().cpu().bool().reshape(-1)
    if probabilities.numel() != labels.numel() or probabilities.numel() == 0:
        raise ValueError("Calibration vectors must be nonempty and equally sized")
    positive_probabilities = probabilities[labels]
    if positive_probabilities.numel() == 0:
        threshold = 1.0
        status = "no_positive_calibration_examples"
    else:
        threshold = float(positive_probabilities.amin())
        status = "highest_threshold_with_zero_observed_false_negatives"
    metrics = binary_metrics(probabilities, labels, threshold)
    return threshold, {"status": status, **metrics}


def concatenate_tensors(values: Iterable[torch.Tensor]) -> torch.Tensor:
    values = list(values)
    if not values:
        return torch.empty(0)
    return torch.cat([value.reshape(-1) for value in values])
