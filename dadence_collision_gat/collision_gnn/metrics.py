from typing import Dict, Iterable, Optional

import torch


def metrics_from_tensors(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> Dict[str, float | int]:
    probabilities = probabilities.detach().cpu().view(-1)
    labels = labels.detach().cpu().long().view(-1)
    predictions = (probabilities >= threshold).long()

    tp = int(((predictions == 1) & (labels == 1)).sum().item())
    fp = int(((predictions == 1) & (labels == 0)).sum().item())
    tn = int(((predictions == 0) & (labels == 0)).sum().item())
    fn = int(((predictions == 0) & (labels == 1)).sum().item())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    f2 = 5.0 * precision * recall / max(4.0 * precision + recall, 1e-12)
    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "accuracy": accuracy,
        "positive_rate": (tp + fn) / max(tp + fp + tn + fn, 1),
        "predicted_positive_rate": (tp + fp) / max(tp + fp + tn + fn, 1),
    }


class BinaryMetricAccumulator:
    def __init__(self) -> None:
        self.probabilities = []
        self.labels = []

    def add(self, probabilities: torch.Tensor, labels: torch.Tensor) -> None:
        self.probabilities.append(probabilities.detach().cpu().view(-1))
        self.labels.append(labels.detach().cpu().view(-1))

    def compute(self, threshold: float) -> Dict[str, float | int]:
        if not self.probabilities:
            return metrics_from_tensors(
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                threshold,
            )
        return metrics_from_tensors(
            torch.cat(self.probabilities),
            torch.cat(self.labels),
            threshold,
        )
