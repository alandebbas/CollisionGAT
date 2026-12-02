"""Isolated deployment-matched fine-tuning for the swept raw-seven GAT.

This package deliberately does not alter the historical endpoint or swept
experiments.  It produces a new checkpoint lineage whose data distribution
matches the current continuous benchmark while preserving the same raw seven
node features and four-head pairwise-attention architecture.
"""

from .contracts import (
    DATASET_CONTRACT_ID,
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
)

__all__ = [
    "DATASET_CONTRACT_ID",
    "FEATURE_NAMES",
    "GEOMETRY_CONTRACT_ID",
    "GRAPH_CONTRACT_ID",
    "MODEL_CONTRACT_ID",
]
