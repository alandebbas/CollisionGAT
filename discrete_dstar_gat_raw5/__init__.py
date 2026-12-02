"""Discrete raw-five collision GAT mounted on independent D* Lite planners."""

from .config import NODE_FEATURES
from .model import MultiHeadPairwiseAttentionGAT

__version__ = "1.0.0"

__all__ = [
    "MultiHeadPairwiseAttentionGAT",
    "NODE_FEATURES",
    "__version__",
]
