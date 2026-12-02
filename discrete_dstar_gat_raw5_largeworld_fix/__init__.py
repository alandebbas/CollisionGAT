"""Isolated prototype for a raw-five large-world collision-checker repair."""

from .diagnostics import (
    DilutionPoint,
    obstacle_dilution_sweep,
    obstacle_translation_sweep,
)
from .graph import (
    COORDINATE_SCALE,
    SCALED_COORDINATE_FRAME,
    build_scaled_raw5_graph,
    validate_scaled_raw5_graph,
)
from .model import (
    CountRobustTopKRaw5GAT,
    ScaledDenseRaw5GAT,
    reparameterize_for_scaled_inputs,
    topk_target_softmax,
)
from .checker import ScaledRaw5CollisionGAT

__all__ = [
    "COORDINATE_SCALE",
    "SCALED_COORDINATE_FRAME",
    "CountRobustTopKRaw5GAT",
    "DilutionPoint",
    "ScaledDenseRaw5GAT",
    "ScaledRaw5CollisionGAT",
    "build_scaled_raw5_graph",
    "obstacle_dilution_sweep",
    "obstacle_translation_sweep",
    "reparameterize_for_scaled_inputs",
    "topk_target_softmax",
    "validate_scaled_raw5_graph",
]
