"""Exact-swept continuous CollisionGAT package."""

from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import (
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
)
from .entities import AgentState, Scene, SquareObstacle
from .graph import GraphSample, build_graph
from .model import SweptCollisionGAT, count_parameters

__all__ = [
    "AgentState",
    "FEATURE_NAMES",
    "GEOMETRY_CONTRACT_ID",
    "GRAPH_CONTRACT_ID",
    "GraphSample",
    "MODEL_CONTRACT_ID",
    "Scene",
    "SquareObstacle",
    "SweptCollisionGAT",
    "build_graph",
    "count_parameters",
    "load_checkpoint",
    "save_checkpoint",
]

