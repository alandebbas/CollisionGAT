"""Configuration for the isolated large-world raw-five correction."""

from __future__ import annotations

from pathlib import Path

from discrete_dstar_gat_raw5.config import PRETRAINED_CHECKPOINT


PACKAGE_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = PACKAGE_ROOT.parent / "outputs" / "grid_training"
CHECKPOINT_DIR = ARTIFACT_ROOT / "checkpoints"
TRAINING_DIR = ARTIFACT_ROOT / "training"
ANIMATION_DIR = ARTIFACT_ROOT / "animations"
TRACE_DIR = ARTIFACT_ROOT / "traces"

BEST_CHECKPOINT = CHECKPOINT_DIR / "mh4_raw5_largeworld_normalized_best.pt"
SOURCE_CHECKPOINT = PRETRAINED_CHECKPOINT
TRAINING_REPORT = TRAINING_DIR / "largeworld_training_report.json"

# A fixed scale preserves one grid cell as the same numerical displacement at
# every world size.  Unlike dividing by the current world side, it does not
# leak size-dependent step length into the node features.
COORDINATE_SCALE = 50.0
COORDINATE_FRAME = "fixed_grid_center_origin_divide_50_v1"
COORDINATE_SCALING = "centered_cell_coordinates_divided_by_fixed_50"
GRAPH_CONTRACT = "raw5_largeworld_sender_typed_views_v1"
# The dense mixed-sender view remains the general collision gate.  The
# obstacle-only view is also allowed to veto an action because the first
# 300-world engineering pass showed rare destructive interference: a strong
# wall signal in the obstacle-only pass could be suppressed after agent
# messages were mixed into the full attention softmax.
SAFETY_GATE_POLICY = "full_or_obstacles_only_veto_v1"

TRAIN_SIZES = (50, 60, 70, 80, 90, 100)
VALIDATION_SIZES = TRAIN_SIZES
OOD_INTERMEDIATE_SIZES = (55, 65, 75, 85, 95)
MAX_AGENTS = 6
MESSAGE_MODES = ("full", "agents_only", "obstacles_only")
DEFAULT_SEED = 20_260_725


def ensure_artifact_dirs() -> None:
    for path in (
        ARTIFACT_ROOT,
        CHECKPOINT_DIR,
        TRAINING_DIR,
        ANIMATION_DIR,
        TRACE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ANIMATION_DIR",
    "ARTIFACT_ROOT",
    "BEST_CHECKPOINT",
    "CHECKPOINT_DIR",
    "COORDINATE_FRAME",
    "COORDINATE_SCALE",
    "COORDINATE_SCALING",
    "DEFAULT_SEED",
    "GRAPH_CONTRACT",
    "MAX_AGENTS",
    "MESSAGE_MODES",
    "OOD_INTERMEDIATE_SIZES",
    "PACKAGE_ROOT",
    "SOURCE_CHECKPOINT",
    "SAFETY_GATE_POLICY",
    "TRACE_DIR",
    "TRAINING_DIR",
    "TRAINING_REPORT",
    "TRAIN_SIZES",
    "VALIDATION_SIZES",
    "ensure_artifact_dirs",
]
