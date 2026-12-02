"""Paths and frozen experiment constants for the clean raw-seven package."""

from __future__ import annotations

import re
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
EXPERIMENT_DIR = PROJECT_DIR
REPO_ROOT = PROJECT_DIR

CONFIG_DIR = PROJECT_DIR / "configs"
SHIPPED_CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
EVIDENCE_DIR = PROJECT_DIR / "evidence"
OUTPUT_DIR = PROJECT_DIR / "outputs"

ARTIFACT_DIR = OUTPUT_DIR
DATA_DIR = OUTPUT_DIR / "datasets"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
EVALUATION_DIR = OUTPUT_DIR / "evaluations"
LOG_DIR = OUTPUT_DIR / "logs"
RUN_DIR = OUTPUT_DIR / "runs"

CALIBRATION_SEEDS_PATH = CONFIG_DIR / "calibration_seeds.json"
CONFIRMATION_SEEDS_PATH = CONFIG_DIR / "confirmation_seeds.json"
EVALUATION_SEEDS_PATH = CONFIG_DIR / "evaluation_seeds.json"

# Immutable shipped artifacts. BEST_CHECKPOINT is the recommended runtime model;
# LEGACY_CHECKPOINT is retained only for comparison and function-preserving
# initialization during retraining.
LEGACY_CHECKPOINT = SHIPPED_CHECKPOINT_DIR / "legacy_goal_motion_single_head.pt"
BEST_CHECKPOINT = SHIPPED_CHECKPOINT_DIR / "mh4_raw7_calibrated.pt"
ACTIVE_CHECKPOINT = BEST_CHECKPOINT
SOURCE_CHECKPOINT = LEGACY_CHECKPOINT

# Datasets are generated locally and deliberately excluded from the shareable
# bundle. The old goal replay is a training input, not clean holdout evidence.
LEGACY_GOAL_TRAIN_PATH = DATA_DIR / "goal_replay_train.pt"
LEGACY_GOAL_VAL_PATH = DATA_DIR / "goal_replay_val.pt"
LEGACY_GOAL_TEST_PATH = DATA_DIR / "goal_replay_test.pt"
FRESH_GOAL_TRAIN_PATH = DATA_DIR / "fresh_goal_motion_train.pt"
FRESH_GOAL_VAL_PATH = DATA_DIR / "fresh_goal_motion_val.pt"
FRESH_GOAL_TEST_PATH = DATA_DIR / "fresh_goal_motion_test.pt"
FRESH_GOAL_MANIFEST_PATH = DATA_DIR / "fresh_goal_motion_manifest.json"

GOAL_TRAIN_PATH = LEGACY_GOAL_TRAIN_PATH
GOAL_VAL_PATH = FRESH_GOAL_VAL_PATH
GOAL_TEST_PATH = FRESH_GOAL_TEST_PATH

BOUNDARY_TRAIN_PATH = DATA_DIR / "obstacle_boundary_train.pt"
BOUNDARY_VAL_PATH = DATA_DIR / "obstacle_boundary_val.pt"
BOUNDARY_TEST_PATH = DATA_DIR / "obstacle_boundary_test.pt"
BOUNDARY_MANIFEST_PATH = DATA_DIR / "obstacle_boundary_manifest.json"

RANDOM_TRAIN_PATH = DATA_DIR / "random_endpoint_train.pt"
RANDOM_VAL_PATH = DATA_DIR / "random_endpoint_val.pt"
RANDOM_TEST_PATH = DATA_DIR / "random_endpoint_test.pt"
RANDOM_MANIFEST_PATH = DATA_DIR / "random_endpoint_manifest.json"

BEST_BALANCED_CHECKPOINT = CHECKPOINT_DIR / "multihead_raw7_best_balanced.pt"
BEST_RECALL_CHECKPOINT = CHECKPOINT_DIR / "multihead_raw7_best_recall.pt"
FINAL_CHECKPOINT = CHECKPOINT_DIR / "multihead_raw7_final.pt"

INPUT_DIM = 7
HIDDEN_DIM = 64
NUM_HEADS = 4
HEAD_DIM = HIDDEN_DIM // NUM_HEADS
DROPOUT = 0.10
THRESHOLD = 0.50

WORLD_SIZE = 25.0
NUM_MOVING_AGENTS = 10
OBSTACLE_HALF_SIZE = 0.75
FIXED_OBSTACLE_POSITIONS = (
    (8.0, 8.0),
    (12.0, 12.0),
    (16.0, 16.0),
    (10.0, 15.0),
    (15.0, 10.0),
)

AGENT_RADIUS_MIN = 0.15
AGENT_RADIUS_MAX = 0.35
ACTION_SPEED_MIN = 0.125
ACTION_SPEED_MAX = 1.20
INITIAL_ACTION_SPEED_MIN = 0.40
INITIAL_ACTION_SPEED_MAX = 1.20
BASE_SPEED_MIN = 0.50
BASE_SPEED_MAX = 1.20

ROTATION_ANGLES = (
    0,
    15,
    -15,
    30,
    -30,
    45,
    -45,
    60,
    -60,
    75,
    -75,
    90,
    -90,
)
SPEED_SCALES = (1.0, 0.75, 0.5, 0.25)

BOUNDARY_MARGINS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
OBSTACLE_CASE_NAMES = (
    "face_entry",
    "corner_entry",
    "persistent_overlap",
    "escape",
    "face_near_miss",
    "corner_near_miss",
    "parallel_near_face",
    "moving_away",
)
AGENT_CASE_NAMES = (
    "converging_entry",
    "near_boundary_collision",
    "persistent_overlap",
    "escape",
    "converging_near_miss",
    "path_cross_end_clear",
    "parallel_near_miss",
    "diverging",
)
CASE_EXPECTED_LABELS = (1, 1, 1, 0, 0, 0, 0, 0)


def ensure_artifact_dirs() -> None:
    for path in (
        OUTPUT_DIR,
        DATA_DIR,
        CHECKPOINT_DIR,
        EVALUATION_DIR,
        LOG_DIR,
        RUN_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def resolve_experiment_output(path: Path) -> Path:
    """Resolve an output and reject writes outside the clean project folder."""

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    project = PROJECT_DIR.resolve()
    if candidate != project and project not in candidate.parents:
        raise ValueError(f"Output path must stay inside {project}: {candidate}")
    return candidate


def safe_run_directory(run_name: str) -> Path:
    """Return a write-once run directory for a simple identifier."""

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError(
            "--run-name must contain only letters, numbers, '.', '_' or '-'"
        )
    return resolve_experiment_output(RUN_DIR / run_name)
