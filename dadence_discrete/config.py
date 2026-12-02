"""Frozen configuration for the paired obstacle-blind D* benchmark."""

from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("TRUE_WORLD_DATA_ROOT", PACKAGE_ROOT / "data")).expanduser()
ARTIFACT_ROOT = PACKAGE_ROOT / "outputs" / "gated"
RESULT_ROOT = ARTIFACT_ROOT / "results"
EPISODE_ROOT = RESULT_ROOT / "by_episode"
TRACE_ROOT = ARTIFACT_ROOT / "traces"
ANIMATION_ROOT = ARTIFACT_ROOT / "animations"
MPLCONFIG_ROOT = ARTIFACT_ROOT / ".mplconfig"
MANIFEST_PATH = PACKAGE_ROOT / "evidence" / "discrete" / "selection_manifest.json"
RESULT_PATH = RESULT_ROOT / "benchmark_results.json"
REPORT_PATH = RESULT_ROOT / "RESULTS.md"
ANIMATION_INDEX_PATH = ANIMATION_ROOT / "animation_index.json"
CHECKPOINT_PATH = PACKAGE_ROOT / "checkpoints" / "discrete_raw5.pt"

PROTOCOL_VERSION = (
    "dadence_discrete_final_100_v6_obstacle_blind_dstar_actionspace_v1"
)
SOURCE_SELECTION_VERSION = "dadence_discrete_final_100_v1"
EXPECTED_ORDERED_SOURCE_SHA256 = (
    "5b87e631d3a9877de40b30f3af92cbcf04de985029aed944958767d9c2505c0c"
)
LOADER_VERSION = "true_world_png_binary_xy_v2"
SCENARIO_VERSION = "clustered_grouped_targets_spaced_v2"
SCENARIO_SELECTION_VERSION = "clustered_grouped_targets_v1"
SELECTION_SEED = 20_260_725
DIVISIONS = tuple(f"divided_world_{index}" for index in range(1, 4))
VALID_WORLD_SIZES = (50, 100)
WORLD_COUNTS_BY_DIVISION = {
    "divided_world_1": 34,
    "divided_world_2": 33,
    "divided_world_3": 33,
}
GOAL_COUNTS_BY_DIVISION = {
    "divided_world_1": {"common": 17, "multiple": 17},
    "divided_world_2": {"common": 17, "multiple": 16},
    "divided_world_3": {"common": 16, "multiple": 17},
}
TOTAL_WORLDS = sum(WORLD_COUNTS_BY_DIVISION.values())
AGENT_COUNT_MIN = 7
AGENT_COUNT_MAX = 13
START_MIN_MANHATTAN_SPACING = 2
MULTIPLE_TARGET_MIN = 3
MULTIPLE_TARGET_MAX = 6
GOAL_MODES = ("common", "multiple")
ANIMATION_EPISODE_IDS = (
    "d01_r23_multiple_36b373f7fd",
    "d01_r26_common_ab1cebdc34",
    "d01_r32_common_db34c70e8a",
    "d02_r13_multiple_0ca233062f",
    "d02_r28_common_1e873bf5db",
    "d02_r31_multiple_af2d7e6048",
    "d03_r00_multiple_ce766ceafa",
    "d03_r10_multiple_b5ef3258f6",
    "d03_r11_common_9d6db037c2",
    "d03_r15_common_821b243a9c",
)
TOTAL_ANIMATIONS = len(ANIMATION_EPISODE_IDS)

MAX_STEP_MULTIPLIER = 8
MAX_STEP_FLOOR = 256
MAX_REPAIR_ROUNDS = 16
MAX_CONSECUTIVE_STALLS = 32

# Exact promoted checkpoint contract.
INPUT_DIM = 5
HIDDEN_DIM = 64
NUM_HEADS = 4
HEAD_DIM = HIDDEN_DIM // NUM_HEADS
NODE_FEATURES = (
    "current_x",
    "current_y",
    "future_x",
    "future_y",
    "is_obstacle",
)
COORDINATE_SCALE = 50.0
COORDINATE_FRAME = "fixed_grid_center_origin_divide_50_v1"
COORDINATE_SCALING = "centered_cell_coordinates_divided_by_fixed_50"
GRAPH_CONTRACT = "raw5_largeworld_sender_typed_views_v1"
MESSAGE_MODES = ("full", "agents_only", "obstacles_only")
SAFETY_GATE_POLICY = "full_or_obstacles_only_veto_v1"
RUNTIME_THRESHOLD_POLICY = "checkpoint_zero_fn_anchors_no_margin_v1"
RUNTIME_CAUSE_THRESHOLDS = {
    "full": 0.3972417414188385,
    "agents_only": 0.8153398633003235,
    "obstacles_only": 0.8258088231086731,
}
CONTROLLER_CYCLE_POLICY = (
    "allow_backtracking_repeated_joint_state_one_tick_escape_v3"
)
AVOID_IMMEDIATE_BACKTRACKING = False
NONMOVING_VETO_POLICY = "ignore_conflict_free_wait_veto_for_control_v1"
DSTAR_CONTROLLER_POLICY = (
    "obstacle_blind_dstar_shared_obstacles_private_agents_v3"
)
PAIRED_KNOWN_MAP_MANIFEST_SHA256 = (
    "01a2479c75e920f71d11d3eec4ad4a4b1ee6174f5a88009261471bd792358d99"
)
EXPECTED_PAIRED_EPISODES_SHA256 = (
    "86291b3d29486182e98652d330ac3616a3991b4e56208a1540e91d8a9f823b4d"
)
PILOT_EPISODE_ID = "d02_r13_multiple_0ca233062f"
DATASET_SCHEMA_VERSION = (
    "raw5_largeworld_embedded_dense_collision_closed_v2"
)
TRAINED_WORLD_SIZES = (50, 60, 70, 80, 90, 100)
TRAINED_AGENT_COUNT_RANGE = (2, 6)
OBSTACLE_SENDER_RUNTIME_POLICY = "joint_one_step_union_global_v1"


def ensure_artifact_directories() -> None:
    for path in (
        ARTIFACT_ROOT,
        RESULT_ROOT,
        EPISODE_ROOT,
        TRACE_ROOT,
        ANIMATION_ROOT,
        MPLCONFIG_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "AGENT_COUNT_MAX",
    "AGENT_COUNT_MIN",
    "ANIMATION_EPISODE_IDS",
    "ANIMATION_INDEX_PATH",
    "ANIMATION_ROOT",
    "ARTIFACT_ROOT",
    "AVOID_IMMEDIATE_BACKTRACKING",
    "CHECKPOINT_PATH",
    "CONTROLLER_CYCLE_POLICY",
    "COORDINATE_FRAME",
    "COORDINATE_SCALE",
    "COORDINATE_SCALING",
    "DATASET_SCHEMA_VERSION",
    "DATA_ROOT",
    "DIVISIONS",
    "DSTAR_CONTROLLER_POLICY",
    "EPISODE_ROOT",
    "EXPECTED_ORDERED_SOURCE_SHA256",
    "GOAL_MODES",
    "GOAL_COUNTS_BY_DIVISION",
    "GRAPH_CONTRACT",
    "HEAD_DIM",
    "HIDDEN_DIM",
    "INPUT_DIM",
    "LOADER_VERSION",
    "MANIFEST_PATH",
    "MAX_CONSECUTIVE_STALLS",
    "MAX_REPAIR_ROUNDS",
    "MAX_STEP_FLOOR",
    "MAX_STEP_MULTIPLIER",
    "MESSAGE_MODES",
    "MPLCONFIG_ROOT",
    "MULTIPLE_TARGET_MAX",
    "MULTIPLE_TARGET_MIN",
    "NODE_FEATURES",
    "NONMOVING_VETO_POLICY",
    "NUM_HEADS",
    "OBSTACLE_SENDER_RUNTIME_POLICY",
    "PAIRED_KNOWN_MAP_MANIFEST_SHA256",
    "PACKAGE_ROOT",
    "PROTOCOL_VERSION",
    "REPORT_PATH",
    "RESULT_PATH",
    "RESULT_ROOT",
    "RUNTIME_CAUSE_THRESHOLDS",
    "RUNTIME_THRESHOLD_POLICY",
    "SAFETY_GATE_POLICY",
    "SCENARIO_VERSION",
    "SCENARIO_SELECTION_VERSION",
    "SELECTION_SEED",
    "EXPECTED_PAIRED_EPISODES_SHA256",
    "PILOT_EPISODE_ID",
    "SOURCE_SELECTION_VERSION",
    "START_MIN_MANHATTAN_SPACING",
    "TOTAL_ANIMATIONS",
    "TOTAL_WORLDS",
    "TRACE_ROOT",
    "TRAINED_AGENT_COUNT_RANGE",
    "TRAINED_WORLD_SIZES",
    "VALID_WORLD_SIZES",
    "WORLD_COUNTS_BY_DIVISION",
    "ensure_artifact_directories",
]
