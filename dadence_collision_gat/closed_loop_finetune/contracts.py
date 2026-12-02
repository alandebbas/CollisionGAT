"""Immutable contracts for controller-state hard-negative mining."""

from __future__ import annotations


MINING_SCHEMA_VERSION = "continuous_closed_loop_mining_manifest_v1"
MINING_CONTRACT_ID = (
    "locked_dev_0_4_actual_controller_proposals__"
    "exact_swept_raw7_per_receiver_graph_v1"
)
TRAINING_CONTRACT_ID = (
    "closed_loop_per_view_class_normalized_bce__"
    "generic_train_replay__positive_stratified_batches__"
    "positive_supported_closed_loop_views__positive_threshold_hinge__"
    "train_replay_worst_positive_source_logit_retention__"
    "original_source_threshold_eligibility_v6"
)

DEVELOPMENT_SUITES = ("synthetic_squares", "divided_world_1")
DEVELOPMENT_EPISODE_INDICES = (0, 1, 2, 3, 4)
TRAIN_EPISODE_INDICES = (0, 1, 2, 3)
VALIDATION_EPISODE_INDICES = (4,)


__all__ = [
    "DEVELOPMENT_EPISODE_INDICES",
    "DEVELOPMENT_SUITES",
    "MINING_CONTRACT_ID",
    "MINING_SCHEMA_VERSION",
    "TRAINING_CONTRACT_ID",
    "TRAIN_EPISODE_INDICES",
    "VALIDATION_EPISODE_INDICES",
]
