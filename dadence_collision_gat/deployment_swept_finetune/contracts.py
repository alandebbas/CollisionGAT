"""Immutable contracts for deployment-matched swept fine-tuning."""

from __future__ import annotations


FEATURE_NAMES = (
    "centered_current_x",
    "centered_current_y",
    "centered_declared_x",
    "centered_declared_y",
    "step_size",
    "radius_or_square_half_size",
    "is_obstacle",
)

# The network, feature, and geometry contracts remain unchanged.  Graph v2
# introduced per-receiver obstacle broad-phase edges.  Graph v3 applies the
# corresponding lossless one-step reach bound to agent senders as well.  No
# relative quantity is added to the node features; reach is used only to omit
# a sender that provably cannot collide with that receiver during this step.
MODEL_CONTRACT_ID = (
    "continuous_swept_raw7_agent_centroid_pq__mh4_pairwise_concat__"
    "euclidean_square_v1"
)
LEGACY_GRAPH_CONTRACT_ID = "continuous_swept_raw7_agent_centroid_pq_graph_v1"
PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID = (
    "continuous_swept_raw7_agent_centroid_pq_"
    "per_receiver_obstacle_edges_v2"
)
GRAPH_CONTRACT_ID = (
    "continuous_swept_raw7_agent_centroid_pq_"
    "per_receiver_one_step_reachable_sender_edges_v3"
)
SOURCE_GRAPH_CONTRACT_IDS = (
    LEGACY_GRAPH_CONTRACT_ID,
    PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
)
GEOMETRY_CONTRACT_ID = "synchronous_disc_disc__euclidean_disc_square_v1"

DATASET_CONTRACT_ID = "continuous_deployment_matched_swept_raw7_groups_v6"
GENERATOR_VERSION = "deployment_dense_cells_hard_negatives_v5"
SPLIT_VERSION = "sha256_group_partition_train_val_cal_test_v1"

VIEW_ALL = "all"
VIEW_AGENT = "agent"
VIEW_OBSTACLE = "obstacle"
VIEWS = (VIEW_ALL, VIEW_AGENT, VIEW_OBSTACLE)

CANONICAL_ARCHITECTURE = {
    "input_dim": 7,
    "hidden_dim": 64,
    "num_heads": 4,
    "head_dim": 16,
    "dropout": 0.10,
}
CANONICAL_PARAMETER_COUNT = 29_381
