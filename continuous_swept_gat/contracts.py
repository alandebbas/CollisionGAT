"""Immutable data and checkpoint contracts for the swept continuous model."""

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

GRAPH_CONTRACT_ID = "continuous_swept_raw7_agent_centroid_pq_graph_v1"
GEOMETRY_CONTRACT_ID = "synchronous_disc_disc__euclidean_disc_square_v1"
MODEL_CONTRACT_ID = (
    "continuous_swept_raw7_agent_centroid_pq__mh4_pairwise_concat__euclidean_square_v1"
)

VIEW_ALL = "all"
VIEW_AGENT = "agent"
VIEW_OBSTACLE = "obstacle"
VIEWS = (VIEW_ALL, VIEW_AGENT, VIEW_OBSTACLE)

LABEL_BY_VIEW = {
    VIEW_ALL: "y_all",
    VIEW_AGENT: "y_agent",
    VIEW_OBSTACLE: "y_obstacle",
}
