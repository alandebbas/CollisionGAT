"""Raw-five graphs in fixed global cell units for sizes through 100.

This changes units, not information.  Every node still has exactly:

    current_x, current_y, future_x, future_y, is_obstacle

Coordinates remain centered by the grid's fixed center and are divided by
50.  The fixed constant is independent of entity membership, keeps a one-cell
step equal to ``0.02`` at every world size, and bounds all 50x50--100x100
benchmark coordinates to approximately ``[-0.99, 0.99]``.
No relative displacement, distance, edge feature, or collision margin is
constructed.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch_geometric.data import Data

from discrete_dstar_gat_raw5.graph import (
    MessageMode,
    build_raw5_graph,
)
from discrete_dstar_gat_raw5.model import INPUT_DIM

from .config import (
    COORDINATE_FRAME as SCALED_COORDINATE_FRAME,
    COORDINATE_SCALE,
    COORDINATE_SCALING,
)

Cell = Tuple[int, int]


def build_scaled_raw5_graph(
    agents: Sequence[object],
    proposals: Mapping[int, Cell],
    obstacle_cells: Iterable[Cell],
    size: int,
    *,
    labels: object | None = None,
    message_mode: MessageMode = "full",
) -> Tuple[Data, List[int], List[Dict[str, object]]]:
    """Build the existing graph contract, then change coordinate units."""

    graph, mover_ids, node_metadata = build_raw5_graph(
        agents,
        proposals,
        obstacle_cells,
        size,
        labels=labels,  # type: ignore[arg-type]
        message_mode=message_mode,
    )
    graph.x = graph.x.clone()
    graph.x[:, :4] = graph.x[:, :4] / COORDINATE_SCALE
    graph.coordinate_frame = SCALED_COORDINATE_FRAME
    graph.coordinate_scaling = COORDINATE_SCALING
    graph.coordinate_scale = COORDINATE_SCALE
    validate_scaled_raw5_graph(graph, message_mode=message_mode)
    return graph, mover_ids, node_metadata


def validate_scaled_raw5_graph(
    graph: Data,
    *,
    message_mode: MessageMode | None = None,
) -> None:
    """Validate raw-five, sender-only, and fixed-scale invariants."""

    if graph.x.ndim != 2 or graph.x.size(1) != INPUT_DIM:
        raise ValueError(f"scaled graph must contain exactly {INPUT_DIM} features")
    if graph.coordinate_frame != SCALED_COORDINATE_FRAME:
        raise ValueError("scaled coordinate-frame contract mismatch")
    if float(graph.coordinate_scale) != COORDINATE_SCALE:
        raise ValueError("coordinate scale must be the fixed value 50")
    if not bool(torch.isfinite(graph.x).all()):
        raise ValueError("scaled raw-five features must be finite")
    if hasattr(graph, "edge_attr") and graph.edge_attr is not None:
        raise ValueError("the raw-five contract forbids engineered edge features")

    obstacle_flags = graph.x[:, 4]
    if not torch.equal(
        obstacle_flags,
        graph.obstacle_mask.to(dtype=graph.x.dtype),
    ):
        raise ValueError("is_obstacle must remain an exact binary type feature")
    if not bool(graph.sender_only_mask[graph.obstacle_mask].all()):
        raise ValueError("every obstacle cell must remain sender-only")
    if bool((graph.moving_mask & graph.obstacle_mask).any()):
        raise ValueError("obstacle cells cannot receive mover predictions")

    grid_size = int(graph.grid_size)
    origin = graph.grid_origin.to(dtype=graph.x.dtype)
    absolute = graph.x[:, :4].reshape(-1, 2) * COORDINATE_SCALE + origin
    if not torch.allclose(
        absolute,
        absolute.round(),
        rtol=0.0,
        atol=1e-5,
    ):
        raise ValueError("scaled coordinates must reconstruct integer cells")
    reconstructed_cells = absolute.round()
    if bool(
        (
            (reconstructed_cells < 0)
            | (reconstructed_cells > grid_size - 1)
        ).any()
    ):
        raise ValueError("scaled coordinates reconstruct outside the grid")

    if graph.edge_index.numel() == 0:
        return
    source, target = graph.edge_index
    if not bool(graph.moving_mask[target].all()):
        raise ValueError("only active movers may receive messages")
    if bool((source == target).any()):
        raise ValueError("self-message edges are forbidden")
    if message_mode == "agents_only" and bool(
        graph.obstacle_mask[source].any()
    ):
        raise ValueError("agents_only contains an obstacle sender")
    if message_mode == "obstacles_only" and not bool(
        graph.obstacle_mask[source].all()
    ):
        raise ValueError("obstacles_only contains a non-obstacle sender")


__all__ = [
    "COORDINATE_SCALE",
    "SCALED_COORDINATE_FRAME",
    "build_scaled_raw5_graph",
    "validate_scaled_raw5_graph",
]
