"""Fixed-world-frame raw-five graphs for discrete collision checking."""

from __future__ import annotations

from typing import Dict, Iterable, List, Literal, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from .raw_model import COORDINATE_FRAME, INPUT_DIM


Cell = Tuple[int, int]
MessageMode = Literal["full", "agents_only", "obstacles_only"]
MESSAGE_MODES = ("full", "agents_only", "obstacles_only")


def obstacle_id(cell: Cell, size: int) -> int:
    return 10_000 + int(cell[1]) * int(size) + int(cell[0])


def _cell(value: object, *, name: str, size: int) -> Cell:
    try:
        x, y = value  # type: ignore[misc]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a two-dimensional cell") from error
    if isinstance(x, bool) or isinstance(y, bool):
        raise ValueError(f"{name} coordinates must be integers")
    if int(x) != x or int(y) != y:
        raise ValueError(f"{name} coordinates must be integers")
    cell = (int(x), int(y))
    if not (0 <= cell[0] < size and 0 <= cell[1] < size):
        raise ValueError(f"{name} is outside the {size}x{size} grid: {cell}")
    return cell


def _agent_id(agent: object) -> int:
    if not hasattr(agent, "agent_id"):
        raise TypeError("Every agent must expose agent_id")
    value = getattr(agent, "agent_id")
    if isinstance(value, bool):
        raise ValueError("agent_id must be an integer")
    try:
        converted = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid agent_id: {value!r}") from error
    if converted != value:
        raise ValueError(f"agent_id must be an integer: {value!r}")
    return converted


def _is_active(agent: object) -> bool:
    return bool(getattr(agent, "active", True))


def build_raw5_graph(
    agents: Sequence[object],
    proposals: Mapping[int, Cell],
    obstacle_cells: Iterable[Cell],
    size: int,
    *,
    labels: np.ndarray | torch.Tensor | Sequence[float] | None = None,
    message_mode: MessageMode = "full",
) -> Tuple[Data, List[int], List[Dict[str, object]]]:
    """Build one raw-five graph while preserving nodes across message modes.

    Active movers are placed first and are the only prediction targets.
    Inactive agents remain sender-only physical occupants.  Every obstacle cell
    is a sender-only node.  ``message_mode`` filters sources but never removes
    or reorders nodes, enabling controlled full/agent/obstacle inference passes.

    The fixed grid origin ``((size - 1) / 2, (size - 1) / 2)`` is subtracted
    from current and future coordinates.  It depends only on grid size, so
    adding an obstacle or passive agent cannot change any existing node row.
    No coordinate scaling or relative pair feature is applied.  Obstacles and
    inactive agents have future=current.
    """

    if isinstance(size, bool) or int(size) != size or int(size) < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    size = int(size)
    if message_mode not in MESSAGE_MODES:
        raise ValueError(
            f"message_mode must be one of {MESSAGE_MODES}, got {message_mode!r}"
        )

    indexed_agents = [(_agent_id(agent), agent) for agent in agents]
    ids = [agent_id for agent_id, _ in indexed_agents]
    if len(ids) != len(set(ids)):
        raise ValueError("Agent IDs must be unique")
    active_agents = sorted(
        (
            (agent_id, agent)
            for agent_id, agent in indexed_agents
            if _is_active(agent)
        ),
        key=lambda item: item[0],
    )
    passive_agents = sorted(
        (
            (agent_id, agent)
            for agent_id, agent in indexed_agents
            if not _is_active(agent)
        ),
        key=lambda item: item[0],
    )
    if not active_agents:
        raise ValueError("At least one active moving agent is required")

    entity_agents = [*active_agents, *passive_agents]
    current_cells: Dict[int, Cell] = {}
    for agent_id, agent in entity_agents:
        if not hasattr(agent, "cell"):
            raise TypeError(f"Agent {agent_id} must expose cell")
        current_cells[agent_id] = _cell(
            getattr(agent, "cell"),
            name=f"agent {agent_id} cell",
            size=size,
        )

    obstacles = sorted(
        {
            _cell(cell, name="obstacle cell", size=size)
            for cell in obstacle_cells
        }
    )
    center = (size - 1) / 2.0
    grid_origin = np.asarray((center, center), dtype=np.float64)

    rows: List[List[float]] = []
    node_meta: List[Dict[str, object]] = []
    for agent_id, agent in entity_agents:
        current = current_cells[agent_id]
        if _is_active(agent):
            if agent_id not in proposals:
                raise ValueError(
                    f"Missing future proposal for active agent {agent_id}"
                )
            future = _cell(
                proposals[agent_id],
                name=f"agent {agent_id} proposal",
                size=size,
            )
        else:
            future = current
        rows.append(
            [
                float(current[0] - grid_origin[0]),
                float(current[1] - grid_origin[1]),
                float(future[0] - grid_origin[0]),
                float(future[1] - grid_origin[1]),
                0.0,
            ]
        )
        node_meta.append(
            {
                "kind": "agent",
                "id": agent_id,
                "cell": list(current),
                "future_cell": list(future),
                "sender_only": not _is_active(agent),
            }
        )

    for cell in obstacles:
        rows.append(
            [
                float(cell[0] - grid_origin[0]),
                float(cell[1] - grid_origin[1]),
                float(cell[0] - grid_origin[0]),
                float(cell[1] - grid_origin[1]),
                1.0,
            ]
        )
        node_meta.append(
            {
                "kind": "obstacle",
                "id": obstacle_id(cell, size),
                "cell": list(cell),
                "future_cell": list(cell),
                "sender_only": True,
            }
        )

    num_movers = len(active_agents)
    num_agent_nodes = len(entity_agents)
    num_nodes = len(rows)
    if message_mode == "full":
        source_indices = range(num_nodes)
    elif message_mode == "agents_only":
        source_indices = range(num_agent_nodes)
    else:
        source_indices = range(num_agent_nodes, num_nodes)

    sources: List[int] = []
    targets: List[int] = []
    for source in source_indices:
        for target in range(num_movers):
            if source == target:
                continue
            sources.append(source)
            targets.append(target)
    if sources:
        edge_index = torch.tensor([sources, targets], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    moving_mask = torch.zeros(num_nodes, dtype=torch.bool)
    moving_mask[:num_movers] = True
    obstacle_mask = torch.zeros(num_nodes, dtype=torch.bool)
    obstacle_mask[num_agent_nodes:] = True
    sender_only_mask = torch.ones(num_nodes, dtype=torch.bool)
    sender_only_mask[:num_movers] = False

    y = torch.full((num_nodes,), -1.0, dtype=torch.float32)
    if labels is None:
        label_tensor = torch.zeros(num_movers, dtype=torch.float32)
    else:
        label_tensor = torch.as_tensor(labels, dtype=torch.float32).view(-1)
        if label_tensor.numel() != num_movers:
            raise ValueError(
                f"Expected {num_movers} mover labels, "
                f"got {label_tensor.numel()}"
            )
        if not bool(torch.isfinite(label_tensor).all()):
            raise ValueError("Labels must be finite")
        if not bool(((label_tensor == 0.0) | (label_tensor == 1.0)).all()):
            raise ValueError("Labels must be binary")
    y[:num_movers] = label_tensor

    data = Data(
        x=torch.tensor(rows, dtype=torch.float32),
        edge_index=edge_index,
        y=y,
        moving_mask=moving_mask,
        loss_mask=moving_mask.clone(),
        obstacle_mask=obstacle_mask,
        sender_only_mask=sender_only_mask,
        grid_origin=torch.tensor(
            grid_origin.reshape(1, 2),
            dtype=torch.float32,
        ),
        grid_size=size,
        coordinate_frame=COORDINATE_FRAME,
        num_moving_agents=num_movers,
        num_agent_nodes=num_agent_nodes,
        num_obstacles=len(obstacles),
        message_mode=message_mode,
    )
    validate_raw5_graph(data, message_mode=message_mode)
    return data, [agent_id for agent_id, _ in active_agents], node_meta


def validate_raw5_graph(
    data: Data,
    *,
    message_mode: MessageMode | None = None,
) -> None:
    if data.x.ndim != 2 or data.x.size(1) != INPUT_DIM:
        raise ValueError(
            f"Expected x with shape [nodes, {INPUT_DIM}], "
            f"got {tuple(data.x.shape)}"
        )
    if data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if getattr(data, "coordinate_frame", None) != COORDINATE_FRAME:
        raise ValueError(
            "Graph coordinate_frame does not match the fixed-grid contract"
        )
    grid_size = getattr(data, "grid_size", None)
    if isinstance(grid_size, bool):
        raise ValueError("grid_size must be a positive integer")
    try:
        parsed_grid_size = int(grid_size)
    except (TypeError, ValueError) as error:
        raise ValueError("grid_size must be a positive integer") from error
    if parsed_grid_size != grid_size or parsed_grid_size < 1:
        raise ValueError("grid_size must be a positive integer")
    expected_center = (parsed_grid_size - 1) / 2.0
    expected_origin = torch.tensor(
        [[expected_center, expected_center]],
        dtype=data.x.dtype,
        device=data.x.device,
    )
    grid_origin = getattr(data, "grid_origin", None)
    if (
        not isinstance(grid_origin, torch.Tensor)
        or tuple(grid_origin.shape) != (1, 2)
        or not torch.equal(grid_origin, expected_origin)
    ):
        raise ValueError(
            "grid_origin must equal ((grid_size - 1) / 2) on both axes"
        )
    if not bool(torch.isfinite(data.x).all()):
        raise ValueError("Raw-five node features must be finite")
    absolute_coordinates = (
        data.x[:, :4].reshape(-1, 2) + grid_origin
    )
    if not torch.equal(absolute_coordinates, absolute_coordinates.round()):
        raise ValueError("Centered coordinates must map to integer grid cells")
    if bool(
        (
            (absolute_coordinates < 0)
            | (absolute_coordinates > parsed_grid_size - 1)
        ).any()
    ):
        raise ValueError("Centered coordinates map outside the grid")
    for name in (
        "moving_mask",
        "loss_mask",
        "obstacle_mask",
        "sender_only_mask",
    ):
        mask = getattr(data, name)
        if mask.dtype != torch.bool or mask.numel() != data.num_nodes:
            raise ValueError(f"{name} must be a boolean node mask")
    if not torch.equal(data.moving_mask, data.loss_mask):
        raise ValueError("Only active movers may contribute to the loss")
    if bool((data.moving_mask & data.obstacle_mask).any()):
        raise ValueError("Obstacle nodes cannot be active movers")
    if not bool(data.sender_only_mask[data.obstacle_mask].all()):
        raise ValueError("Every obstacle node must be sender-only")
    if not torch.all(data.y[~data.moving_mask] == -1):
        raise ValueError("Unsupervised node labels must be -1")

    obstacle_flags = data.x[:, 4]
    expected_flags = data.obstacle_mask.to(dtype=data.x.dtype)
    if not torch.equal(obstacle_flags, expected_flags):
        raise ValueError("is_obstacle must be an exact binary node-type flag")
    if bool(data.obstacle_mask.any()):
        obstacle_rows = data.x[data.obstacle_mask]
        if not torch.equal(obstacle_rows[:, :2], obstacle_rows[:, 2:4]):
            raise ValueError("Obstacle future coordinates must equal current")

    if data.edge_index.numel() == 0:
        return
    source, target = data.edge_index
    if not bool(data.moving_mask[target].all()):
        raise ValueError("Only active movers may be edge targets")
    if bool((source == target).any()):
        raise ValueError("Self-message edges are not part of this graph contract")
    if message_mode == "agents_only" and bool(data.obstacle_mask[source].any()):
        raise ValueError("agents_only contains an obstacle sender")
    if message_mode == "obstacles_only" and not bool(
        data.obstacle_mask[source].all()
    ):
        raise ValueError("obstacles_only contains an agent sender")


# Compatibility name used by the preceding discrete experiment.
build_discrete_gat_graph = build_raw5_graph
build_graph = build_raw5_graph


__all__ = [
    "Cell",
    "MESSAGE_MODES",
    "MessageMode",
    "build_discrete_gat_graph",
    "build_graph",
    "build_raw5_graph",
    "obstacle_id",
    "validate_raw5_graph",
]
