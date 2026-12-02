"""Dynamic obstacle-sender selection for discrete one-step GAT checks.

The collision GAT evaluates one cardinal grid action per active agent.  An
obstacle outside every agent's one-step action space cannot be entered during
that timestamp, so it does not need to participate in that timestamp's
message-passing graph.
"""

from __future__ import annotations

from collections.abc import Set
from typing import Iterable, Literal, Sequence


Cell = tuple[int, int]
ObstacleSenderScope = Literal["action_space", "all"]
OBSTACLE_SENDER_SCOPES = ("action_space", "all")
OBSTACLE_SENDER_POLICY_VERSIONS = {
    "action_space": "joint_one_step_union_global_v1",
    "all": "all_world_obstacles_v1",
}
ONE_STEP_DELTAS = (
    (0, 0),   # wait
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _validate_size(size: int) -> int:
    if isinstance(size, bool) or int(size) != size or int(size) < 1:
        raise ValueError("size must be a positive integer")
    return int(size)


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


def one_step_action_space(cell: Cell, size: int) -> frozenset[Cell]:
    """Return wait plus every in-bounds four-connected action from ``cell``."""

    size = _validate_size(size)
    x, y = _cell(cell, name="agent cell", size=size)
    return frozenset(
        (x + dx, y + dy)
        for dx, dy in ONE_STEP_DELTAS
        if 0 <= x + dx < size and 0 <= y + dy < size
    )


def joint_one_step_action_space(
    agent_cells: Iterable[Cell],
    size: int,
) -> frozenset[Cell]:
    """Return the union of all active agents' one-step action spaces."""

    size = _validate_size(size)
    cells = tuple(
        _cell(value, name="agent cell", size=size)
        for value in agent_cells
    )
    if not cells:
        raise ValueError("at least one active agent cell is required")
    return frozenset(
        action
        for cell in cells
        for action in one_step_action_space(cell, size)
    )


def select_obstacle_senders(
    obstacle_cells: Iterable[Cell],
    joint_action_space: Iterable[Cell],
    *,
    size: int,
    scope: ObstacleSenderScope = "action_space",
) -> frozenset[Cell]:
    """Select obstacle nodes supplied to the GAT for one timestamp.

    ``action_space`` keeps only obstacles in the joint one-step action space.
    ``all`` is the reproducibility fallback for the earlier dense-world input.
    """

    size = _validate_size(size)
    if scope not in OBSTACLE_SENDER_SCOPES:
        raise ValueError(
            f"scope must be one of {OBSTACLE_SENDER_SCOPES}, got {scope!r}"
        )
    obstacles = frozenset(
        _cell(value, name="obstacle cell", size=size)
        for value in obstacle_cells
    )
    if scope == "all":
        return obstacles
    actions = frozenset(
        _cell(value, name="action-space cell", size=size)
        for value in joint_action_space
    )
    return obstacles & actions


def action_space_obstacle_senders(
    agent_cells: Sequence[Cell] | Iterable[Cell],
    obstacle_cells: Iterable[Cell],
    *,
    size: int,
    scope: ObstacleSenderScope = "action_space",
) -> tuple[frozenset[Cell], frozenset[Cell]]:
    """Return ``(joint_action_space, selected_obstacle_senders)``."""

    actions = joint_one_step_action_space(agent_cells, size)
    # ``simulate_discrete_scenario`` supplies the frozenset already validated
    # once by ``_world_cells``. Iterate over at most 5A action cells and use
    # O(1) set membership instead of rescanning thousands of world obstacles.
    if scope == "action_space" and isinstance(obstacle_cells, Set):
        return actions, frozenset(
            action for action in actions if action in obstacle_cells
        )
    selected = select_obstacle_senders(
        obstacle_cells,
        actions,
        size=size,
        scope=scope,
    )
    return actions, selected


__all__ = [
    "Cell",
    "OBSTACLE_SENDER_SCOPES",
    "OBSTACLE_SENDER_POLICY_VERSIONS",
    "ONE_STEP_DELTAS",
    "ObstacleSenderScope",
    "action_space_obstacle_senders",
    "joint_one_step_action_space",
    "one_step_action_space",
    "select_obstacle_senders",
]
