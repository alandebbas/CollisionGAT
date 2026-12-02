"""Discrete agents and exact collision-cause labels.

The exact functions in this module are intended for supervised dataset
generation and post-decision audit.  Online planning must branch only on GAT
outputs and controller-visible positions/proposals, never on these labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .grid import Cell


@dataclass
class DiscreteAgent:
    """One moving cell occupant.

    The common goal is an absorbing exit.  Calling :meth:`retire` removes the
    agent from subsequent physical collision graphs while retaining its final
    cell and arrival tick for trace generation.
    """

    agent_id: int
    cell: Cell
    goal: Cell
    active: bool = True
    arrived_tick: int | None = None

    def retire(self, tick: int) -> None:
        if self.cell != self.goal:
            raise ValueError("An agent can retire only after entering the goal")
        self.active = False
        self.arrived_tick = int(tick)


@dataclass(frozen=True)
class ExactCauseLabels:
    """Per-active-agent binary labels for any, agent, and obstacle causes."""

    mover_ids: Tuple[int, ...]
    any_collision: np.ndarray
    agent_collision: np.ndarray
    obstacle_collision: np.ndarray
    events: Tuple[Dict[str, object], ...]

    def labels_by_agent(self) -> Dict[int, Dict[str, int]]:
        return {
            agent_id: {
                "any": int(self.any_collision[index]),
                "agent": int(self.agent_collision[index]),
                "obstacle": int(self.obstacle_collision[index]),
            }
            for index, agent_id in enumerate(self.mover_ids)
        }

    @property
    def cause_codes(self) -> np.ndarray:
        """Return 0=safe, 1=agent, 2=obstacle, 3=mixed."""

        return (
            self.agent_collision.astype(np.int64)
            + 2 * self.obstacle_collision.astype(np.int64)
        )


def _active_agents(agents: Sequence[DiscreteAgent]) -> List[DiscreteAgent]:
    return sorted(
        (agent for agent in agents if agent.active),
        key=lambda agent: agent.agent_id,
    )


def exact_discrete_cause_labels(
    agents: Sequence[DiscreteAgent],
    proposals: Mapping[int, Cell],
    obstacle_cells: frozenset[Cell],
) -> ExactCauseLabels:
    """Compute exact one-step discrete collision labels.

    Agent collisions are same-destination occupancy or head-on edge swaps.
    Obstacle collisions are entries into obstacle cells.  An action can have
    both causes, which is represented by both cause arrays being one.
    """

    movers = _active_agents(agents)
    missing = [
        agent.agent_id
        for agent in movers
        if agent.agent_id not in proposals
    ]
    if missing:
        raise KeyError(f"Missing proposals for active agents: {missing}")

    mover_ids = tuple(agent.agent_id for agent in movers)
    index_by_id = {
        agent_id: index for index, agent_id in enumerate(mover_ids)
    }
    agent_labels = np.zeros(len(movers), dtype=np.float32)
    obstacle_labels = np.zeros(len(movers), dtype=np.float32)
    events: List[Dict[str, object]] = []

    for agent in movers:
        target = proposals[agent.agent_id]
        if target in obstacle_cells:
            obstacle_labels[index_by_id[agent.agent_id]] = 1.0
            events.append(
                {
                    "type": "obstacle_cell",
                    "cause": "obstacle",
                    "agent": agent.agent_id,
                    "cell": list(target),
                }
            )

    physical_agents = sorted(agents, key=lambda agent: agent.agent_id)
    destinations: Dict[Cell, List[int]] = {}
    for agent in physical_agents:
        target = proposals.get(agent.agent_id, agent.cell)
        destinations.setdefault(target, []).append(agent.agent_id)
    for target, claimants in sorted(destinations.items()):
        if len(claimants) < 2:
            continue
        ordered = sorted(claimants)
        active_claimants = [
            agent_id for agent_id in ordered if agent_id in index_by_id
        ]
        if not active_claimants:
            continue
        for agent_id in active_claimants:
            agent_labels[index_by_id[agent_id]] = 1.0
        events.append(
            {
                "type": "same_destination",
                "cause": "agent",
                "agents": ordered,
                "cell": list(target),
            }
        )

    for left_index, left in enumerate(physical_agents):
        left_target = proposals.get(left.agent_id, left.cell)
        for right in physical_agents[left_index + 1 :]:
            right_target = proposals.get(right.agent_id, right.cell)
            if (
                left_target == right.cell
                and right_target == left.cell
                and left.cell != right.cell
            ):
                active_pair = [
                    agent_id
                    for agent_id in (left.agent_id, right.agent_id)
                    if agent_id in index_by_id
                ]
                if not active_pair:
                    continue
                for agent_id in active_pair:
                    agent_labels[index_by_id[agent_id]] = 1.0
                events.append(
                    {
                        "type": "head_on_swap",
                        "cause": "agent",
                        "agents": [left.agent_id, right.agent_id],
                        "edge": [list(left.cell), list(right.cell)],
                    }
                )

    any_labels = np.maximum(agent_labels, obstacle_labels)
    return ExactCauseLabels(
        mover_ids=mover_ids,
        any_collision=any_labels,
        agent_collision=agent_labels,
        obstacle_collision=obstacle_labels,
        events=tuple(events),
    )


def exact_discrete_labels(
    agents: Sequence[DiscreteAgent],
    proposals: Mapping[int, Cell],
    obstacle_cells: frozenset[Cell],
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """Compatibility wrapper returning the historical any-collision labels."""

    result = exact_discrete_cause_labels(agents, proposals, obstacle_cells)
    return result.any_collision, list(result.events)


__all__ = [
    "DiscreteAgent",
    "ExactCauseLabels",
    "exact_discrete_cause_labels",
    "exact_discrete_labels",
]
