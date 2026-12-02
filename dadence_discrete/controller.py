"""Obstacle-blind per-agent D* Lite planners with learned edge memory."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .dstar_memory import (
    AgentPlanner,
    CollisionControllerMemory,
    SharedObstacleMemory,
)


Cell = tuple[int, int]


@dataclass(frozen=True)
class ControllerUpdate:
    """One controller-memory change emitted into the scientific trace."""

    kind: str
    agent_id: int
    source: Cell
    target: Cell
    action: str
    cause: str
    probability: float
    memory_payload: dict[str, object] | None = None

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {
            "type": self.kind,
            "agent_id": self.agent_id,
            "from": list(self.source),
            "cell": list(self.target),
            "action": self.action,
            "cause": self.cause,
            "probability": float(self.probability),
        }
        if self.memory_payload is not None:
            result["memory"] = self.memory_payload
        return result


class ObstacleBlindDStarController:
    """One complete-grid D* instance per agent.

    True obstacles are never supplied here. A cell becomes globally blocked
    only after the GAT attributes a rejected proposal to an obstacle. Agent
    conflicts create directed blocks local to one agent for the current tick.
    """

    def __init__(
        self,
        size: int,
        starts: Sequence[Cell],
        goals: Sequence[Cell],
        *,
        avoid_immediate_backtracking: bool = True,
    ) -> None:
        if len(starts) != len(goals) or not starts:
            raise ValueError("starts and goals must be nonempty and aligned")
        planners = {
            agent_id: AgentPlanner.obstacle_blind(
                agent_id,
                size,
                tuple(starts[agent_id]),
                tuple(goals[agent_id]),
            )
            for agent_id in range(len(starts))
        }
        # ``goal`` is retained only for compatibility with the old container;
        # all goal-sensitive logic below uses the complete protected set.
        self.memory = CollisionControllerMemory(
            size=int(size),
            goal=tuple(goals[0]),
            planners=planners,
            shared=SharedObstacleMemory(int(size)),
        )
        self.size = int(size)
        self.goals = {
            agent_id: tuple(goal)
            for agent_id, goal in enumerate(goals)
        }
        self.protected_goals = frozenset(self.goals.values())
        # Starts and assigned goals are valid by the frozen scenario
        # contract. Every subsequently accepted/visited cell is also valid
        # controller knowledge. This prevents an obstacle-attribution false
        # positive from permanently erasing a cell already known traversable.
        self.known_free_cells = {
            tuple(cell) for cell in starts
        } | set(self.protected_goals)
        self.avoid_immediate_backtracking = bool(
            avoid_immediate_backtracking
        )
        self.previous_cells: dict[int, Cell] = {}
        self._joint_state_visits: dict[
            tuple[int, tuple[tuple[int, Cell], ...]],
            int,
        ] = {}

    @property
    def known_obstacle_cells(self) -> frozenset[Cell]:
        return self.memory.shared.known_cells

    def begin_tick(
        self,
        tick: int,
    ) -> tuple[list[dict[str, object]], dict[int, int]]:
        """Restore every prior one-tick private edge block."""

        return self.memory.begin_tick(tick)

    def _add_private_block(
        self,
        agent_id: int,
        source: Cell,
        target: Cell,
        *,
        tick: int,
        repair_round: int,
        probability: float,
        reason: str,
    ) -> tuple[dict[str, object] | None, bool]:
        if source == target:
            return None, False
        planner = self.memory.planners[agent_id]
        edge = (source, target)
        if edge in planner.private_blocks:
            return None, False
        block, _expansions = self.memory.add_private_block(
            agent_id,
            edge,
            tick=tick,
            repair_round=repair_round,
            probability=probability,
            reason=reason,
        )
        return block.payload(), True

    def propose(
        self,
        positions: Mapping[int, Cell],
        active_ids: Iterable[int],
        *,
        tick: int,
        repair_round: int,
    ) -> tuple[dict[int, Cell], list[int], list[dict[str, object]]]:
        """Propose one D* edge per agent, retaining final-run cycle memory."""

        ordered_ids = sorted(active_ids)
        proposals: dict[int, Cell] = {}
        no_path: list[int] = []
        cycle_updates: list[dict[str, object]] = []
        if repair_round == 0:
            state_key = (
                len(self.known_obstacle_cells),
                tuple(
                    (
                        agent_id,
                        tuple(positions[agent_id]),
                    )
                    for agent_id in ordered_ids
                ),
            )
            previous_visits = self._joint_state_visits.get(state_key, 0)
            self._joint_state_visits[state_key] = previous_visits + 1
            if previous_visits:
                nominal = {
                    agent_id: self.memory.planners[
                        agent_id
                    ].next_step()
                    for agent_id in ordered_ids
                }
                moving_ids = [
                    agent_id
                    for agent_id in ordered_ids
                    if nominal[agent_id] is not None
                    and tuple(nominal[agent_id])
                    != tuple(positions[agent_id])
                ]
                if moving_ids:
                    selected = moving_ids[
                        (previous_visits - 1) % len(moving_ids)
                    ]
                    source = tuple(positions[selected])
                    target = tuple(nominal[selected])
                    memory_payload, changed = self._add_private_block(
                        selected,
                        source,
                        target,
                        tick=tick,
                        repair_round=repair_round,
                        probability=0.0,
                        reason="controller_repeated_joint_state",
                    )
                    if changed:
                        cycle_updates.append(
                            ControllerUpdate(
                                kind="cycle_memory",
                                agent_id=selected,
                                source=source,
                                target=target,
                                action="private_edge_block_replan",
                                cause="repeated_joint_state",
                                probability=0.0,
                                memory_payload=memory_payload,
                            ).payload()
                        )

        for agent_id in ordered_ids:
            current = tuple(positions[agent_id])
            planner = self.memory.planners[agent_id]
            step = planner.next_step()
            if step is None:
                proposals[agent_id] = current
                no_path.append(agent_id)
                continue

            previous = self.previous_cells.get(agent_id)
            if (
                self.avoid_immediate_backtracking
                and previous is not None
                and step == previous
                and (current, previous) not in planner.private_blocks
            ):
                alternatives = [
                    neighbor
                    for neighbor in planner.dstar.neighbors(current)
                    if neighbor != previous
                    and math.isfinite(
                        planner.dstar.cost(current, neighbor)
                        + planner.dstar.g[neighbor]
                    )
                ]
                if alternatives:
                    memory_payload, changed = self._add_private_block(
                        agent_id,
                        current,
                        previous,
                        tick=tick,
                        repair_round=repair_round,
                        probability=0.0,
                        reason="controller_anti_immediate_backtrack",
                    )
                    if changed:
                        cycle_updates.append(
                            ControllerUpdate(
                                kind="cycle_memory",
                                agent_id=agent_id,
                                source=current,
                                target=previous,
                                action="private_edge_block",
                                cause="immediate_backtrack",
                                probability=0.0,
                                memory_payload=memory_payload,
                            ).payload()
                        )
                        step = planner.next_step()
            if step is None:
                proposals[agent_id] = current
                no_path.append(agent_id)
            else:
                proposals[agent_id] = tuple(step)
        return proposals, no_path, cycle_updates

    def apply_priority_blocks(
        self,
        positions: Mapping[int, Cell],
        proposals: Mapping[int, Cell],
        interventions: Sequence[Mapping[str, object]],
        *,
        tick: int,
        repair_round: int,
    ) -> tuple[list[dict[str, object]], bool]:
        """Turn deterministic priority losers into one-tick private blocks."""

        payloads: list[dict[str, object]] = []
        changed = False
        for source_intervention in interventions:
            agent_id = int(source_intervention["blocked_agent"])
            source = tuple(positions[agent_id])
            target = tuple(proposals[agent_id])
            memory_payload, is_new = self._add_private_block(
                agent_id,
                source,
                target,
                tick=tick,
                repair_round=repair_round,
                probability=0.0,
                reason=f"priority_{source_intervention['type']}",
            )
            intervention = dict(source_intervention)
            intervention["action"] = (
                "private_edge_block_replan" if is_new else "wait"
            )
            if memory_payload is not None:
                intervention["memory"] = memory_payload
            payloads.append(intervention)
            changed = changed or is_new
        return payloads, changed

    def apply_gat_vetoes(
        self,
        positions: Mapping[int, Cell],
        proposals: Mapping[int, Cell],
        assessment: object,
        *,
        tick: int,
        repair_round: int,
        unsafe_agent_ids: Sequence[int] | None = None,
    ) -> tuple[list[dict[str, object]], bool]:
        """Translate GAT causes into permanent/shared or temporary/private state."""

        raw_unsafe_agents = {
            int(value) for value in assessment.unsafe_agents
        }
        unsafe_agents = sorted(
            raw_unsafe_agents
            if unsafe_agent_ids is None
            else {int(value) for value in unsafe_agent_ids}
        )
        if not set(unsafe_agents) <= raw_unsafe_agents:
            raise ValueError(
                "control unsafe IDs must be a subset of raw GAT unsafe IDs"
            )
        passes = assessment.passes
        causes = assessment.causes
        updates: list[dict[str, object]] = []
        changed = False

        for agent_id in unsafe_agents:
            source = tuple(positions[agent_id])
            target = tuple(proposals[agent_id])
            cause = str(causes[agent_id])
            obstacle_hit = bool(
                passes["obstacles_only"].predictions[agent_id]
            )
            if source == target:
                updates.append(
                    ControllerUpdate(
                        kind="gat_veto",
                        agent_id=agent_id,
                        source=source,
                        target=target,
                        action="uncommitted_wait",
                        cause=cause,
                        probability=float(
                            passes["full"].probabilities[agent_id]
                        ),
                    ).payload()
                )
                continue

            if obstacle_hit and target not in self.known_free_cells:
                probability = float(
                    passes["obstacles_only"].probabilities[agent_id]
                )
                discovery, is_new, _expansions = (
                    self.memory.learn_shared_obstacle(
                        target,
                        tick=tick,
                        repair_round=repair_round,
                        evidence_agent=agent_id,
                        probability=probability,
                    )
                )
                updates.append(
                    ControllerUpdate(
                        kind="gat_obstacle_veto",
                        agent_id=agent_id,
                        source=source,
                        target=target,
                        action=(
                            "shared_permanent_block_replan"
                            if is_new
                            else "already_shared"
                        ),
                        cause=cause,
                        probability=probability,
                        memory_payload=discovery.payload(),
                    ).payload()
                )
                changed = changed or is_new
                continue

            probability = float(
                (
                    passes["obstacles_only"]
                    if obstacle_hit
                    else passes["full"]
                ).probabilities[agent_id]
            )
            reason = (
                "gat_obstacle_known_free_protected"
                if obstacle_hit and target in self.known_free_cells
                else f"gat_{cause}_collision"
            )
            memory_payload, is_new = self._add_private_block(
                agent_id,
                source,
                target,
                tick=tick,
                repair_round=repair_round,
                probability=probability,
                reason=reason,
            )
            updates.append(
                ControllerUpdate(
                    kind="gat_private_veto",
                    agent_id=agent_id,
                    source=source,
                    target=target,
                    action=(
                        "private_edge_block_replan" if is_new else "wait"
                    ),
                    cause=cause,
                    probability=probability,
                    memory_payload=memory_payload,
                ).payload()
            )
            changed = changed or is_new
        return updates, changed

    def commit(
        self,
        positions: dict[int, Cell],
        proposals: Mapping[int, Cell],
        active_ids: Iterable[int],
    ) -> None:
        """Advance every active D* start after an accepted joint action."""

        for agent_id in sorted(active_ids):
            source = tuple(positions[agent_id])
            target = tuple(proposals[agent_id])
            if source != target:
                self.previous_cells[agent_id] = source
            self.known_free_cells.add(target)
            positions[agent_id] = target
            self.memory.planners[agent_id].move_start(target)


__all__ = ["ObstacleBlindDStarController"]
