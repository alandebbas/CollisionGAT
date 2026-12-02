"""Collision-verdict memory layered over independent D* Lite planners.

The module contains no obstacle oracle.  A simulation may add a permanent
shared obstacle only after its GAT attribution policy labels a proposed
transition as obstacle-caused.  Exact labels from :mod:`entities` must remain
training/audit-only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .dstar import DStarLite, INF
from .entities import DiscreteAgent
from .grid import (
    Cell,
    DirectedEdge,
    edge_payload,
    in_bounds,
    incident_directed_edges,
    is_cardinal_edge,
)


def finite_or_none(value: float) -> float | None:
    return None if not math.isfinite(value) else float(value)


def _active_by_id(
    agents: Sequence[DiscreteAgent],
) -> Dict[int, DiscreteAgent]:
    active = [agent for agent in agents if agent.active]
    result = {agent.agent_id: agent for agent in active}
    if len(result) != len(active):
        raise ValueError("Active agent IDs must be unique")
    return result


@dataclass(frozen=True)
class TargetClaimResolution:
    """Deterministic priority decision for agents proposing one target cell."""

    cell: Cell
    claimants: Tuple[int, ...]
    winner: int
    losers: Tuple[int, ...]
    stationary_occupant: int | None

    def payload(self) -> Dict[str, object]:
        return {
            "type": "same_destination",
            "cell": list(self.cell),
            "claimants": list(self.claimants),
            "winner": self.winner,
            "losers": list(self.losers),
            "stationary_occupant": self.stationary_occupant,
            "priority": (
                "stationary_occupant_then_lowest_agent_id"
            ),
        }


@dataclass(frozen=True)
class HeadOnSwap:
    """One pair proposing opposite directions along the same grid edge."""

    agents: Tuple[int, int]
    edge: Tuple[Cell, Cell]
    first_agent_to_replan: int

    def payload(self) -> Dict[str, object]:
        return {
            "type": "head_on_swap",
            "agents": list(self.agents),
            "edge": [list(self.edge[0]), list(self.edge[1])],
            "first_agent_to_replan": self.first_agent_to_replan,
            "priority": "lowest_agent_id_wins_priority",
        }


@dataclass(frozen=True)
class PriorityBlockDecision:
    """A private edge block requested by deterministic conflict priority."""

    agent_id: int
    edge: DirectedEdge
    conflict_type: str
    competing_agents: Tuple[int, ...]
    priority_winner: int

    def payload(self) -> Dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "edge": edge_payload(self.edge),
            "conflict_type": self.conflict_type,
            "competing_agents": list(self.competing_agents),
            "priority_winner": self.priority_winner,
        }


def resolve_same_target_priorities(
    agents: Sequence[DiscreteAgent],
    proposals: Mapping[int, Cell],
) -> Tuple[TargetClaimResolution, ...]:
    """Resolve duplicate target claims without consulting collision labels.

    A current occupant that proposes to wait cannot safely be displaced.
    Otherwise the lowest agent ID has the arbitrary but reproducible priority.
    The function only identifies priority; callers should apply the decisions
    after the GAT has emitted an agent-collision verdict.
    """

    by_id = _active_by_id(agents)
    missing = sorted(set(by_id) - proposals.keys())
    if missing:
        raise KeyError(f"Missing proposals for active agents: {missing}")

    claims: Dict[Cell, List[int]] = {}
    for agent_id in sorted(by_id):
        claims.setdefault(proposals[agent_id], []).append(agent_id)

    result = []
    for cell, claimants_list in sorted(claims.items()):
        if len(claimants_list) < 2:
            continue
        claimants = tuple(sorted(claimants_list))
        stationary = tuple(
            agent_id
            for agent_id in claimants
            if by_id[agent_id].cell == cell
            and proposals[agent_id] == by_id[agent_id].cell
        )
        stationary_occupant = min(stationary) if stationary else None
        winner = (
            stationary_occupant
            if stationary_occupant is not None
            else min(claimants)
        )
        result.append(
            TargetClaimResolution(
                cell=cell,
                claimants=claimants,
                winner=winner,
                losers=tuple(
                    agent_id
                    for agent_id in claimants
                    if agent_id != winner
                ),
                stationary_occupant=stationary_occupant,
            )
        )
    return tuple(result)


def find_head_on_swaps(
    agents: Sequence[DiscreteAgent],
    proposals: Mapping[int, Cell],
) -> Tuple[HeadOnSwap, ...]:
    """Find deterministic pairwise swap conflicts among active agents."""

    by_id = _active_by_id(agents)
    missing = sorted(set(by_id) - proposals.keys())
    if missing:
        raise KeyError(f"Missing proposals for active agents: {missing}")

    ordered_ids = sorted(by_id)
    result = []
    for left_offset, left_id in enumerate(ordered_ids):
        left = by_id[left_id]
        for right_id in ordered_ids[left_offset + 1 :]:
            right = by_id[right_id]
            if (
                proposals[left_id] == right.cell
                and proposals[right_id] == left.cell
                and left.cell != right.cell
            ):
                result.append(
                    HeadOnSwap(
                        agents=(left_id, right_id),
                        edge=(left.cell, right.cell),
                        # The larger ID has lower fixed priority and replans
                        # first.  The repaired joint action must be GAT-checked
                        # again; priority alone never authorizes a swap.
                        first_agent_to_replan=max(left_id, right_id),
                    )
                )
    return tuple(result)


def deterministic_agent_conflict_blocks(
    agents: Sequence[DiscreteAgent],
    proposals: Mapping[int, Cell],
) -> Tuple[PriorityBlockDecision, ...]:
    """Return private blocks implied by known action conflicts.

    This helper uses only current/proposed agent cells.  It should be invoked
    after an agent-cause GAT verdict, not as a replacement collision checker.
    Same-target losers are handled together.  For a swap, the lower-priority
    (larger-ID) agent replans first and the repaired proposal is checked again.
    """

    by_id = _active_by_id(agents)
    decisions: Dict[Tuple[int, DirectedEdge], PriorityBlockDecision] = {}
    for resolution in resolve_same_target_priorities(agents, proposals):
        for loser in resolution.losers:
            edge = (by_id[loser].cell, proposals[loser])
            if edge[0] == edge[1]:
                continue
            decision = PriorityBlockDecision(
                agent_id=loser,
                edge=edge,
                conflict_type="same_destination",
                competing_agents=resolution.claimants,
                priority_winner=resolution.winner,
            )
            decisions[(loser, edge)] = decision

    for swap in find_head_on_swaps(agents, proposals):
        loser = swap.first_agent_to_replan
        edge = (by_id[loser].cell, proposals[loser])
        key = (loser, edge)
        decisions.setdefault(
            key,
            PriorityBlockDecision(
                agent_id=loser,
                edge=edge,
                conflict_type="head_on_swap",
                competing_agents=swap.agents,
                priority_winner=min(swap.agents),
            ),
        )
    return tuple(
        sorted(
            decisions.values(),
            key=lambda item: (
                item.agent_id,
                item.edge[0],
                item.edge[1],
                item.conflict_type,
            ),
        )
    )


@dataclass(frozen=True)
class PrivateDirectedBlock:
    """One agent-local rejected action, valid for exactly one control tick."""

    block_id: str
    agent_id: int
    edge: DirectedEdge
    created_tick: int
    created_round: int
    expires_tick: int
    probability: float
    reason: str = "gat_agent_collision"

    def payload(
        self,
        *,
        restored_cost: float | None = None,
    ) -> Dict[str, object]:
        result: Dict[str, object] = {
            "id": self.block_id,
            "scope": "private_agent",
            "lifetime": "one_tick",
            "agent_id": self.agent_id,
            "edge": edge_payload(self.edge),
            "created_tick": self.created_tick,
            "created_round": self.created_round,
            "expires_tick": self.expires_tick,
            "probability": float(self.probability),
            "reason": self.reason,
        }
        if restored_cost is not None:
            result["restored_cost"] = finite_or_none(restored_cost)
        return result


@dataclass(frozen=True)
class SharedObstacleDiscovery:
    """A GAT-attributed obstacle cell shared permanently by all planners."""

    discovery_id: str
    cell: Cell
    blocked_edges: Tuple[DirectedEdge, ...]
    discovered_tick: int
    discovered_round: int
    evidence_agent: int
    probability: float

    def payload(self) -> Dict[str, object]:
        return {
            "id": self.discovery_id,
            "scope": "shared_global",
            "lifetime": "permanent",
            "cell": list(self.cell),
            "blocked_edges": [
                edge_payload(edge) for edge in self.blocked_edges
            ],
            "discovered_tick": self.discovered_tick,
            "discovered_round": self.discovered_round,
            "evidence_agent": self.evidence_agent,
            "probability": float(self.probability),
            "reason": "gat_obstacle_collision",
        }


@dataclass
class AgentPlanner:
    """One obstacle-blind D* instance plus one-tick private overlays."""

    agent_id: int
    dstar: DStarLite
    size: int
    private_blocks: Dict[DirectedEdge, PrivateDirectedBlock] = field(
        default_factory=dict
    )
    private_counter: int = 0

    @classmethod
    def obstacle_blind(
        cls,
        agent_id: int,
        size: int,
        start: Cell,
        goal: Cell,
    ) -> "AgentPlanner":
        return cls(
            agent_id=int(agent_id),
            dstar=DStarLite(size, start, goal),
            size=int(size),
        )

    @property
    def path_cost(self) -> float:
        return self.dstar.path_cost

    def path(self) -> List[Cell]:
        return self.dstar.path()

    def next_step(self) -> Cell | None:
        return self.dstar.next_step()

    def move_start(self, cell: Cell) -> int:
        return self.dstar.move_start(cell)

    def active_private_payloads(self) -> List[Dict[str, object]]:
        return [
            block.payload()
            for block in sorted(
                self.private_blocks.values(),
                key=lambda item: item.block_id,
            )
        ]

    def add_private_block(
        self,
        edge: DirectedEdge,
        *,
        tick: int,
        repair_round: int,
        probability: float,
        shared_obstacle_cells: Iterable[Cell] = (),
        reason: str = "gat_agent_collision",
    ) -> Tuple[PrivateDirectedBlock, int]:
        """Block ``edge`` in this planner through the end of ``tick`` only."""

        if not is_cardinal_edge(edge, self.size):
            raise ValueError(f"Private block is not a cardinal edge: {edge}")
        shared = set(shared_obstacle_cells)
        if edge[0] in shared or edge[1] in shared:
            raise ValueError(
                "A permanently shared obstacle edge needs no private block"
            )
        existing = self.private_blocks.get(edge)
        if existing is not None and existing.created_tick == tick:
            return existing, 0
        if existing is not None and existing.expires_tick <= tick:
            del self.private_blocks[edge]
        elif existing is not None:
            raise RuntimeError(
                "Private block from a previous tick was not expired first"
            )

        self.private_counter += 1
        block = PrivateDirectedBlock(
            block_id=(
                f"private-t{tick:04d}-r{repair_round:02d}-"
                f"a{self.agent_id}-{self.private_counter:04d}"
            ),
            agent_id=self.agent_id,
            edge=edge,
            created_tick=int(tick),
            created_round=int(repair_round),
            expires_tick=int(tick) + 1,
            probability=float(probability),
            reason=reason,
        )
        self.private_blocks[edge] = block
        expansions = self.dstar.apply_edge_updates(
            ((edge[0], edge[1], INF),)
        )
        return block, expansions

    def expire_private_blocks(
        self,
        tick: int,
        shared_obstacle_cells: Iterable[Cell],
    ) -> Tuple[List[Dict[str, object]], int]:
        """Expire prior-tick private blocks without reopening shared obstacles."""

        shared = set(shared_obstacle_cells)
        expired_edges = sorted(
            (
                edge
                for edge, block in self.private_blocks.items()
                if block.expires_tick <= tick
            ),
            key=lambda edge: (edge[0], edge[1]),
        )
        if not expired_edges:
            return [], 0

        payloads = []
        updates = []
        for edge in expired_edges:
            block = self.private_blocks.pop(edge)
            restored_cost = (
                INF
                if edge[0] in shared or edge[1] in shared
                else 1.0
            )
            payloads.append(block.payload(restored_cost=restored_cost))
            updates.append((edge[0], edge[1], restored_cost))
        expansions = self.dstar.apply_edge_updates(updates)
        return payloads, expansions

    def apply_shared_obstacle(self, cell: Cell) -> int:
        """Permanently block all edges incident to ``cell`` in this planner."""

        if not in_bounds(cell, self.size):
            raise ValueError(f"Shared obstacle is outside the grid: {cell}")
        return self.dstar.apply_edge_updates(
            (
                (source, target, INF)
                for source, target in incident_directed_edges(cell, self.size)
            )
        )


@dataclass
class SharedObstacleMemory:
    """Collective permanent obstacle knowledge, independent of agent ID."""

    size: int
    discoveries: Dict[Cell, SharedObstacleDiscovery] = field(
        default_factory=dict
    )
    counter: int = 0

    @property
    def known_cells(self) -> frozenset[Cell]:
        return frozenset(self.discoveries)

    def payloads(self) -> List[Dict[str, object]]:
        return [
            discovery.payload()
            for discovery in sorted(
                self.discoveries.values(),
                key=lambda item: item.discovery_id,
            )
        ]

    def discover(
        self,
        cell: Cell,
        planners: Mapping[int, AgentPlanner],
        *,
        tick: int,
        repair_round: int,
        evidence_agent: int,
        probability: float,
    ) -> Tuple[SharedObstacleDiscovery, bool, Dict[int, int]]:
        """Add one permanent cell and update every D* instance.

        ``cell`` is supplied by the online attribution policy (normally the
        rejected action's proposed target), not by a ground-truth membership
        test.  Repeated discoveries are idempotent.
        """

        if not in_bounds(cell, self.size):
            raise ValueError(f"Shared obstacle is outside the grid: {cell}")
        if any(planner.dstar.goal == cell for planner in planners.values()):
            raise ValueError("The absorbing shared goal cannot be blocked")
        existing = self.discoveries.get(cell)
        if existing is not None:
            return existing, False, {
                int(agent_id): 0 for agent_id in planners
            }

        self.counter += 1
        discovery = SharedObstacleDiscovery(
            discovery_id=f"shared-t{tick:04d}-{self.counter:04d}",
            cell=cell,
            blocked_edges=incident_directed_edges(cell, self.size),
            discovered_tick=int(tick),
            discovered_round=int(repair_round),
            evidence_agent=int(evidence_agent),
            probability=float(probability),
        )
        self.discoveries[cell] = discovery
        expansions = {
            int(agent_id): planner.apply_shared_obstacle(cell)
            for agent_id, planner in sorted(planners.items())
        }
        return discovery, True, expansions


@dataclass
class CollisionControllerMemory:
    """Coordinated private and shared edge state for all D* planners."""

    size: int
    goal: Cell
    planners: Dict[int, AgentPlanner]
    shared: SharedObstacleMemory

    @classmethod
    def obstacle_blind(
        cls,
        size: int,
        agents: Sequence[DiscreteAgent],
        goal: Cell,
    ) -> "CollisionControllerMemory":
        active = _active_by_id(agents)
        if not active:
            raise ValueError("At least one active agent is required")
        if any(agent.goal != goal for agent in active.values()):
            raise ValueError("Every agent must use the same absorbing goal")
        planners = {
            agent_id: AgentPlanner.obstacle_blind(
                agent_id,
                size,
                agent.cell,
                goal,
            )
            for agent_id, agent in sorted(active.items())
        }
        return cls(
            size=int(size),
            goal=goal,
            planners=planners,
            shared=SharedObstacleMemory(int(size)),
        )

    def begin_tick(
        self,
        tick: int,
    ) -> Tuple[List[Dict[str, object]], Dict[int, int]]:
        """Restore every private block whose exact next-tick expiry arrived."""

        restored = []
        expansions: Dict[int, int] = {}
        for agent_id, planner in sorted(self.planners.items()):
            payloads, added = planner.expire_private_blocks(
                tick,
                self.shared.known_cells,
            )
            restored.extend(payloads)
            expansions[agent_id] = added
        return restored, expansions

    def add_private_block(
        self,
        agent_id: int,
        edge: DirectedEdge,
        *,
        tick: int,
        repair_round: int,
        probability: float,
        reason: str = "gat_agent_collision",
    ) -> Tuple[PrivateDirectedBlock, int]:
        planner = self.planners[agent_id]
        return planner.add_private_block(
            edge,
            tick=tick,
            repair_round=repair_round,
            probability=probability,
            shared_obstacle_cells=self.shared.known_cells,
            reason=reason,
        )

    def learn_shared_obstacle(
        self,
        cell: Cell,
        *,
        tick: int,
        repair_round: int,
        evidence_agent: int,
        probability: float,
    ) -> Tuple[SharedObstacleDiscovery, bool, Dict[int, int]]:
        return self.shared.discover(
            cell,
            self.planners,
            tick=tick,
            repair_round=repair_round,
            evidence_agent=evidence_agent,
            probability=probability,
        )

    def all_private_payloads(self) -> List[Dict[str, object]]:
        result = []
        for planner in self.planners.values():
            result.extend(planner.active_private_payloads())
        return sorted(result, key=lambda block: str(block["id"]))

    def effective_edge_cost(
        self,
        agent_id: int,
        edge: DirectedEdge,
    ) -> float:
        return self.planners[agent_id].dstar.cost(edge[0], edge[1])


__all__ = [
    "AgentPlanner",
    "CollisionControllerMemory",
    "HeadOnSwap",
    "PriorityBlockDecision",
    "PrivateDirectedBlock",
    "SharedObstacleDiscovery",
    "SharedObstacleMemory",
    "TargetClaimResolution",
    "deterministic_agent_conflict_blocks",
    "find_head_on_swaps",
    "finite_or_none",
    "resolve_same_target_priorities",
]
