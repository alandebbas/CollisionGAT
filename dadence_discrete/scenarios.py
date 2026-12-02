"""Deterministic clustered starts with shared or grouped absorbing targets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

import networkx as nx

from .config import (
    AGENT_COUNT_MAX,
    AGENT_COUNT_MIN,
    GOAL_MODES,
    MULTIPLE_TARGET_MAX,
    MULTIPLE_TARGET_MIN,
    SCENARIO_VERSION,
    SCENARIO_SELECTION_VERSION,
    START_MIN_MANHATTAN_SPACING,
)
from .grid import Cell
from .worlds import TrueWorld, build_free_graph


def _rank(material: str, phase: str, cell: Cell | None = None) -> int:
    suffix = "" if cell is None else f"|{cell[0]}|{cell[1]}"
    payload = f"{material}|{phase}{suffix}".encode("utf-8")
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=8).digest(),
        "big",
    )


def _cell_order(cell: Cell) -> tuple[int, int]:
    return cell[1], cell[0]


def _distance_map(graph: nx.Graph, source: Cell) -> dict[Cell, int]:
    values = {
        cell: int(distance)
        for cell, distance in nx.single_source_shortest_path_length(
            graph,
            source,
        ).items()
    }
    if len(values) != graph.number_of_nodes():
        raise ValueError("scenario graph is disconnected")
    return values


def _farthest(
    distances: Mapping[Cell, int],
    *,
    material: str,
    phase: str,
    excluded: frozenset[Cell] = frozenset(),
) -> Cell:
    candidates = [
        cell for cell in distances if cell not in excluded
    ]
    if not candidates:
        raise ValueError("no farthest-cell candidate remains")
    maximum = max(distances[cell] for cell in candidates)
    tied = [cell for cell in candidates if distances[cell] == maximum]
    return max(
        tied,
        key=lambda cell: (
            _rank(material, phase, cell),
            _cell_order(cell),
        ),
    )


@dataclass(frozen=True, slots=True)
class ClusteredTargetScenario:
    scenario_id: str
    episode_id: str
    world_id: str
    world_sha256: str
    selection_seed: int
    goal_mode: str
    starts: tuple[Cell, ...]
    target_cells: tuple[Cell, ...]
    assigned_goals: tuple[Cell, ...]
    route_lengths: tuple[int, ...]
    cluster_center: Cell
    cluster_radius: int
    target_loads: tuple[int, ...]
    start_min_manhattan_spacing: int
    selection_version: str = SCENARIO_VERSION
    goals_are_absorbing: bool = True

    @property
    def agent_count(self) -> int:
        return len(self.starts)

    @property
    def target_count(self) -> int:
        return len(self.target_cells)

    @property
    def common_goal(self) -> Cell:
        return self.target_cells[0]

    @property
    def goal(self) -> Cell:
        return self.common_goal

    @property
    def max_shortest_path(self) -> int:
        return max(self.route_lengths)

    def goals_for_mode(self, mode: str) -> tuple[Cell, ...]:
        if mode != self.goal_mode:
            raise ValueError(
                f"scenario is frozen for {self.goal_mode!r}, got {mode!r}"
            )
        return self.assigned_goals

    def validate(self, world: TrueWorld) -> None:
        if self.selection_version != SCENARIO_VERSION:
            raise ValueError("scenario selection version mismatch")
        if self.world_id != world.world_id:
            raise ValueError("scenario world ID mismatch")
        if self.world_sha256 != world.sha256:
            raise ValueError("scenario source hash mismatch")
        if self.goal_mode not in GOAL_MODES:
            raise ValueError("unsupported goal mode")
        if not AGENT_COUNT_MIN <= self.agent_count <= AGENT_COUNT_MAX:
            raise ValueError("agent count lies outside the frozen range")
        if len(set(self.starts)) != self.agent_count:
            raise ValueError("clustered starts must be unique")
        observed_spacing = min(
            abs(left[0] - right[0]) + abs(left[1] - right[1])
            for left_index, left in enumerate(self.starts)
            for right in self.starts[left_index + 1 :]
        )
        if observed_spacing != self.start_min_manhattan_spacing:
            raise ValueError("stored start spacing is stale")
        if observed_spacing < START_MIN_MANHATTAN_SPACING:
            raise ValueError("clustered starts are not sufficiently spaced")
        if len(self.assigned_goals) != self.agent_count:
            raise ValueError("every agent must have one assigned target")
        if len(set(self.target_cells)) != self.target_count:
            raise ValueError("target cells must be unique")
        expected_target_count = (
            1
            if self.goal_mode == "common"
            else self.target_count
        )
        if self.goal_mode == "common" and self.target_count != 1:
            raise ValueError("common mode requires exactly one target")
        if self.goal_mode == "multiple" and not (
            MULTIPLE_TARGET_MIN
            <= expected_target_count
            <= MULTIPLE_TARGET_MAX
        ):
            raise ValueError("multiple mode requires three to six targets")
        if set(self.assigned_goals) != set(self.target_cells):
            raise ValueError("every frozen target must be assigned")
        if set(self.starts) & set(self.target_cells):
            raise ValueError("starts and targets must be disjoint")
        if not (
            set(self.starts)
            | set(self.target_cells)
            | {self.cluster_center}
        ) <= world.free_cells:
            raise ValueError("scenario cells must all be free")
        if not self.goals_are_absorbing:
            raise ValueError("targets must use absorbing semantics")

        graph = build_free_graph(world)
        center_distances = _distance_map(graph, self.cluster_center)
        radius = max(center_distances[start] for start in self.starts)
        if radius != self.cluster_radius:
            raise ValueError("stored cluster radius is stale")
        target_maps = {
            target: _distance_map(graph, target)
            for target in self.target_cells
        }
        lengths = tuple(
            target_maps[self.assigned_goals[index]][start]
            for index, start in enumerate(self.starts)
        )
        if lengths != self.route_lengths or any(value <= 0 for value in lengths):
            raise ValueError("stored route lengths are stale or zero")
        loads = tuple(
            self.assigned_goals.count(target)
            for target in self.target_cells
        )
        if loads != self.target_loads:
            raise ValueError("stored target loads are stale")
        if max(loads) - min(loads) > 1:
            raise ValueError("multiple-target assignment is not balanced")

    def as_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "episode_id": self.episode_id,
            "world_id": self.world_id,
            "world_sha256": self.world_sha256,
            "selection_seed": self.selection_seed,
            "goal_mode": self.goal_mode,
            "agent_count": self.agent_count,
            "target_count": self.target_count,
            "starts": [list(cell) for cell in self.starts],
            "target_cells": [list(cell) for cell in self.target_cells],
            "assigned_goals": [
                list(cell) for cell in self.assigned_goals
            ],
            "route_lengths": list(self.route_lengths),
            "max_shortest_path": self.max_shortest_path,
            "cluster_center": list(self.cluster_center),
            "cluster_radius": self.cluster_radius,
            "target_loads": list(self.target_loads),
            "start_min_manhattan_spacing": (
                self.start_min_manhattan_spacing
            ),
            "selection_version": self.selection_version,
            "goals_are_absorbing": self.goals_are_absorbing,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
    ) -> "ClusteredTargetScenario":
        def cell(value: object) -> Cell:
            x, y = value  # type: ignore[misc]
            return int(x), int(y)

        return cls(
            scenario_id=str(payload["scenario_id"]),
            episode_id=str(payload["episode_id"]),
            world_id=str(payload["world_id"]),
            world_sha256=str(payload["world_sha256"]),
            selection_seed=int(payload["selection_seed"]),
            goal_mode=str(payload["goal_mode"]),
            starts=tuple(cell(value) for value in payload["starts"]),  # type: ignore[arg-type]
            target_cells=tuple(
                cell(value) for value in payload["target_cells"]  # type: ignore[arg-type]
            ),
            assigned_goals=tuple(
                cell(value)
                for value in payload["assigned_goals"]  # type: ignore[arg-type]
            ),
            route_lengths=tuple(
                int(value)
                for value in payload["route_lengths"]  # type: ignore[arg-type]
            ),
            cluster_center=cell(payload["cluster_center"]),
            cluster_radius=int(payload["cluster_radius"]),
            target_loads=tuple(
                int(value)
                for value in payload["target_loads"]  # type: ignore[arg-type]
            ),
            start_min_manhattan_spacing=int(
                payload["start_min_manhattan_spacing"]
            ),
            selection_version=str(payload["selection_version"]),
            goals_are_absorbing=bool(payload["goals_are_absorbing"]),
        )


def build_clustered_target_scenario(
    world: TrueWorld,
    *,
    episode_id: str,
    seed: int,
    goal_mode: str,
    agent_count: int,
    target_count: int,
) -> ClusteredTargetScenario:
    if goal_mode not in GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {GOAL_MODES}")
    if not AGENT_COUNT_MIN <= agent_count <= AGENT_COUNT_MAX:
        raise ValueError(
            f"agent_count must lie within {AGENT_COUNT_MIN}..{AGENT_COUNT_MAX}"
        )
    if goal_mode == "common":
        target_count = 1
    elif not MULTIPLE_TARGET_MIN <= target_count <= MULTIPLE_TARGET_MAX:
        raise ValueError("multiple target_count must lie within 3..6")

    graph = build_free_graph(world)
    if graph.number_of_nodes() < agent_count + target_count:
        raise ValueError("world does not contain enough free cells")
    material = (
        f"{SCENARIO_SELECTION_VERSION}|{seed}|{episode_id}|"
        f"{world.world_id}|{world.sha256}"
    )
    nodes = sorted(graph.nodes, key=_cell_order)
    anchor = nodes[_rank(material, "anchor") % len(nodes)]
    cluster_center = _farthest(
        _distance_map(graph, anchor),
        material=material,
        phase="cluster_center",
    )
    from_cluster = _distance_map(graph, cluster_center)
    primary_target = _farthest(
        from_cluster,
        material=material,
        phase="primary_target",
        excluded=frozenset({cluster_center}),
    )
    targets = [primary_target]
    target_maps = [_distance_map(graph, primary_target)]
    far_cutoff = max(1, (65 * max(from_cluster.values())) // 100)
    far_shell = [
        cell
        for cell in nodes
        if cell != cluster_center and from_cluster[cell] >= far_cutoff
    ]
    while len(targets) < target_count:
        phase = f"target_{len(targets)}"
        candidates = [
            cell for cell in far_shell if cell not in targets
        ]
        if not candidates:
            candidates = [
                cell
                for cell in nodes
                if cell not in targets and cell != cluster_center
            ]
        selected = max(
            candidates,
            key=lambda cell: (
                min(distances[cell] for distances in target_maps),
                from_cluster[cell],
                _rank(material, phase, cell),
                _cell_order(cell),
            ),
        )
        targets.append(selected)
        target_maps.append(_distance_map(graph, selected))

    excluded = set(targets)
    start_candidates = [
        cell for cell in nodes if cell not in excluded
    ]
    ordered_start_candidates = sorted(
        start_candidates,
        key=lambda cell: (
            from_cluster[cell],
            _rank(material, "cluster_start", cell),
            _cell_order(cell),
        ),
    )
    selected_starts: list[Cell] = []
    for candidate in ordered_start_candidates:
        if all(
            abs(candidate[0] - existing[0])
            + abs(candidate[1] - existing[1])
            >= START_MIN_MANHATTAN_SPACING
            for existing in selected_starts
        ):
            selected_starts.append(candidate)
            if len(selected_starts) == agent_count:
                break
    if len(selected_starts) != agent_count:
        raise RuntimeError("could not place the spaced local start cluster")
    starts = tuple(selected_starts)
    cluster_radius = max(from_cluster[start] for start in starts)
    start_spacing = min(
        abs(left[0] - right[0]) + abs(left[1] - right[1])
        for left_index, left in enumerate(starts)
        for right in starts[left_index + 1 :]
    )
    if goal_mode == "common":
        assigned = (targets[0],) * agent_count
    else:
        offset = _rank(material, "target_assignment_offset") % target_count
        assigned = tuple(
            targets[(agent_id + offset) % target_count]
            for agent_id in range(agent_count)
        )
    target_by_cell = {
        target: target_maps[index]
        for index, target in enumerate(targets)
    }
    route_lengths = tuple(
        target_by_cell[assigned[index]][start]
        for index, start in enumerate(starts)
    )
    target_loads = tuple(
        assigned.count(target) for target in targets
    )
    identity = {
        "episode_id": episode_id,
        "world_id": world.world_id,
        "world_sha256": world.sha256,
        "seed": seed,
        "goal_mode": goal_mode,
        "starts": starts,
        "targets": targets,
        "assigned": assigned,
    }
    scenario_id = hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    scenario = ClusteredTargetScenario(
        scenario_id=scenario_id,
        episode_id=episode_id,
        world_id=world.world_id,
        world_sha256=world.sha256,
        selection_seed=seed,
        goal_mode=goal_mode,
        starts=starts,
        target_cells=tuple(targets),
        assigned_goals=assigned,
        route_lengths=route_lengths,
        cluster_center=cluster_center,
        cluster_radius=int(cluster_radius),
        target_loads=target_loads,
        start_min_manhattan_spacing=int(start_spacing),
    )
    scenario.validate(world)
    return scenario


__all__ = [
    "ClusteredTargetScenario",
    "build_clustered_target_scenario",
]
