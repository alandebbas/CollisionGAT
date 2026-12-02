"""Exact-swept scene labels and raw-seven multi-view graph construction."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

import numpy as np
import torch

from ..world.continuous_square_waypoints import minimum_segment_square_distance
from .contracts import (
    FEATURE_NAMES,
    GRAPH_CONTRACT_ID,
    SOURCE_GRAPH_CONTRACT_IDS,
    VIEW_AGENT,
    VIEW_ALL,
    VIEW_OBSTACLE,
    VIEWS,
)


Point = tuple[float, float]
_EPS = 1.0e-12


@dataclass(frozen=True, slots=True)
class Mover:
    agent_id: int
    current: Point
    declared: Point
    radius: float = 0.22


@dataclass(frozen=True, slots=True)
class SquareSender:
    obstacle_id: int
    center: Point
    half_size: float


@dataclass(frozen=True, slots=True)
class ProposalScene:
    group_id: str
    variant: str
    world_size: float
    movers: tuple[Mover, ...]
    obstacles: tuple[SquareSender, ...]
    goal_count: int
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class GraphSample:
    x: torch.Tensor
    edges: dict[str, torch.Tensor]
    receiver_mask: torch.Tensor
    obstacle_mask: torch.Tensor
    labels: dict[str, torch.Tensor]
    group_id: str
    variant: str
    world_size: float
    selected_obstacle_ids: tuple[int, ...]
    graph_contract_id: str = GRAPH_CONTRACT_ID

    def validate(self) -> None:
        if self.graph_contract_id not in SOURCE_GRAPH_CONTRACT_IDS:
            raise ValueError("graph contract mismatch")
        if self.x.ndim != 2 or self.x.size(1) != len(FEATURE_NAMES):
            raise ValueError("raw-seven features must have shape [nodes, 7]")
        node_count = self.x.size(0)
        if self.receiver_mask.shape != (node_count,):
            raise ValueError("receiver_mask shape mismatch")
        if self.obstacle_mask.shape != (node_count,):
            raise ValueError("obstacle_mask shape mismatch")
        if not torch.equal(~self.receiver_mask, self.obstacle_mask):
            raise ValueError("every node must be exactly one receiver or obstacle")
        for view in VIEWS:
            edge_index = self.edges[view]
            if edge_index.ndim != 2 or edge_index.size(0) != 2:
                raise ValueError(f"{view} edges must have shape [2, edges]")
            if self.labels[view].shape != (node_count,):
                raise ValueError(f"{view} labels must have shape [nodes]")
            if edge_index.numel() and not bool(
                self.receiver_mask[edge_index[1]].all()
            ):
                raise ValueError("only agents may receive messages")
            has_sender = torch.zeros(node_count, dtype=torch.bool)
            if edge_index.numel():
                has_sender[edge_index[1]] = True
            positive_receivers = self.labels[view].bool() & self.receiver_mask
            if bool((positive_receivers & ~has_sender).any()):
                raise ValueError(
                    f"{view} broad phase removed an exact-positive receiver"
                )
        if not torch.equal(
            self.labels[VIEW_ALL].bool(),
            self.labels[VIEW_AGENT].bool() | self.labels[VIEW_OBSTACLE].bool(),
        ):
            raise ValueError("full labels must be agent OR obstacle labels")


@dataclass
class GraphBatch:
    x: torch.Tensor
    edges: dict[str, torch.Tensor]
    receiver_mask: torch.Tensor
    labels: dict[str, torch.Tensor]

    def to(self, device: torch.device | str) -> "GraphBatch":
        return GraphBatch(
            x=self.x.to(device),
            edges={key: value.to(device) for key, value in self.edges.items()},
            receiver_mask=self.receiver_mask.to(device),
            labels={key: value.to(device) for key, value in self.labels.items()},
        )


def _point_square_distance(
    point: np.ndarray,
    center: np.ndarray,
    half_size: float,
) -> float:
    delta = np.maximum(np.abs(point - center) - float(half_size), 0.0)
    return float(np.linalg.norm(delta))


def exact_swept_labels(
    movers: Sequence[Mover],
    obstacles: Sequence[SquareSender],
) -> dict[str, np.ndarray]:
    """Return inclusive synchronous swept labels for each moving receiver."""

    count = len(movers)
    agent = np.zeros(count, dtype=np.float32)
    obstacle = np.zeros(count, dtype=np.float32)
    for first in range(count):
        p_first = np.asarray(movers[first].current, dtype=float)
        v_first = np.asarray(movers[first].declared, dtype=float) - p_first
        for second in range(first + 1, count):
            p_second = np.asarray(movers[second].current, dtype=float)
            v_second = np.asarray(movers[second].declared, dtype=float) - p_second
            relative_start = p_first - p_second
            relative_velocity = v_first - v_second
            denominator = float(np.dot(relative_velocity, relative_velocity))
            closest_time = (
                0.0
                if denominator <= _EPS
                else float(
                    np.clip(
                        -np.dot(relative_start, relative_velocity) / denominator,
                        0.0,
                        1.0,
                    )
                )
            )
            closest = relative_start + closest_time * relative_velocity
            required = movers[first].radius + movers[second].radius
            if float(np.linalg.norm(closest)) <= required + _EPS:
                agent[first] = 1.0
                agent[second] = 1.0

    for mover_index, mover in enumerate(movers):
        for sender in obstacles:
            distance = minimum_segment_square_distance(
                mover.current,
                mover.declared,
                {"center": sender.center, "half_size": sender.half_size},
            )
            if distance <= mover.radius + _EPS:
                obstacle[mover_index] = 1.0
                break
    return {
        VIEW_AGENT: agent,
        VIEW_OBSTACLE: obstacle,
        VIEW_ALL: np.maximum(agent, obstacle),
    }


def select_local_obstacles(scene: ProposalScene) -> tuple[SquareSender, ...]:
    """Return the union of obstacles attainable by at least one receiver."""

    return tuple(
        sender
        for sender in scene.obstacles
        if any(obstacle_is_attainable(mover, sender) for mover in scene.movers)
    )


def obstacle_is_attainable(mover: Mover, sender: SquareSender) -> bool:
    """Return whether ``sender`` may intersect ``mover``'s declared sweep."""

    return (
        _point_square_distance(
            np.asarray(mover.current, dtype=float),
            np.asarray(sender.center, dtype=float),
            sender.half_size,
        )
        <= math.dist(mover.current, mover.declared) + mover.radius + _EPS
    )


def agent_is_attainable(receiver: Mover, sender: Mover) -> bool:
    """Return whether two swept discs can possibly meet this timestep.

    If their current center separation exceeds both declared step lengths
    plus both radii, the triangle inequality proves that their swept discs are
    disjoint.  Equality is retained so tangencies cannot be pruned.
    """

    return (
        math.dist(receiver.current, sender.current)
        <= math.dist(receiver.current, receiver.declared)
        + math.dist(sender.current, sender.declared)
        + float(receiver.radius)
        + float(sender.radius)
        + _EPS
    )


def _edges(sources: list[int], targets: list[int]) -> torch.Tensor:
    if not sources:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor((sources, targets), dtype=torch.long)


def build_graph(scene: ProposalScene) -> GraphSample:
    """Build full, agent-only, and obstacle-only sender views."""

    if not scene.movers:
        raise ValueError("a graph requires at least one moving receiver")
    selected = select_local_obstacles(scene)
    mover_count = len(scene.movers)
    node_count = mover_count + len(selected)
    centroid = np.mean(
        np.asarray([mover.current for mover in scene.movers], dtype=float), axis=0
    )
    rows: list[list[float]] = []
    for mover in scene.movers:
        current = np.asarray(mover.current, dtype=float) - centroid
        declared = np.asarray(mover.declared, dtype=float) - centroid
        rows.append(
            [
                float(current[0]),
                float(current[1]),
                float(declared[0]),
                float(declared[1]),
                float(np.linalg.norm(declared - current)),
                float(mover.radius),
                0.0,
            ]
        )
    for sender in selected:
        center = np.asarray(sender.center, dtype=float) - centroid
        rows.append(
            [
                float(center[0]),
                float(center[1]),
                float(center[0]),
                float(center[1]),
                0.0,
                float(sender.half_size),
                1.0,
            ]
        )

    receiver_mask = torch.zeros(node_count, dtype=torch.bool)
    receiver_mask[:mover_count] = True
    obstacle_mask = ~receiver_mask
    full_sources: list[int] = []
    full_targets: list[int] = []
    agent_sources: list[int] = []
    agent_targets: list[int] = []
    obstacle_sources: list[int] = []
    obstacle_targets: list[int] = []
    for target in range(mover_count):
        for source in range(node_count):
            if source == target:
                continue
            if source < mover_count:
                if agent_is_attainable(
                    scene.movers[target], scene.movers[source]
                ):
                    full_sources.append(source)
                    full_targets.append(target)
                    agent_sources.append(source)
                    agent_targets.append(target)
                continue
            if obstacle_is_attainable(
                scene.movers[target],
                selected[source - mover_count],
            ):
                full_sources.append(source)
                full_targets.append(target)
                obstacle_sources.append(source)
                obstacle_targets.append(target)

    exact = exact_swept_labels(scene.movers, scene.obstacles)
    labels: dict[str, torch.Tensor] = {}
    for view in VIEWS:
        values = torch.zeros(node_count, dtype=torch.float32)
        values[:mover_count] = torch.as_tensor(exact[view], dtype=torch.float32)
        labels[view] = values
    sample = GraphSample(
        x=torch.tensor(rows, dtype=torch.float32),
        edges={
            VIEW_ALL: _edges(full_sources, full_targets),
            VIEW_AGENT: _edges(agent_sources, agent_targets),
            VIEW_OBSTACLE: _edges(obstacle_sources, obstacle_targets),
        },
        receiver_mask=receiver_mask,
        obstacle_mask=obstacle_mask,
        labels=labels,
        group_id=scene.group_id,
        variant=scene.variant,
        world_size=float(scene.world_size),
        selected_obstacle_ids=tuple(sender.obstacle_id for sender in selected),
    )
    sample.validate()
    return sample


def collate_graphs(samples: Sequence[GraphSample]) -> GraphBatch:
    if not samples:
        raise ValueError("cannot collate an empty graph sequence")
    for sample in samples:
        sample.validate()
    offsets: list[int] = []
    running = 0
    for sample in samples:
        offsets.append(running)
        running += sample.x.size(0)
    edges: dict[str, torch.Tensor] = {}
    for view in VIEWS:
        parts = [
            sample.edges[view] + offset
            for sample, offset in zip(samples, offsets)
            if sample.edges[view].numel()
        ]
        edges[view] = (
            torch.cat(parts, dim=1)
            if parts
            else torch.empty((2, 0), dtype=torch.long)
        )
    return GraphBatch(
        x=torch.cat([sample.x for sample in samples], dim=0),
        edges=edges,
        receiver_mask=torch.cat([sample.receiver_mask for sample in samples]),
        labels={
            view: torch.cat([sample.labels[view] for sample in samples])
            for view in VIEWS
        },
    )


def validate_scene(scene: ProposalScene) -> None:
    """Reject invalid initial states while allowing unsafe declarations."""

    side = float(scene.world_size)
    for mover in scene.movers:
        for name, point in (("current", mover.current), ("declared", mover.declared)):
            if not all(
                mover.radius - _EPS <= coordinate <= side - mover.radius + _EPS
                for coordinate in point
            ):
                raise ValueError(f"agent {mover.agent_id} {name} outside world")
        for sender in scene.obstacles:
            if _point_square_distance(
                np.asarray(mover.current),
                np.asarray(sender.center),
                sender.half_size,
            ) <= mover.radius + _EPS:
                raise ValueError(
                    f"agent {mover.agent_id} initially overlaps obstacle "
                    f"{sender.obstacle_id}"
                )
    for first in range(len(scene.movers)):
        for second in range(first + 1, len(scene.movers)):
            if math.dist(
                scene.movers[first].current, scene.movers[second].current
            ) <= scene.movers[first].radius + scene.movers[second].radius + _EPS:
                raise ValueError(
                    f"agents {first} and {second} initially overlap"
                )


__all__ = [
    "GraphBatch",
    "GraphSample",
    "Mover",
    "ProposalScene",
    "SquareSender",
    "build_graph",
    "collate_graphs",
    "exact_swept_labels",
    "obstacle_is_attainable",
    "select_local_obstacles",
    "validate_scene",
]
