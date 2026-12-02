"""Raw-seven graph construction and mini-batching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from .contracts import (
    FEATURE_NAMES,
    GRAPH_CONTRACT_ID,
    VIEW_AGENT,
    VIEW_ALL,
    VIEW_OBSTACLE,
    VIEWS,
)
from .entities import Scene
from .geometry import exact_scene_labels, select_attainable_obstacles


@dataclass
class GraphSample:
    x: torch.Tensor
    edges: Mapping[str, torch.Tensor]
    receiver_mask: torch.Tensor
    obstacle_mask: torch.Tensor
    y_all: torch.Tensor
    y_agent: torch.Tensor
    y_obstacle: torch.Tensor
    group_id: str
    stage: str
    case_name: str
    selected_obstacle_ids: tuple[int, ...]
    graph_contract_id: str = GRAPH_CONTRACT_ID

    def labels(self, view: str) -> torch.Tensor:
        if view == VIEW_ALL:
            return self.y_all
        if view == VIEW_AGENT:
            return self.y_agent
        if view == VIEW_OBSTACLE:
            return self.y_obstacle
        raise KeyError(view)

    def validate(self) -> None:
        if self.graph_contract_id != GRAPH_CONTRACT_ID:
            raise ValueError(f"Unexpected graph contract: {self.graph_contract_id}")
        if self.x.ndim != 2 or self.x.size(1) != len(FEATURE_NAMES):
            raise ValueError("x must have shape [nodes, 7]")
        n = self.x.size(0)
        for name, tensor in (
            ("receiver_mask", self.receiver_mask),
            ("obstacle_mask", self.obstacle_mask),
            ("y_all", self.y_all),
            ("y_agent", self.y_agent),
            ("y_obstacle", self.y_obstacle),
        ):
            if tensor.shape != (n,):
                raise ValueError(f"{name} must have shape [nodes]")
        if self.receiver_mask.dtype != torch.bool or self.obstacle_mask.dtype != torch.bool:
            raise ValueError("masks must be boolean")
        if bool((self.receiver_mask & self.obstacle_mask).any()):
            raise ValueError("obstacle nodes cannot be receivers")
        if not bool((self.receiver_mask | self.obstacle_mask).all()):
            raise ValueError("every node must be an agent or obstacle")
        if not torch.equal(self.y_all.bool(), self.y_agent.bool() | self.y_obstacle.bool()):
            raise ValueError("y_all must equal y_agent OR y_obstacle")
        for view in VIEWS:
            edge_index = self.edges[view]
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"{view} edge index must have shape [2, edges]")
            if edge_index.numel() == 0:
                continue
            source, target = edge_index
            if int(edge_index.min()) < 0 or int(edge_index.max()) >= n:
                raise ValueError("edge index outside node range")
            if not bool(self.receiver_mask[target].all()):
                raise ValueError("Only agents may receive messages")
            if bool((source == target).any()):
                raise ValueError("Self-edges are not part of this graph contract")
            if view == VIEW_AGENT and not bool(self.receiver_mask[source].all()):
                raise ValueError("Agent view contains a non-agent source")
            if view == VIEW_OBSTACLE and not bool(self.obstacle_mask[source].all()):
                raise ValueError("Obstacle view contains a non-obstacle source")


@dataclass
class GraphBatch:
    x: torch.Tensor
    edges: Mapping[str, torch.Tensor]
    receiver_mask: torch.Tensor
    y_all: torch.Tensor
    y_agent: torch.Tensor
    y_obstacle: torch.Tensor
    graph_index: torch.Tensor
    group_ids: tuple[str, ...]

    def labels(self, view: str) -> torch.Tensor:
        if view == VIEW_ALL:
            return self.y_all
        if view == VIEW_AGENT:
            return self.y_agent
        if view == VIEW_OBSTACLE:
            return self.y_obstacle
        raise KeyError(view)

    def to(self, device: torch.device | str) -> "GraphBatch":
        return GraphBatch(
            x=self.x.to(device),
            edges={name: edge.to(device) for name, edge in self.edges.items()},
            receiver_mask=self.receiver_mask.to(device),
            y_all=self.y_all.to(device),
            y_agent=self.y_agent.to(device),
            y_obstacle=self.y_obstacle.to(device),
            graph_index=self.graph_index.to(device),
            group_ids=self.group_ids,
        )


def _edge_tensor(sources: list[int], targets: list[int]) -> torch.Tensor:
    if not sources:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor((sources, targets), dtype=torch.long)


def build_graph(scene: Scene) -> GraphSample:
    """Build the losslessly filtered graph and its three sender views."""

    selected_obstacles = select_attainable_obstacles(scene.agents, scene.obstacles)
    num_agents = len(scene.agents)
    num_nodes = num_agents + len(selected_obstacles)

    # The origin depends only on receivers.  Otherwise merely adding a masked
    # obstacle would shift agent features and leak obstacle presence into the
    # agent-only view even though no obstacle edge is active.
    agent_current_positions = [agent.current for agent in scene.agents]
    centroid = torch.as_tensor(
        agent_current_positions, dtype=torch.float64
    ).mean(dim=0)

    rows: list[list[float]] = []
    for agent in scene.agents:
        current = torch.tensor(agent.current, dtype=torch.float64) - centroid
        declared = torch.tensor(agent.declared, dtype=torch.float64) - centroid
        step = torch.linalg.vector_norm(declared - current).item()
        rows.append(
            [
                float(current[0]),
                float(current[1]),
                float(declared[0]),
                float(declared[1]),
                step,
                float(agent.radius),
                0.0,
            ]
        )
    for obstacle in selected_obstacles:
        centered = torch.tensor(obstacle.center, dtype=torch.float64) - centroid
        rows.append(
            [
                float(centered[0]),
                float(centered[1]),
                float(centered[0]),
                float(centered[1]),
                0.0,
                float(obstacle.half_size),
                1.0,
            ]
        )

    receiver_mask = torch.zeros(num_nodes, dtype=torch.bool)
    receiver_mask[:num_agents] = True
    obstacle_mask = ~receiver_mask
    label_all_agents, label_agent_agents, label_obstacle_agents = exact_scene_labels(
        scene.agents, scene.obstacles
    )

    def padded(values: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(num_nodes, dtype=torch.float32)
        result[:num_agents] = values
        return result

    full_sources: list[int] = []
    full_targets: list[int] = []
    agent_sources: list[int] = []
    agent_targets: list[int] = []
    obstacle_sources: list[int] = []
    obstacle_targets: list[int] = []
    for target in range(num_agents):
        for source in range(num_nodes):
            if source == target:
                continue
            full_sources.append(source)
            full_targets.append(target)
            if source < num_agents:
                agent_sources.append(source)
                agent_targets.append(target)
            else:
                obstacle_sources.append(source)
                obstacle_targets.append(target)

    graph = GraphSample(
        x=torch.tensor(rows, dtype=torch.float32),
        edges={
            VIEW_ALL: _edge_tensor(full_sources, full_targets),
            VIEW_AGENT: _edge_tensor(agent_sources, agent_targets),
            VIEW_OBSTACLE: _edge_tensor(obstacle_sources, obstacle_targets),
        },
        receiver_mask=receiver_mask,
        obstacle_mask=obstacle_mask,
        y_all=padded(label_all_agents),
        y_agent=padded(label_agent_agents),
        y_obstacle=padded(label_obstacle_agents),
        group_id=scene.group_id,
        stage=scene.stage,
        case_name=scene.case_name,
        selected_obstacle_ids=tuple(
            obstacle.obstacle_id for obstacle in selected_obstacles
        ),
    )
    graph.validate()
    return graph


def collate_graphs(samples: Sequence[GraphSample]) -> GraphBatch:
    if not samples:
        raise ValueError("Cannot collate an empty sequence")
    for sample in samples:
        sample.validate()
    offsets: list[int] = []
    running = 0
    for sample in samples:
        offsets.append(running)
        running += sample.x.size(0)

    edges: dict[str, torch.Tensor] = {}
    for view in VIEWS:
        shifted = [
            sample.edges[view] + offset
            for sample, offset in zip(samples, offsets)
            if sample.edges[view].numel() > 0
        ]
        edges[view] = (
            torch.cat(shifted, dim=1)
            if shifted
            else torch.empty((2, 0), dtype=torch.long)
        )

    graph_indices = [
        torch.full((sample.x.size(0),), index, dtype=torch.long)
        for index, sample in enumerate(samples)
    ]
    return GraphBatch(
        x=torch.cat([sample.x for sample in samples], dim=0),
        edges=edges,
        receiver_mask=torch.cat([sample.receiver_mask for sample in samples]),
        y_all=torch.cat([sample.y_all for sample in samples]),
        y_agent=torch.cat([sample.y_agent for sample in samples]),
        y_obstacle=torch.cat([sample.y_obstacle for sample in samples]),
        graph_index=torch.cat(graph_indices),
        group_ids=tuple(sample.group_id for sample in samples),
    )
