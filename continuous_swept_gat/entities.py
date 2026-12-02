"""Typed continuous-world entities used by data generation and graph building."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple


Point = Tuple[float, float]


@dataclass(frozen=True)
class AgentState:
    """One active circular agent and its declared synchronous motion."""

    agent_id: int
    current: Point
    declared: Point
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("Agent radius must be positive")


@dataclass(frozen=True)
class SquareObstacle:
    """One stationary, closed, axis-aligned square obstacle."""

    obstacle_id: int
    center: Point
    half_size: float

    def __post_init__(self) -> None:
        if self.half_size <= 0.0:
            raise ValueError("Obstacle half-size must be positive")


@dataclass(frozen=True)
class Scene:
    """One joint proposal; related proposals share the same ``group_id``."""

    group_id: str
    agents: Tuple[AgentState, ...]
    obstacles: Tuple[SquareObstacle, ...] = ()
    stage: str = "unspecified"
    case_name: str = "unspecified"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.group_id:
            raise ValueError("group_id cannot be empty")
        if not self.agents:
            raise ValueError("A scene needs at least one active agent")
        agent_ids = [agent.agent_id for agent in self.agents]
        obstacle_ids = [obstacle.obstacle_id for obstacle in self.obstacles]
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("Agent IDs must be unique")
        if len(set(obstacle_ids)) != len(obstacle_ids):
            raise ValueError("Obstacle IDs must be unique")
        if set(agent_ids) & set(obstacle_ids):
            raise ValueError("Agent and obstacle IDs must be disjoint")

