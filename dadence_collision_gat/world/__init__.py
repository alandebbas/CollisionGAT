"""World entities and exact audit-only collision geometry."""

from .agents import Agent, get_moving_agents, get_obstacles, initialize_world_entities

__all__ = [
    "Agent",
    "get_moving_agents",
    "get_obstacles",
    "initialize_world_entities",
]
