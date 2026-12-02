from typing import Dict, List

import numpy as np

from .agents import Agent


def check_agent_agent_collision(
    agent_a: Agent,
    agent_b: Agent,
) -> Dict:
    center_distance = float(
        np.linalg.norm(agent_a.position - agent_b.position)
    )

    collision_distance = agent_a.radius + agent_b.radius
    margin = center_distance - collision_distance

    return {
        "collision": margin <= 0.0,
        "type": "agent_agent",
        "a": agent_a.agent_id,
        "b": agent_b.agent_id,
        "distance": center_distance,
        "collision_distance": collision_distance,
        "margin": margin,
    }


def check_agent_square_obstacle_collision(
    agent: Agent,
    obstacle: Agent,
) -> Dict:
    """
    Exact endpoint overlap between a circular agent and a closed square.

    ``obstacle.radius`` stores the square half-size.  Euclidean distance to
    the square is compared with the agent radius, preserving rounded corners
    in the circle--square Minkowski sum.
    """

    delta = np.abs(agent.position - obstacle.position)
    square_delta = np.maximum(delta - float(obstacle.radius), 0.0)
    minimum_distance = float(np.linalg.norm(square_delta))
    collision_distance = float(agent.radius)
    margin = minimum_distance - collision_distance
    collision = margin <= 1.0e-12

    return {
        "collision": collision,
        "type": "agent_square_obstacle",
        "a": agent.agent_id,
        "b": obstacle.agent_id,
        "delta_x": float(delta[0]),
        "delta_y": float(delta[1]),
        "minimum_distance": minimum_distance,
        "collision_distance": collision_distance,
        "square_half_size": float(obstacle.radius),
        "margin": float(margin),
    }


def get_actual_collision_events(
    agents: List[Agent],
) -> List[Dict]:
    """
    Check actual post-execution geometric collisions.

    This is only an audit/referee.
    It is not used for deciding actions or repairs.
    """

    moving_agents = [
        agent
        for agent in agents
        if agent.active and not agent.is_obstacle
    ]

    obstacles = [
        agent
        for agent in agents
        if agent.active and agent.is_obstacle
    ]

    collision_events = []

    for i in range(len(moving_agents)):
        for j in range(i + 1, len(moving_agents)):
            event = check_agent_agent_collision(
                moving_agents[i],
                moving_agents[j],
            )

            if event["collision"]:
                collision_events.append(event)

    for agent in moving_agents:
        for obstacle in obstacles:
            event = check_agent_square_obstacle_collision(
                agent,
                obstacle,
            )

            if event["collision"]:
                collision_events.append(event)

    return collision_events


def format_collision_event(
    event: Dict,
) -> str:
    if event["type"] == "agent_agent":
        return (
            f"agent-agent collision: "
            f"{event['a']} vs {event['b']} | "
            f"distance={event['distance']:.3f} | "
            f"required>{event['collision_distance']:.3f} | "
            f"margin={event['margin']:.3f}"
        )

    if event["type"] == "agent_square_obstacle":
        return (
            f"agent-obstacle collision: "
            f"{event['a']} vs obs{event['b'] - 1000} | "
            f"dx={event['delta_x']:.3f} | "
            f"dy={event['delta_y']:.3f} | "
            f"distance={event['minimum_distance']:.3f} | "
            f"required<={event['collision_distance']:.3f} | "
            f"margin={event['margin']:.3f}"
        )

    return str(event)
