from typing import Dict, List
import numpy as np

from .agents import Agent


EPS = 1e-12


def swept_agent_agent_collision(before_a: Agent, after_a: Agent, before_b: Agent, after_b: Agent) -> Dict:
    """
    Continuous/swept collision between two moving discs over t in [0, 1].
    Checks whether their center distance ever becomes <= r_a + r_b.
    """
    p0 = before_a.position - before_b.position
    v = (after_a.position - before_a.position) - (after_b.position - before_b.position)

    radius_sum = before_a.radius + before_b.radius

    vv = float(np.dot(v, v))

    if vv < EPS:
        t_star = 0.0
    else:
        t_star = -float(np.dot(p0, v)) / vv
        t_star = max(0.0, min(1.0, t_star))

    closest = p0 + t_star * v
    distance = float(np.linalg.norm(closest))
    margin = distance - radius_sum

    return {
        "collision": margin <= 0.0,
        "type": "swept_agent_agent",
        "a": before_a.agent_id,
        "b": before_b.agent_id,
        "t_star": t_star,
        "distance": distance,
        "collision_distance": radius_sum,
        "margin": margin,
    }


def point_square_distance(point: np.ndarray, obstacle: Agent) -> float:
    """Euclidean distance from a point to a closed axis-aligned square."""

    delta = np.maximum(
        np.abs(np.asarray(point, dtype=float) - obstacle.position)
        - float(obstacle.radius),
        0.0,
    )
    return float(np.linalg.norm(delta))


def _point_segment_distance(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    direction = end - start
    squared_length = float(np.dot(direction, direction))
    if squared_length <= EPS:
        return float(np.linalg.norm(point - start))
    parameter = float(np.dot(point - start, direction)) / squared_length
    parameter = max(0.0, min(1.0, parameter))
    closest = start + parameter * direction
    return float(np.linalg.norm(point - closest))


def _cross(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _point_on_segment(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> bool:
    if abs(_cross(end - start, point - start)) > EPS:
        return False
    return bool(
        np.all(point >= np.minimum(start, end) - EPS)
        and np.all(point <= np.maximum(start, end) + EPS)
    )


def _segments_intersect(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> bool:
    first_direction = first_end - first_start
    second_direction = second_end - second_start
    first_side_a = _cross(first_direction, second_start - first_start)
    first_side_b = _cross(first_direction, second_end - first_start)
    second_side_a = _cross(second_direction, first_start - second_start)
    second_side_b = _cross(second_direction, first_end - second_start)
    if (
        first_side_a * first_side_b < -EPS
        and second_side_a * second_side_b < -EPS
    ):
        return True
    return any(
        (
            abs(cross_value) <= EPS
            and _point_on_segment(point, segment_start, segment_end)
        )
        for cross_value, point, segment_start, segment_end in (
            (first_side_a, second_start, first_start, first_end),
            (first_side_b, second_end, first_start, first_end),
            (second_side_a, first_start, second_start, second_end),
            (second_side_b, first_end, second_start, second_end),
        )
    )


def _segment_segment_distance(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> float:
    if _segments_intersect(
        first_start,
        first_end,
        second_start,
        second_end,
    ):
        return 0.0
    return min(
        _point_segment_distance(first_start, second_start, second_end),
        _point_segment_distance(first_end, second_start, second_end),
        _point_segment_distance(second_start, first_start, first_end),
        _point_segment_distance(second_end, first_start, first_end),
    )


def segment_square_distance(
    start: np.ndarray,
    end: np.ndarray,
    obstacle: Agent,
) -> float:
    """Exact Euclidean distance from a closed segment to a closed square."""

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    center = np.asarray(obstacle.position, dtype=float)
    half_size = float(obstacle.radius)
    if point_square_distance(start, obstacle) <= EPS:
        return 0.0

    lower = center - half_size
    upper = center + half_size
    bottom_left = np.asarray((lower[0], lower[1]), dtype=float)
    bottom_right = np.asarray((upper[0], lower[1]), dtype=float)
    top_right = np.asarray((upper[0], upper[1]), dtype=float)
    top_left = np.asarray((lower[0], upper[1]), dtype=float)
    edges = (
        (bottom_left, bottom_right),
        (bottom_right, top_right),
        (top_right, top_left),
        (top_left, bottom_left),
    )
    return min(
        _segment_segment_distance(start, end, edge_start, edge_end)
        for edge_start, edge_end in edges
    )


def swept_agent_square_obstacle_collision(before_agent: Agent, after_agent: Agent, obstacle: Agent) -> Dict:
    """
    Exact swept collision between a moving disc and a fixed closed square.

    The predicate compares the Euclidean distance from the center-motion
    segment to the square with the disc radius.  This gives the square's
    rounded Minkowski expansion at corners; inflating both square coordinates
    by the radius would be conservative and would misclassify corner misses.
    """
    minimum_distance = segment_square_distance(
        before_agent.position,
        after_agent.position,
        obstacle,
    )
    collision_distance = float(before_agent.radius)
    margin = minimum_distance - collision_distance
    return {
        "collision": margin <= EPS,
        "type": "swept_agent_square_obstacle",
        "a": before_agent.agent_id,
        "b": obstacle.agent_id,
        "minimum_distance": float(minimum_distance),
        "collision_distance": collision_distance,
        "square_half_size": float(obstacle.radius),
        "margin": float(margin),
    }


def get_swept_collision_events(before_agents: List[Agent], after_agents: List[Agent]) -> List[Dict]:
    before_by_id = {a.agent_id: a for a in before_agents}
    after_by_id = {a.agent_id: a for a in after_agents}

    moving_ids = [
        a.agent_id
        for a in before_agents
        if a.active and not a.is_obstacle
    ]

    obstacle_ids = [
        a.agent_id
        for a in before_agents
        if a.active and a.is_obstacle
    ]

    events = []

    # Moving agent vs moving agent.
    for i in range(len(moving_ids)):
        for j in range(i + 1, len(moving_ids)):
            a_id = moving_ids[i]
            b_id = moving_ids[j]

            event = swept_agent_agent_collision(
                before_by_id[a_id],
                after_by_id[a_id],
                before_by_id[b_id],
                after_by_id[b_id],
            )

            if event["collision"]:
                events.append(event)

    # Moving agent vs square obstacle.
    for a_id in moving_ids:
        for obs_id in obstacle_ids:
            event = swept_agent_square_obstacle_collision(
                before_by_id[a_id],
                after_by_id[a_id],
                before_by_id[obs_id],
            )

            if event["collision"]:
                events.append(event)

    return events
