"""Exact synchronous swept collision geometry.

The disc--square predicate computes Euclidean distance from the agent-center
segment to the *closed square*.  It therefore represents the square's rounded
Minkowski expansion by the disc radius and does not use the legacy inflated
axis-aligned-box approximation.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from .entities import AgentState, SquareObstacle


EPS = 1.0e-12


def _as_points(values: Sequence[Tuple[float, float]]) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float64).reshape(-1, 2)


def swept_disc_pair_matrix(
    starts: torch.Tensor,
    ends: torch.Tensor,
    radii: torch.Tensor,
) -> torch.Tensor:
    """Return the exact inclusive synchronous collision matrix ``[n,n]``."""

    starts = starts.to(dtype=torch.float64)
    ends = ends.to(dtype=torch.float64)
    radii = radii.to(dtype=torch.float64).reshape(-1)
    n = starts.size(0)
    if starts.shape != ends.shape or starts.ndim != 2 or starts.size(1) != 2:
        raise ValueError("starts and ends must both have shape [n, 2]")
    if radii.numel() != n:
        raise ValueError("radii must have shape [n]")
    if n == 0:
        return torch.zeros((0, 0), dtype=torch.bool)

    displacements = ends - starts
    d0 = starts[:, None, :] - starts[None, :, :]
    dv = displacements[:, None, :] - displacements[None, :, :]
    dv_norm_sq = (dv * dv).sum(dim=-1)
    raw_time = -(d0 * dv).sum(dim=-1) / dv_norm_sq.clamp_min(EPS)
    closest_time = raw_time.clamp(0.0, 1.0)
    closest_time = torch.where(
        dv_norm_sq <= EPS,
        torch.zeros_like(closest_time),
        closest_time,
    )
    closest = d0 + closest_time.unsqueeze(-1) * dv
    distance_sq = (closest * closest).sum(dim=-1)
    radius_sum_sq = (radii[:, None] + radii[None, :]).square()
    collisions = distance_sq <= radius_sum_sq + EPS
    collisions.fill_diagonal_(False)
    return collisions


def _segment_segment_distance(
    p0: torch.Tensor,
    p1: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
) -> torch.Tensor:
    """Ericson closest-segment distance, broadcasting leading dimensions."""

    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = (d1 * d1).sum(dim=-1)
    e = (d2 * d2).sum(dim=-1)
    f = (d2 * r).sum(dim=-1)
    c = (d1 * r).sum(dim=-1)
    b = (d1 * d2).sum(dim=-1)
    denominator = a * e - b * b

    s = torch.where(
        denominator > EPS,
        ((b * f - c * e) / denominator.clamp_min(EPS)).clamp(0.0, 1.0),
        torch.zeros_like(denominator),
    )
    s = torch.where(a <= EPS, torch.zeros_like(s), s)
    t = torch.where(
        e > EPS,
        ((b * s + f) / e.clamp_min(EPS)).clamp(0.0, 1.0),
        torch.zeros_like(e),
    )
    s = torch.where(
        a > EPS,
        ((b * t - c) / a.clamp_min(EPS)).clamp(0.0, 1.0),
        torch.zeros_like(s),
    )
    closest_p = p0 + s.unsqueeze(-1) * d1
    closest_q = q0 + t.unsqueeze(-1) * d2
    return (closest_p - closest_q).norm(dim=-1)


def segment_square_distances(
    starts: torch.Tensor,
    ends: torch.Tensor,
    centers: torch.Tensor,
    half_sizes: torch.Tensor,
) -> torch.Tensor:
    """Exact minimum Euclidean distance for every segment--square pair."""

    starts = starts.to(dtype=torch.float64)
    ends = ends.to(dtype=torch.float64)
    centers = centers.to(dtype=torch.float64)
    half_sizes = half_sizes.to(dtype=torch.float64).reshape(-1)
    n, m = starts.size(0), centers.size(0)
    if starts.shape != ends.shape or starts.ndim != 2 or starts.size(1) != 2:
        raise ValueError("starts and ends must both have shape [n, 2]")
    if centers.ndim != 2 or centers.size(1) != 2:
        raise ValueError("centers must have shape [m, 2]")
    if half_sizes.numel() != m:
        raise ValueError("half_sizes must have shape [m]")
    if n == 0 or m == 0:
        return torch.zeros((n, m), dtype=torch.float64)

    half = half_sizes[:, None]
    top_left = centers + torch.cat((-half, half), dim=1)
    top_right = centers + torch.cat((half, half), dim=1)
    bottom_right = centers + torch.cat((half, -half), dim=1)
    bottom_left = centers + torch.cat((-half, -half), dim=1)
    edge_starts = torch.stack(
        (top_left, top_right, bottom_right, bottom_left), dim=1
    )
    edge_ends = torch.stack(
        (top_right, bottom_right, bottom_left, top_left), dim=1
    )

    distances = _segment_segment_distance(
        starts[:, None, None, :],
        ends[:, None, None, :],
        edge_starts[None, :, :, :],
        edge_ends[None, :, :, :],
    ).amin(dim=-1)

    inside_start = (
        (starts[:, None, :] - centers[None, :, :]).abs()
        <= half_sizes[None, :, None] + EPS
    ).all(dim=-1)
    return torch.where(inside_start, torch.zeros_like(distances), distances)


def swept_disc_square_matrix(
    starts: torch.Tensor,
    ends: torch.Tensor,
    radii: torch.Tensor,
    centers: torch.Tensor,
    half_sizes: torch.Tensor,
) -> torch.Tensor:
    """Return exact inclusive swept disc--square collisions ``[n,m]``."""

    distances = segment_square_distances(starts, ends, centers, half_sizes)
    radii = radii.to(dtype=torch.float64).reshape(-1)
    if radii.numel() != starts.size(0):
        raise ValueError("radii must have shape [n]")
    return distances <= radii[:, None] + EPS


def exact_scene_labels(
    agents: Sequence[AgentState],
    obstacles: Sequence[SquareObstacle],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-agent ``(all, agent, obstacle)`` float labels."""

    starts = _as_points([agent.current for agent in agents])
    ends = _as_points([agent.declared for agent in agents])
    radii = torch.tensor([agent.radius for agent in agents], dtype=torch.float64)
    agent_labels = swept_disc_pair_matrix(starts, ends, radii).any(dim=1)

    if obstacles:
        centers = _as_points([obstacle.center for obstacle in obstacles])
        half_sizes = torch.tensor(
            [obstacle.half_size for obstacle in obstacles], dtype=torch.float64
        )
        obstacle_labels = swept_disc_square_matrix(
            starts, ends, radii, centers, half_sizes
        ).any(dim=1)
    else:
        obstacle_labels = torch.zeros(len(agents), dtype=torch.bool)
    all_labels = agent_labels | obstacle_labels
    return tuple(label.to(torch.float32) for label in (all_labels, agent_labels, obstacle_labels))


def point_square_distance(
    points: torch.Tensor,
    centers: torch.Tensor,
    half_sizes: torch.Tensor,
) -> torch.Tensor:
    """Euclidean point-to-closed-square distance for all ``[n,m]`` pairs."""

    points = points.to(dtype=torch.float64)
    centers = centers.to(dtype=torch.float64)
    half_sizes = half_sizes.to(dtype=torch.float64).reshape(-1)
    delta = (
        (points[:, None, :] - centers[None, :, :]).abs()
        - half_sizes[None, :, None]
    ).clamp_min(0.0)
    return delta.norm(dim=-1)


def attainable_obstacle_mask(
    agents: Sequence[AgentState],
    obstacles: Sequence[SquareObstacle],
) -> torch.Tensor:
    """Lossless broad phase: ``dist(p_i,Q_o) <= ||q_i-p_i|| + r_i``."""

    if not obstacles:
        return torch.zeros(0, dtype=torch.bool)
    starts = _as_points([agent.current for agent in agents])
    ends = _as_points([agent.declared for agent in agents])
    steps = (ends - starts).norm(dim=1)
    radii = torch.tensor([agent.radius for agent in agents], dtype=torch.float64)
    centers = _as_points([obstacle.center for obstacle in obstacles])
    half_sizes = torch.tensor(
        [obstacle.half_size for obstacle in obstacles], dtype=torch.float64
    )
    distance = point_square_distance(starts, centers, half_sizes)
    return (distance <= (steps + radii)[:, None] + EPS).any(dim=0)


def select_attainable_obstacles(
    agents: Sequence[AgentState],
    obstacles: Sequence[SquareObstacle],
) -> tuple[SquareObstacle, ...]:
    mask = attainable_obstacle_mask(agents, obstacles)
    return tuple(obstacle for obstacle, keep in zip(obstacles, mask.tolist()) if keep)

