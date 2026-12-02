"""Locked, physically valid held-out episodes for controller evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .entities import SquareObstacle


EPISODE_PROTOCOL_ID = "continuous_controller_heldout_v1"
SPLIT_EPISODE_PROTOCOL_ID = "continuous_controller_disjoint_suites_v1"


@dataclass(frozen=True)
class MotionAgentSpec:
    agent_id: int
    start: tuple[float, float]
    goal: tuple[float, float]
    radius: float
    step_size: float


@dataclass(frozen=True)
class EvaluationEpisode:
    group_id: str
    world_size: float
    agents: tuple[MotionAgentSpec, ...]
    obstacles: tuple[SquareObstacle, ...]
    case_name: str

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "world_size": self.world_size,
            "agents": [asdict(agent) for agent in self.agents],
            "obstacles": [asdict(obstacle) for obstacle in self.obstacles],
            "case_name": self.case_name,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "EvaluationEpisode":
        return cls(
            group_id=str(payload["group_id"]),
            world_size=float(payload["world_size"]),
            agents=tuple(
                MotionAgentSpec(
                    agent_id=int(row["agent_id"]),
                    start=tuple(float(value) for value in row["start"]),
                    goal=tuple(float(value) for value in row["goal"]),
                    radius=float(row["radius"]),
                    step_size=float(row["step_size"]),
                )
                for row in payload["agents"]
            ),
            obstacles=tuple(
                SquareObstacle(
                    obstacle_id=int(row["obstacle_id"]),
                    center=tuple(float(value) for value in row["center"]),
                    half_size=float(row["half_size"]),
                )
                for row in payload["obstacles"]
            ),
            case_name=str(payload["case_name"]),
        )


def _point_square_distance(
    point: np.ndarray, center: np.ndarray, half_size: float
) -> float:
    delta = np.maximum(np.abs(point - center) - half_size, 0.0)
    return float(np.linalg.norm(delta))


def validate_episode(episode: EvaluationEpisode) -> list[str]:
    issues: list[str] = []
    world_size = episode.world_size
    if world_size <= 0.0 or not episode.agents:
        issues.append("world and agent set must be nonempty")
        return issues
    ids = [agent.agent_id for agent in episode.agents]
    if len(ids) != len(set(ids)):
        issues.append("agent IDs are not unique")
    for agent in episode.agents:
        if agent.radius <= 0.0 or agent.step_size <= 0.0:
            issues.append(f"agent {agent.agent_id} has invalid size or step")
        for name, value in (("start", agent.start), ("goal", agent.goal)):
            point = np.asarray(value, dtype=float)
            if bool(
                (point < agent.radius - 1.0e-9).any()
                or (point > world_size - agent.radius + 1.0e-9).any()
            ):
                issues.append(f"agent {agent.agent_id} {name} is outside the world")
    for first in range(len(episode.agents)):
        for second in range(first + 1, len(episode.agents)):
            a, b = episode.agents[first], episode.agents[second]
            if np.linalg.norm(np.asarray(a.start) - np.asarray(b.start)) <= a.radius + b.radius:
                issues.append(f"agents {a.agent_id},{b.agent_id} overlap initially")
            if np.linalg.norm(np.asarray(a.goal) - np.asarray(b.goal)) <= a.radius + b.radius:
                issues.append(f"agent goals {a.agent_id},{b.agent_id} overlap")
    for obstacle in episode.obstacles:
        center = np.asarray(obstacle.center, dtype=float)
        if bool(
            (center - obstacle.half_size < -1.0e-9).any()
            or (center + obstacle.half_size > world_size + 1.0e-9).any()
        ):
            issues.append(f"obstacle {obstacle.obstacle_id} is outside the world")
        for agent in episode.agents:
            for name, value in (("start", agent.start), ("goal", agent.goal)):
                if _point_square_distance(
                    np.asarray(value), center, obstacle.half_size
                ) <= agent.radius:
                    issues.append(
                        f"agent {agent.agent_id} {name} overlaps obstacle {obstacle.obstacle_id}"
                    )
    for first in range(len(episode.obstacles)):
        for second in range(first + 1, len(episode.obstacles)):
            a, b = episode.obstacles[first], episode.obstacles[second]
            separation = np.abs(np.asarray(a.center) - np.asarray(b.center))
            if bool((separation <= a.half_size + b.half_size).all()):
                issues.append(f"obstacles {a.obstacle_id},{b.obstacle_id} overlap")
    return issues


def _targeted_episodes() -> list[EvaluationEpisode]:
    return [
        EvaluationEpisode(
            group_id="heldout-continuous-v1-head-on",
            world_size=25.0,
            agents=(
                MotionAgentSpec(0, (7.0, 12.5), (18.0, 12.5), 0.35, 1.0),
                MotionAgentSpec(1, (18.0, 12.5), (7.0, 12.5), 0.35, 1.0),
            ),
            obstacles=(),
            case_name="head_on",
        ),
        EvaluationEpisode(
            group_id="heldout-continuous-v1-obstacle-entry",
            world_size=25.0,
            agents=(
                MotionAgentSpec(0, (5.0, 12.5), (20.0, 12.5), 0.35, 1.0),
            ),
            obstacles=(SquareObstacle(1000, (12.5, 12.5), 1.1),),
            case_name="obstacle_entry",
        ),
        EvaluationEpisode(
            group_id="heldout-continuous-v1-converging",
            world_size=25.0,
            agents=(
                MotionAgentSpec(0, (6.0, 7.0), (19.0, 14.5), 0.32, 1.0),
                MotionAgentSpec(1, (6.0, 12.5), (19.0, 12.5), 0.32, 1.0),
                MotionAgentSpec(2, (6.0, 18.0), (19.0, 10.5), 0.32, 1.0),
            ),
            obstacles=(),
            case_name="converging_agents",
        ),
    ]


def _sample_nonoverlapping_points(
    rng: np.random.Generator,
    radii: np.ndarray,
    world_size: float,
) -> np.ndarray:
    maximum_radius = float(radii.max())
    points: list[np.ndarray] = []
    for index, radius in enumerate(radii):
        for _ in range(3000):
            point = rng.uniform(
                maximum_radius + 0.2,
                world_size - maximum_radius - 0.2,
                size=2,
            )
            if all(
                np.linalg.norm(point - other)
                > radius + radii[other_index] + 0.2
                for other_index, other in enumerate(points)
            ):
                points.append(point)
                break
        else:
            raise RuntimeError("Could not sample nonoverlapping points")
    return np.stack(points)


def _square_is_valid(
    center: np.ndarray,
    half_size: float,
    world_size: float,
    starts: np.ndarray,
    goals: np.ndarray,
    radii: np.ndarray,
    existing: Sequence[tuple[np.ndarray, float]],
) -> bool:
    if bool((center - half_size < 0.0).any() or (center + half_size > world_size).any()):
        return False
    for points in (starts, goals):
        for point, radius in zip(points, radii):
            if _point_square_distance(point, center, half_size) <= radius + 0.08:
                return False
    for other_center, other_half in existing:
        if bool((np.abs(center - other_center) <= half_size + other_half + 0.1).all()):
            return False
    return True


def _random_episode(index: int, seed: int) -> EvaluationEpisode:
    rng = np.random.default_rng(seed + 13007 * index)
    world_size = 25.0
    num_agents = int(rng.integers(6, 11))
    radii = rng.uniform(0.24, 0.38, size=num_agents)
    starts = _sample_nonoverlapping_points(rng, radii, world_size)
    goals = _sample_nonoverlapping_points(rng, radii, world_size)
    if index % 3 == 0:
        goals = starts[::-1].copy()
    steps = rng.uniform(0.70, 1.15, size=num_agents)

    num_obstacles = int(rng.integers(4, 9))
    obstacle_specs: list[tuple[np.ndarray, float]] = []
    if index % 2 == 0:
        direction = goals[0] - starts[0]
        distance = float(np.linalg.norm(direction))
        if distance > 3.0:
            direction /= distance
            half_size = 0.45
            center = starts[0] + min(2.2, 0.4 * distance) * direction
            if _square_is_valid(
                center,
                half_size,
                world_size,
                starts,
                goals,
                radii,
                obstacle_specs,
            ):
                obstacle_specs.append((center, half_size))
    while len(obstacle_specs) < num_obstacles:
        half_size = float(rng.uniform(0.35, 0.90))
        for _ in range(4000):
            center = rng.uniform(half_size + 0.2, world_size - half_size - 0.2, size=2)
            if _square_is_valid(
                center,
                half_size,
                world_size,
                starts,
                goals,
                radii,
                obstacle_specs,
            ):
                obstacle_specs.append((center, half_size))
                break
        else:
            raise RuntimeError("Could not sample a valid square layout")

    episode = EvaluationEpisode(
        group_id=f"heldout-continuous-v1-random-{index:03d}",
        world_size=world_size,
        agents=tuple(
            MotionAgentSpec(
                agent_id=agent_id,
                start=tuple(float(value) for value in starts[agent_id]),
                goal=tuple(float(value) for value in goals[agent_id]),
                radius=float(radii[agent_id]),
                step_size=float(steps[agent_id]),
            )
            for agent_id in range(num_agents)
        ),
        obstacles=tuple(
            SquareObstacle(
                obstacle_id=1000 + obstacle_id,
                center=tuple(float(value) for value in center),
                half_size=float(half_size),
            )
            for obstacle_id, (center, half_size) in enumerate(obstacle_specs)
        ),
        case_name="random_heldout",
    )
    issues = validate_episode(episode)
    if issues:
        raise RuntimeError(f"Generated invalid held-out episode: {issues}")
    return episode


def generate_episode_suite(num_episodes: int, seed: int) -> list[EvaluationEpisode]:
    if num_episodes < 3:
        raise ValueError("At least three episodes are needed for representative cases")
    episodes = _targeted_episodes()
    episodes.extend(
        _random_episode(index, seed) for index in range(num_episodes - len(episodes))
    )
    for episode in episodes:
        issues = validate_episode(episode)
        if issues:
            raise RuntimeError(f"Invalid episode {episode.group_id}: {issues}")
    return episodes


def _suite_hash(episodes: Sequence[EvaluationEpisode]) -> str:
    canonical = json.dumps(
        [episode.to_dict() for episode in episodes],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_or_create_locked_suite(
    path: Path,
    num_episodes: int,
    seed: int,
) -> tuple[list[EvaluationEpisode], dict[str, object]]:
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get("protocol_id") != EPISODE_PROTOCOL_ID:
            raise ValueError("Episode protocol mismatch")
        if payload.get("seed") != seed or payload.get("num_episodes") != num_episodes:
            raise ValueError("Existing locked episode manifest does not match requested run")
        episodes = [EvaluationEpisode.from_dict(row) for row in payload["episodes"]]
        if _suite_hash(episodes) != payload.get("episode_sha256"):
            raise ValueError("Locked episode manifest hash mismatch")
        return episodes, payload

    episodes = generate_episode_suite(num_episodes, seed)
    payload = {
        "protocol_id": EPISODE_PROTOCOL_ID,
        "seed": seed,
        "num_episodes": num_episodes,
        "episode_sha256": _suite_hash(episodes),
        "held_out_from_training_group_prefixes": ["primitive-", "controller-"],
        "episodes": [episode.to_dict() for episode in episodes],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    # Return the persisted JSON representation so a newly created lock and a
    # subsequently loaded lock have exactly the same public value (tuples in
    # dataclass fields are serialized as JSON arrays/lists).
    return episodes, json.loads(path.read_text())


def _split_prefix(split_name: str) -> str:
    if not split_name or not split_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("split_name must contain only letters, digits, '-' or '_'")
    return f"heldout-continuous-v2-{split_name}"


def _parameterized_targeted_episodes(
    seed: int,
    split_name: str,
) -> list[EvaluationEpisode]:
    """Create recognizable but suite-specific stress cases.

    The geometry is sampled from the suite seed so development and confirmation
    do not share the fixed pilot scenarios.
    """

    prefix = _split_prefix(split_name)
    rng = np.random.default_rng(seed + 910_247)
    world_size = 25.0

    head_y = float(rng.uniform(9.0, 16.0))
    head_left = float(rng.uniform(5.5, 7.5))
    head_right = float(rng.uniform(17.5, 19.5))
    head_radius = float(rng.uniform(0.28, 0.36))
    head_step = float(rng.uniform(0.85, 1.10))

    obstacle_y = float(rng.uniform(8.0, 17.0))
    obstacle_left = float(rng.uniform(4.5, 6.0))
    obstacle_right = float(rng.uniform(19.0, 20.5))
    obstacle_x = float(rng.uniform(11.5, 13.5))
    obstacle_half = float(rng.uniform(0.75, 1.15))
    obstacle_radius = float(rng.uniform(0.28, 0.36))
    obstacle_step = float(rng.uniform(0.85, 1.10))

    converge_start_x = float(rng.uniform(5.5, 7.0))
    converge_goal_x = float(rng.uniform(18.0, 19.5))
    converge_mid_y = float(rng.uniform(12.0, 13.0))
    converge_spread = float(rng.uniform(4.3, 5.0))
    converge_goal_spread = float(rng.uniform(1.6, 2.0))
    converge_radius = float(rng.uniform(0.28, 0.34))
    converge_step = float(rng.uniform(0.85, 1.05))

    episodes = [
        EvaluationEpisode(
            group_id=f"{prefix}-head-on",
            world_size=world_size,
            agents=(
                MotionAgentSpec(
                    0,
                    (head_left, head_y),
                    (head_right, head_y),
                    head_radius,
                    head_step,
                ),
                MotionAgentSpec(
                    1,
                    (head_right, head_y),
                    (head_left, head_y),
                    head_radius,
                    head_step,
                ),
            ),
            obstacles=(),
            case_name="head_on",
        ),
        EvaluationEpisode(
            group_id=f"{prefix}-obstacle-entry",
            world_size=world_size,
            agents=(
                MotionAgentSpec(
                    0,
                    (obstacle_left, obstacle_y),
                    (obstacle_right, obstacle_y),
                    obstacle_radius,
                    obstacle_step,
                ),
            ),
            obstacles=(
                SquareObstacle(
                    1000,
                    (obstacle_x, obstacle_y),
                    obstacle_half,
                ),
            ),
            case_name="obstacle_entry",
        ),
        EvaluationEpisode(
            group_id=f"{prefix}-converging",
            world_size=world_size,
            agents=(
                MotionAgentSpec(
                    0,
                    (converge_start_x, converge_mid_y - converge_spread),
                    (converge_goal_x, converge_mid_y + converge_goal_spread),
                    converge_radius,
                    converge_step,
                ),
                MotionAgentSpec(
                    1,
                    (converge_start_x, converge_mid_y),
                    (converge_goal_x, converge_mid_y),
                    converge_radius,
                    converge_step,
                ),
                MotionAgentSpec(
                    2,
                    (converge_start_x, converge_mid_y + converge_spread),
                    (converge_goal_x, converge_mid_y - converge_goal_spread),
                    converge_radius,
                    converge_step,
                ),
            ),
            obstacles=(),
            case_name="converging_agents",
        ),
    ]
    for episode in episodes:
        issues = validate_episode(episode)
        if issues:
            raise RuntimeError(f"Invalid targeted episode {episode.group_id}: {issues}")
    return episodes


def generate_split_episode_suite(
    num_episodes: int,
    seed: int,
    split_name: str,
) -> list[EvaluationEpisode]:
    """Generate a suite whose IDs and contents are isolated from other suites."""

    if num_episodes < 3:
        raise ValueError("At least three episodes are needed for representative cases")
    prefix = _split_prefix(split_name)
    episodes = _parameterized_targeted_episodes(seed, split_name)
    for index in range(num_episodes - len(episodes)):
        sampled = _random_episode(index, seed)
        episodes.append(
            EvaluationEpisode(
                group_id=f"{prefix}-random-{index:03d}",
                world_size=sampled.world_size,
                agents=sampled.agents,
                obstacles=sampled.obstacles,
                case_name=sampled.case_name,
            )
        )
    for episode in episodes:
        issues = validate_episode(episode)
        if issues:
            raise RuntimeError(f"Invalid episode {episode.group_id}: {issues}")
    return episodes


def load_or_create_split_suite(
    path: Path,
    num_episodes: int,
    seed: int,
    split_name: str,
) -> tuple[list[EvaluationEpisode], dict[str, object]]:
    """Lock an independently named controller-evaluation suite to JSON."""

    if path.exists():
        payload = json.loads(path.read_text())
        expected = {
            "protocol_id": SPLIT_EPISODE_PROTOCOL_ID,
            "split_name": split_name,
            "seed": seed,
            "num_episodes": num_episodes,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Existing episode manifest {key} mismatch")
        episodes = [EvaluationEpisode.from_dict(row) for row in payload["episodes"]]
        if _suite_hash(episodes) != payload.get("episode_sha256"):
            raise ValueError("Locked episode manifest hash mismatch")
        return episodes, payload

    episodes = generate_split_episode_suite(num_episodes, seed, split_name)
    payload = {
        "protocol_id": SPLIT_EPISODE_PROTOCOL_ID,
        "split_name": split_name,
        "seed": seed,
        "num_episodes": num_episodes,
        "group_id_prefix": _split_prefix(split_name),
        "episode_sha256": _suite_hash(episodes),
        "held_out_from_training_group_prefixes": ["primitive-", "controller-"],
        "episodes": [episode.to_dict() for episode in episodes],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return episodes, json.loads(path.read_text())
