"""Two-stage deterministic synthetic data generation.

Stage 1 contains simple collision primitives.  Stage 2 contains grouped
direct-to-goal proposals and local repair alternatives from complete worlds.
All proposals derived from one world share a group and therefore one split.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .entities import AgentState, Scene, SquareObstacle
from .graph import GraphSample, build_graph
from .splits import SPLIT_NAMES, SplitFractions, assert_group_disjoint, partition_group_ids


@dataclass
class DatasetBundle:
    primitive: dict[str, list[GraphSample]]
    controller: dict[str, list[GraphSample]]
    manifest: dict[str, object]

    def assert_disjoint(self) -> None:
        all_splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
        for stage in (self.primitive, self.controller):
            for split, graphs in stage.items():
                all_splits[split].extend(graph.group_id for graph in graphs)
        assert_group_disjoint(all_splits)


def _point(value: np.ndarray) -> tuple[float, float]:
    return float(value[0]), float(value[1])


def _transform_matrix(
    rng: np.random.Generator, preserve_axis_aligned_squares: bool
) -> np.ndarray:
    angle = (
        int(rng.integers(0, 4)) * math.pi / 2.0
        if preserve_axis_aligned_squares
        else float(rng.uniform(0.0, 2.0 * math.pi))
    )
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=float,
    )
    if bool(rng.integers(0, 2)):
        rotation = rotation @ np.diag([-1.0, 1.0])
    return rotation


def _primitive_group(index: int, data_seed: int) -> list[Scene]:
    rng = np.random.default_rng(data_seed + 7919 * index)
    cases = (
        "head_on",
        "crossing",
        "overtaking",
        "tangent",
        "agent_near_miss",
        "parallel_safe",
        "square_face",
        "square_corner_hit",
        "square_corner_near_miss",
        "square_safe",
    )
    case_name = cases[index % len(cases)]
    radius = 0.22
    agents: list[tuple[np.ndarray, np.ndarray, float]] = []
    obstacles: list[tuple[np.ndarray, float]] = []

    if case_name == "head_on":
        agents = [(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), radius),
                  (np.array([1.0, 0.0]), np.array([-1.0, 0.0]), radius)]
    elif case_name == "crossing":
        agents = [(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), radius),
                  (np.array([0.0, -1.0]), np.array([0.0, 1.0]), radius)]
    elif case_name == "overtaking":
        agents = [(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), radius),
                  (np.array([-0.1, 0.0]), np.array([0.4, 0.0]), radius)]
    elif case_name == "tangent":
        agents = [(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), radius),
                  (np.array([0.0, 2.0 * radius]), np.array([0.0, 2.0 * radius]), radius)]
    elif case_name == "agent_near_miss":
        agents = [(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), radius),
                  (np.array([0.0, 2.0 * radius + 0.08]), np.array([0.0, 2.0 * radius + 0.08]), radius)]
    elif case_name == "parallel_safe":
        agents = [(np.array([-1.0, -0.5]), np.array([1.0, -0.5]), radius),
                  (np.array([-1.0, 0.5]), np.array([1.0, 0.5]), radius)]
    elif case_name == "square_face":
        agents = [(np.array([-1.2, 0.0]), np.array([1.2, 0.0]), 0.20)]
        obstacles = [(np.array([0.0, 0.0]), 0.35)]
    elif case_name == "square_corner_hit":
        agents = [(np.array([0.25, 0.80]), np.array([0.80, 0.25]), 0.20)]
        obstacles = [(np.array([0.0, 0.0]), 0.40)]
    elif case_name == "square_corner_near_miss":
        agents = [(np.array([0.30, 0.80]), np.array([0.80, 0.30]), 0.20)]
        obstacles = [(np.array([0.0, 0.0]), 0.40)]
    else:
        agents = [(np.array([-1.2, 0.9]), np.array([1.2, 0.9]), 0.20)]
        obstacles = [(np.array([0.0, 0.0]), 0.35)]

    matrix = _transform_matrix(rng, preserve_axis_aligned_squares=bool(obstacles))
    scale = float(rng.uniform(0.75, 1.35))
    translation = rng.uniform(3.0, 9.0, size=2)
    transformed_agents = tuple(
        AgentState(
            agent_id=agent_index,
            current=_point(translation + scale * (matrix @ start)),
            declared=_point(translation + scale * (matrix @ end)),
            radius=agent_radius * scale,
        )
        for agent_index, (start, end, agent_radius) in enumerate(agents)
    )
    transformed_obstacles = tuple(
        SquareObstacle(
            obstacle_id=1000 + obstacle_index,
            center=_point(translation + scale * (matrix @ center)),
            half_size=half_size * scale,
        )
        for obstacle_index, (center, half_size) in enumerate(obstacles)
    )
    return [
        Scene(
            group_id=f"primitive-{index:06d}",
            agents=transformed_agents,
            obstacles=transformed_obstacles,
            stage="primitive",
            case_name=case_name,
        )
    ]


def _safe_unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return np.zeros(2, dtype=float)
    return vector / norm


def _rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]],
        dtype=float,
    )


def _point_square_distance_numpy(
    point: np.ndarray, center: np.ndarray, half_size: float
) -> float:
    delta = np.maximum(np.abs(point - center) - half_size, 0.0)
    return float(np.linalg.norm(delta))


def _sample_valid_starts(
    rng: np.random.Generator,
    num_agents: int,
    world_size: float,
    radii: np.ndarray,
) -> np.ndarray:
    starts: list[np.ndarray] = []
    for index in range(num_agents):
        radius = float(radii[index])
        for _ in range(2000):
            candidate = rng.uniform(radius + 0.1, world_size - radius - 0.1, size=2)
            if all(
                np.linalg.norm(candidate - other) > radius + radii[other_index] + 0.08
                for other_index, other in enumerate(starts)
            ):
                starts.append(candidate)
                break
        else:
            raise RuntimeError("Could not sample a nonoverlapping agent configuration")
    return np.stack(starts)


def _admissible_endpoint(
    current: np.ndarray,
    direction: np.ndarray,
    requested_step: float,
    world_size: float,
    radius: float,
) -> np.ndarray:
    """Shorten a proposal analytically so the full disc remains in the world."""

    direction = _safe_unit(direction)
    if requested_step <= 0.0 or np.linalg.norm(direction) <= 1.0e-12:
        return current.copy()
    lower, upper = radius, world_size - radius
    maximum = float(requested_step)
    for axis in range(2):
        if direction[axis] > 1.0e-12:
            maximum = min(maximum, (upper - current[axis]) / direction[axis])
        elif direction[axis] < -1.0e-12:
            maximum = min(maximum, (lower - current[axis]) / direction[axis])
    endpoint = current + max(0.0, maximum) * direction
    if bool((endpoint < lower - 1.0e-9).any() or (endpoint > upper + 1.0e-9).any()):
        raise RuntimeError("Analytic boundary shortening produced an invalid endpoint")
    return endpoint


def _valid_square_candidate(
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
    for point_set in (starts, goals):
        for point, radius in zip(point_set, radii):
            if _point_square_distance_numpy(point, center, half_size) <= radius + 0.06:
                return False
    for other_center, other_half_size in existing:
        separation = np.abs(center - other_center)
        if bool((separation <= half_size + other_half_size + 0.06).all()):
            return False
    return True


def validate_controller_scene(scene: Scene) -> list[str]:
    """Return deterministic physical-validity violations for a stage-2 scene."""

    world_size = float(scene.metadata["world_size"])
    issues: list[str] = []
    for agent in scene.agents:
        for name, point in (("current", agent.current), ("declared", agent.declared)):
            vector = np.asarray(point, dtype=float)
            if bool(
                (vector < agent.radius - 1.0e-8).any()
                or (vector > world_size - agent.radius + 1.0e-8).any()
            ):
                issues.append(f"agent {agent.agent_id} {name} outside admissible world")
    for first in range(len(scene.agents)):
        for second in range(first + 1, len(scene.agents)):
            a, b = scene.agents[first], scene.agents[second]
            distance = np.linalg.norm(np.asarray(a.current) - np.asarray(b.current))
            if distance <= a.radius + b.radius:
                issues.append(f"agents {a.agent_id},{b.agent_id} initially overlap")
    for obstacle in scene.obstacles:
        center = np.asarray(obstacle.center, dtype=float)
        if bool(
            (center - obstacle.half_size < -1.0e-8).any()
            or (center + obstacle.half_size > world_size + 1.0e-8).any()
        ):
            issues.append(f"obstacle {obstacle.obstacle_id} outside world")
        for agent in scene.agents:
            if _point_square_distance_numpy(
                np.asarray(agent.current), center, obstacle.half_size
            ) <= agent.radius:
                issues.append(
                    f"agent {agent.agent_id} initially overlaps obstacle {obstacle.obstacle_id}"
                )
    for first in range(len(scene.obstacles)):
        for second in range(first + 1, len(scene.obstacles)):
            a, b = scene.obstacles[first], scene.obstacles[second]
            separation = np.abs(np.asarray(a.center) - np.asarray(b.center))
            if bool((separation <= a.half_size + b.half_size).all()):
                issues.append(
                    f"obstacles {a.obstacle_id},{b.obstacle_id} overlap"
                )
    goals = scene.metadata.get("goals")
    if goals is not None:
        if len(goals) != len(scene.agents):
            issues.append("goal count does not match agent count")
        else:
            for agent, goal in zip(scene.agents, goals):
                goal_point = np.asarray(goal, dtype=float)
                if bool(
                    (goal_point < agent.radius - 1.0e-8).any()
                    or (goal_point > world_size - agent.radius + 1.0e-8).any()
                ):
                    issues.append(f"agent {agent.agent_id} goal outside admissible world")
                for obstacle in scene.obstacles:
                    if _point_square_distance_numpy(
                        goal_point,
                        np.asarray(obstacle.center),
                        obstacle.half_size,
                    ) <= agent.radius:
                        issues.append(
                            f"agent {agent.agent_id} goal overlaps obstacle {obstacle.obstacle_id}"
                        )
    return issues


def _controller_group(
    index: int,
    data_seed: int,
    proposals_per_group: int,
) -> list[Scene]:
    rng = np.random.default_rng(data_seed + 104729 * index)
    world_size = float(rng.uniform(10.0, 25.0))
    num_agents = int(rng.integers(3, 11))
    num_obstacles = int(rng.integers(2, 13))
    radii = rng.uniform(0.18, 0.38, size=num_agents)
    starts = _sample_valid_starts(rng, num_agents, world_size, radii)
    steps = rng.uniform(0.45, 1.35, size=num_agents)

    mode = index % 3
    if mode == 0:
        common = rng.uniform(0.35 * world_size, 0.65 * world_size, size=2)
        goals = common[None, :] + rng.normal(0.0, 0.25, size=(num_agents, 2))
        scenario_name = "common_goal"
    elif mode == 1:
        goals = starts[::-1].copy()
        scenario_name = "exchange"
    else:
        goals = rng.uniform(1.0, world_size - 1.0, size=(num_agents, 2))
        scenario_name = "random_goals"
    for agent_index, radius in enumerate(radii):
        goals[agent_index] = np.minimum(
            np.maximum(goals[agent_index], radius + 0.1),
            world_size - radius - 0.1,
        )

    obstacle_specs: list[tuple[np.ndarray, float]] = []
    if index % 2 == 0:
        direction = _safe_unit(goals[0] - starts[0])
        nominal_length = min(steps[0], float(np.linalg.norm(goals[0] - starts[0])))
        half_size = float(rng.uniform(0.20, 0.35))
        required = float(radii[0] + half_size + 0.08)
        if nominal_length > required + 0.08:
            center = starts[0] + min(required + 0.04, 0.9 * nominal_length) * direction
            if _valid_square_candidate(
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
        half_size = float(rng.uniform(0.25, 0.75))
        accepted = False
        for _ in range(3000):
            center = rng.uniform(half_size + 0.1, world_size - half_size - 0.1, size=2)
            if _valid_square_candidate(
                center,
                half_size,
                world_size,
                starts,
                goals,
                radii,
                obstacle_specs,
            ):
                obstacle_specs.append((center, half_size))
                accepted = True
                break
        if not accepted:
            raise RuntimeError("Could not sample a physically valid obstacle layout")

    obstacles = tuple(
        SquareObstacle(
            obstacle_id=1000 + obstacle_index,
            center=_point(center),
            half_size=float(half_size),
        )
        for obstacle_index, (center, half_size) in enumerate(obstacle_specs)
    )

    scenes = []
    repair_angles = (math.pi / 6.0, -math.pi / 6.0, math.pi / 3.0, -math.pi / 3.0)
    for proposal_index in range(proposals_per_group):
        agents = []
        for agent_index in range(num_agents):
            direction = _safe_unit(goals[agent_index] - starts[agent_index])
            step = min(steps[agent_index], float(np.linalg.norm(goals[agent_index] - starts[agent_index])))
            if proposal_index > 0 and agent_index == (proposal_index - 1) % num_agents:
                direction = _rotate(
                    direction,
                    repair_angles[(proposal_index - 1) % len(repair_angles)],
                )
                step *= 0.5 if proposal_index % 2 == 0 else 1.0
            declared = _admissible_endpoint(
                starts[agent_index],
                direction,
                step,
                world_size,
                float(radii[agent_index]),
            )
            agents.append(
                AgentState(
                    agent_id=agent_index,
                    current=_point(starts[agent_index]),
                    declared=_point(declared),
                    radius=float(radii[agent_index]),
                )
            )
        scenes.append(
            Scene(
                group_id=f"controller-{index:06d}",
                agents=tuple(agents),
                obstacles=obstacles,
                stage="controller",
                case_name="direct" if proposal_index == 0 else "local_repair",
                metadata={
                    "world_size": world_size,
                    "scenario": scenario_name,
                    "proposal_index": proposal_index,
                    "goals": [_point(goal) for goal in goals],
                },
            )
        )
        issues = validate_controller_scene(scenes[-1])
        if issues:
            raise RuntimeError(f"Invalid controller scene: {issues}")
    return scenes


def _collect_after_group_split(
    grouped_scenes: Sequence[Sequence[Scene]],
    assignment: Mapping[str, str],
) -> dict[str, list[GraphSample]]:
    output = {name: [] for name in SPLIT_NAMES}
    for scenes in grouped_scenes:
        for scene in scenes:
            output[assignment[scene.group_id]].append(build_graph(scene))
    return output


def build_two_stage_datasets(
    primitive_groups: int,
    controller_groups: int,
    proposals_per_controller_group: int = 3,
    data_seed: int = 20260731,
    split_seed: int = 41041,
    fractions: SplitFractions = SplitFractions(),
) -> DatasetBundle:
    if primitive_groups < 4 or controller_groups < 4:
        raise ValueError("At least four groups per stage are required")
    if proposals_per_controller_group < 1:
        raise ValueError("proposals_per_controller_group must be positive")

    primitive_scenes = [
        _primitive_group(index, data_seed) for index in range(primitive_groups)
    ]
    controller_scenes = [
        _controller_group(index, data_seed + 1_000_000, proposals_per_controller_group)
        for index in range(controller_groups)
    ]
    primitive_ids = [scenes[0].group_id for scenes in primitive_scenes]
    controller_ids = [scenes[0].group_id for scenes in controller_scenes]
    primitive_assignment = partition_group_ids(primitive_ids, split_seed, fractions)
    controller_assignment = partition_group_ids(controller_ids, split_seed + 1, fractions)
    controller_flat = [scene for scenes in controller_scenes for scene in scenes]
    validity_violations = sum(
        len(validate_controller_scene(scene)) for scene in controller_flat
    )
    if validity_violations:
        raise RuntimeError(
            f"Controller dataset contains {validity_violations} validity violations"
        )

    bundle = DatasetBundle(
        primitive=_collect_after_group_split(primitive_scenes, primitive_assignment),
        controller=_collect_after_group_split(controller_scenes, controller_assignment),
        manifest={
            "data_seed": data_seed,
            "split_seed": split_seed,
            "split_fractions": fractions.as_dict(),
            "primitive_groups": primitive_groups,
            "controller_groups": controller_groups,
            "proposals_per_controller_group": proposals_per_controller_group,
            "primitive_group_assignment": primitive_assignment,
            "controller_group_assignment": controller_assignment,
            "split_before_graph_collection": True,
            "controller_world_size_range": [10.0, 25.0],
            "controller_agent_count_range": [3, 10],
            "controller_initial_configuration_validation": "required_zero_violations",
            "controller_scenes_validated": len(controller_flat),
            "controller_validity_violations": validity_violations,
            "observed_controller_world_size_range": [
                min(float(scene.metadata["world_size"]) for scene in controller_flat),
                max(float(scene.metadata["world_size"]) for scene in controller_flat),
            ],
            "observed_controller_agent_count_range": [
                min(len(scene.agents) for scene in controller_flat),
                max(len(scene.agents) for scene in controller_flat),
            ],
        },
    )
    bundle.assert_disjoint()
    return bundle


def summarize_graphs(graphs: Iterable[GraphSample]) -> dict[str, int]:
    graphs = list(graphs)
    return {
        "graphs": len(graphs),
        "groups": len({graph.group_id for graph in graphs}),
        "receiver_nodes": sum(int(graph.receiver_mask.sum()) for graph in graphs),
        "all_positive": sum(int(graph.y_all[graph.receiver_mask].sum()) for graph in graphs),
        "agent_positive": sum(int(graph.y_agent[graph.receiver_mask].sum()) for graph in graphs),
        "obstacle_positive": sum(int(graph.y_obstacle[graph.receiver_mask].sum()) for graph in graphs),
        "selected_obstacles": sum(len(graph.selected_obstacle_ids) for graph in graphs),
    }
