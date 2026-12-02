"""Continuous direct-to-goal controllers and proposal-level auditing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .entities import AgentState, Scene
from .episodes import EvaluationEpisode, MotionAgentSpec
from .geometry import (
    exact_scene_labels,
    swept_disc_pair_matrix,
    swept_disc_square_matrix,
)
from .graph import build_graph


@dataclass(frozen=True)
class RepairOption:
    name: str
    angle_radians: float
    step_scale: float


REPAIR_OPTIONS = (
    RepairOption("direct", 0.0, 1.0),
    RepairOption("slow", 0.0, 0.5),
    RepairOption("left_30", math.pi / 6.0, 1.0),
    RepairOption("right_30", -math.pi / 6.0, 1.0),
    RepairOption("left_60_slow", math.pi / 3.0, 0.75),
    RepairOption("right_60_slow", -math.pi / 3.0, 0.75),
    RepairOption("wait", 0.0, 0.0),
)


@dataclass
class CheckerDecision:
    unsafe_ids: set[int]
    scores: dict[int, float]


class ProposalChecker(Protocol):
    name: str

    def assess(self, scene: Scene) -> CheckerDecision:
        ...


class UngatedChecker:
    name = "ungated_direct_to_goal"

    def assess(self, scene: Scene) -> CheckerDecision:
        return CheckerDecision(unsafe_ids=set(), scores={})


class ExactOracleChecker:
    name = "exact_swept_oracle"

    def assess(self, scene: Scene) -> CheckerDecision:
        labels, _, _ = exact_scene_labels(scene.agents, scene.obstacles)
        scores = {
            agent.agent_id: float(labels[index])
            for index, agent in enumerate(scene.agents)
        }
        return CheckerDecision(
            unsafe_ids={agent_id for agent_id, score in scores.items() if score >= 0.5},
            scores=scores,
        )


class FrozenGATChecker:
    name = "frozen_swept_collision_gat"

    def __init__(
        self,
        checkpoint_path,
        device: str = "cpu",
        threshold: float | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model, self.payload = load_checkpoint(checkpoint_path, self.device)
        self.model.eval()
        self.checkpoint_threshold = float(self.payload["thresholds"]["all"])
        self.threshold = (
            self.checkpoint_threshold if threshold is None else float(threshold)
        )
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("Controller threshold must lie strictly between zero and one")

    @torch.no_grad()
    def assess(self, scene: Scene) -> CheckerDecision:
        graph = build_graph(scene)
        logits = self.model(
            graph.x.to(self.device), graph.edges["all"].to(self.device)
        )
        probabilities = torch.sigmoid(logits[graph.receiver_mask.to(self.device)]).cpu()
        scores = {
            agent.agent_id: float(probabilities[index])
            for index, agent in enumerate(scene.agents)
        }
        return CheckerDecision(
            unsafe_ids={
                agent_id
                for agent_id, probability in scores.items()
                if probability >= self.threshold
            },
            scores=scores,
        )


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return np.zeros(2, dtype=float)
    return vector / norm


def _rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.asarray(
        (
            cosine * vector[0] - sine * vector[1],
            sine * vector[0] + cosine * vector[1],
        ),
        dtype=float,
    )


def declared_endpoint(
    position: np.ndarray,
    goal: np.ndarray,
    spec: MotionAgentSpec,
    option: RepairOption,
    world_size: float,
) -> np.ndarray:
    """Apply one ordered repair and shorten analytically at goal/boundary."""

    direct = goal - position
    goal_distance = float(np.linalg.norm(direct))
    if goal_distance <= 1.0e-12 or option.step_scale <= 0.0:
        return position.copy()
    direction = _rotate(_unit(direct), option.angle_radians)
    requested = min(spec.step_size * option.step_scale, goal_distance)
    lower, upper = spec.radius, world_size - spec.radius
    allowed = requested
    for axis in range(2):
        if direction[axis] > 1.0e-12:
            allowed = min(allowed, (upper - position[axis]) / direction[axis])
        elif direction[axis] < -1.0e-12:
            allowed = min(allowed, (lower - position[axis]) / direction[axis])
    endpoint = position + max(0.0, allowed) * direction
    if option.angle_radians == 0.0 and requested >= goal_distance - 1.0e-12:
        endpoint = goal.copy()
    return endpoint


def proposal_scene(
    episode: EvaluationEpisode,
    positions: Mapping[int, np.ndarray],
    active_ids: Sequence[int],
    option_indices: Mapping[int, int],
) -> tuple[Scene, dict[int, np.ndarray]]:
    specs = {agent.agent_id: agent for agent in episode.agents}
    proposals: dict[int, np.ndarray] = {}
    agents = []
    for agent_id in sorted(active_ids):
        spec = specs[agent_id]
        endpoint = declared_endpoint(
            positions[agent_id],
            np.asarray(spec.goal, dtype=float),
            spec,
            REPAIR_OPTIONS[option_indices[agent_id]],
            episode.world_size,
        )
        proposals[agent_id] = endpoint
        agents.append(
            AgentState(
                agent_id=agent_id,
                current=tuple(float(value) for value in positions[agent_id]),
                declared=tuple(float(value) for value in endpoint),
                radius=spec.radius,
            )
        )
    return (
        Scene(
            group_id=episode.group_id,
            agents=tuple(agents),
            obstacles=episode.obstacles,
            stage="controller_evaluation",
            case_name=episode.case_name,
        ),
        proposals,
    )


def exact_events(scene: Scene) -> tuple[dict[int, int], list[dict[str, object]]]:
    agents = scene.agents
    starts = torch.tensor([agent.current for agent in agents], dtype=torch.float64)
    ends = torch.tensor([agent.declared for agent in agents], dtype=torch.float64)
    radii = torch.tensor([agent.radius for agent in agents], dtype=torch.float64)
    pair_matrix = swept_disc_pair_matrix(starts, ends, radii)
    events: list[dict[str, object]] = []
    for first in range(len(agents)):
        for second in range(first + 1, len(agents)):
            if bool(pair_matrix[first, second]):
                events.append(
                    {
                        "type": "agent_agent",
                        "agents": [agents[first].agent_id, agents[second].agent_id],
                    }
                )
    if scene.obstacles:
        centers = torch.tensor(
            [obstacle.center for obstacle in scene.obstacles], dtype=torch.float64
        )
        half_sizes = torch.tensor(
            [obstacle.half_size for obstacle in scene.obstacles], dtype=torch.float64
        )
        obstacle_matrix = swept_disc_square_matrix(
            starts, ends, radii, centers, half_sizes
        )
        for agent_index, agent in enumerate(agents):
            for obstacle_index, obstacle in enumerate(scene.obstacles):
                if bool(obstacle_matrix[agent_index, obstacle_index]):
                    events.append(
                        {
                            "type": "agent_obstacle",
                            "agent": agent.agent_id,
                            "obstacle": obstacle.obstacle_id,
                        }
                    )
    labels, _, _ = exact_scene_labels(agents, scene.obstacles)
    return (
        {
            agent.agent_id: int(labels[index])
            for index, agent in enumerate(agents)
        },
        events,
    )


def _points(mapping: Mapping[int, np.ndarray]) -> dict[str, list[float]]:
    return {
        str(key): [float(value[0]), float(value[1])]
        for key, value in sorted(mapping.items())
    }


def simulate_episode(
    episode: EvaluationEpisode,
    checker: ProposalChecker,
    max_steps: int = 200,
    stall_limit: int = 8,
    record_trace: bool = False,
) -> tuple[dict[str, object], dict[str, object] | None]:
    specs = {agent.agent_id: agent for agent in episode.agents}
    positions = {
        agent.agent_id: np.asarray(agent.start, dtype=float).copy()
        for agent in episode.agents
    }
    active = set(specs)
    arrived: set[int] = set()
    path_by_agent = {agent_id: 0.0 for agent_id in specs}
    confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    proposal_assessments = 0
    proposal_agent_rows = 0
    exact_positive_rows = 0
    repair_evaluations = 0
    holds = 0
    consecutive_holds = 0
    executed_collision_events: list[dict[str, object]] = []
    termination = "max_steps"
    trace_frames: list[dict[str, object]] = []
    steps_run = 0

    for timestep in range(max_steps):
        if not active:
            termination = "completed"
            break
        positions_before = {
            agent_id: position.copy() for agent_id, position in positions.items()
        }
        option_indices = {agent_id: 0 for agent_id in active}
        frame_candidates: list[dict[str, object]] = []
        committed = False
        held = False
        step_collision = False
        while True:
            scene, proposals = proposal_scene(
                episode, positions, sorted(active), option_indices
            )
            decision = checker.assess(scene)
            exact_labels, events = exact_events(scene)
            proposal_assessments += 1
            proposal_agent_rows += len(scene.agents)
            exact_positive_rows += sum(exact_labels.values())
            if isinstance(checker, FrozenGATChecker):
                for agent_id in active:
                    predicted = agent_id in decision.unsafe_ids
                    actual = bool(exact_labels[agent_id])
                    key = (
                        "tp" if predicted and actual else
                        "fp" if predicted and not actual else
                        "fn" if not predicted and actual else
                        "tn"
                    )
                    confusion[key] += 1

            candidate_record = {
                "assessment": proposal_assessments,
                "options": {
                    str(agent_id): REPAIR_OPTIONS[index].name
                    for agent_id, index in sorted(option_indices.items())
                },
                "proposals": _points(proposals),
                "unsafe_ids": sorted(decision.unsafe_ids),
                "scores": {
                    str(agent_id): score
                    for agent_id, score in sorted(decision.scores.items())
                },
                "exact_labels": {
                    str(agent_id): label
                    for agent_id, label in sorted(exact_labels.items())
                },
                "exact_events": events,
            }
            frame_candidates.append(candidate_record)

            if not decision.unsafe_ids:
                joint_distance = 0.0
                for agent_id in active:
                    movement = float(
                        np.linalg.norm(proposals[agent_id] - positions[agent_id])
                    )
                    path_by_agent[agent_id] += movement
                    joint_distance += movement
                    positions[agent_id] = proposals[agent_id]
                if joint_distance <= 1.0e-12:
                    candidate_record["decision"] = "joint_hold"
                    holds += 1
                    held = True
                else:
                    candidate_record["decision"] = "commit"
                    committed = True
                if events:
                    executed_collision_events.extend(
                        {"timestep": timestep, **event} for event in events
                    )
                    termination = "executed_collision"
                    step_collision = True
                else:
                    for agent_id in list(active):
                        if np.linalg.norm(
                            positions[agent_id] - np.asarray(specs[agent_id].goal)
                        ) <= 1.0e-8:
                            active.remove(agent_id)
                            arrived.add(agent_id)
                break

            repairable = [
                agent_id
                for agent_id in sorted(decision.unsafe_ids)
                if option_indices[agent_id] + 1 < len(REPAIR_OPTIONS)
            ]
            if not repairable:
                candidate_record["decision"] = "hold"
                holds += 1
                held = True
                break
            repair_agent = repairable[0]
            option_indices[repair_agent] += 1
            repair_evaluations += 1
            candidate_record["decision"] = f"repair_agent_{repair_agent}"

        if record_trace:
            trace_frames.append(
                {
                    "timestep": timestep,
                    "start_positions": _points(positions_before),
                    "candidates": frame_candidates,
                    "committed": committed,
                    "held": held,
                    "end_positions": _points(positions),
                    "active_after": sorted(active),
                    "arrived": sorted(arrived),
                }
            )
        steps_run += 1
        if step_collision:
            break
        if held:
            consecutive_holds += 1
            if consecutive_holds >= stall_limit:
                termination = "stalled_after_holds"
                break
        else:
            consecutive_holds = 0
    else:
        termination = "max_steps"

    completed = not active and not executed_collision_events
    completion_steps = steps_run if completed else None
    precision = confusion["tp"] / max(confusion["tp"] + confusion["fp"], 1)
    recall = confusion["tp"] / max(confusion["tp"] + confusion["fn"], 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    result = {
        "episode_id": episode.group_id,
        "case_name": episode.case_name,
        "controller": checker.name,
        "completed": completed,
        "termination": termination,
        "agents": len(specs),
        "arrived_agents": len(arrived),
        "completion_steps": completion_steps,
        "steps_run": steps_run,
        "path_length": sum(path_by_agent.values()),
        "path_length_by_agent": {
            str(agent_id): length for agent_id, length in sorted(path_by_agent.items())
        },
        "proposal_assessments": proposal_assessments,
        "proposal_agent_rows": proposal_agent_rows,
        "proposal_exact_positive_rows": exact_positive_rows,
        "repair_evaluations": repair_evaluations,
        "holds": holds,
        "executed_collision_events": len(executed_collision_events),
        "executed_collision_details": executed_collision_events,
        "proposal_confusion": confusion if isinstance(checker, FrozenGATChecker) else None,
        "proposal_precision": precision if isinstance(checker, FrozenGATChecker) else None,
        "proposal_recall": recall if isinstance(checker, FrozenGATChecker) else None,
        "proposal_f1": f1 if isinstance(checker, FrozenGATChecker) else None,
    }
    trace = None
    if record_trace:
        trace = {
            "episode": episode.to_dict(),
            "controller": checker.name,
            "repair_order": [option.name for option in REPAIR_OPTIONS],
            "result": result,
            "frames": trace_frames,
        }
    return result, trace
