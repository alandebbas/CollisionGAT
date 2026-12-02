"""Run one frozen continuous benchmark episode.

This module reuses the production collision-check, repair, selective-hold, and
commit functions.  Scenario construction lives in :mod:`protocol`; no model
output is consulted while choosing maps, starts, obstacles, or goals.

The controller has two proposal modes:

``direct_goal``
    A straight one-step proposal toward each agent's assigned goal.

``map_waypoints``
    A straight one-step proposal toward the next precomputed waypoint.  The
    map informs the waypoint proposer, but neither the map nor the goal enters
    CollisionGAT.  CollisionGAT receives only moving nodes and timestamp-local
    obstacle sender nodes.

Swept geometry labels the first scored proposal offline and audits committed
motion.  It never repairs, accepts, or rejects a proposal.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from ..collision_gnn.config import (
    ACTION_SPEED_MAX,
    BEST_CHECKPOINT,
    INITIAL_ACTION_SPEED_MIN,
)
from ..collision_gnn.runtime import (
    SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
    SELECTIVE_WARNING_POLICY_MOVING_ONLY,
    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
    choose_repair_agent,
    commit_validated_mixed_action,
    load_runtime_model,
    repair_action_by_global_improvement,
    resolve_decision_threshold,
    resolve_selective_action,
    run_collision_check,
)
from ..world.agents import Agent
from ..world.audit import get_actual_collision_events
from ..world.geometry import distance, normalize, rotate
from ..world.swept_geometry import get_swept_collision_events
from .swept_runtime import (
    LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
)
from .direct_goal_protocol import (
    DETOUR_WARNING_RESOLUTION,
    STRICT_WARNING_RESOLUTION,
)


RuntimeBundle = tuple[object, Mapping[str, object], torch.device, float]


def _held_receiver_warning_propagation(warning_policy: str) -> str:
    if warning_policy == SELECTIVE_WARNING_POLICY_MOVING_ONLY:
        return "disabled"
    if warning_policy == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER:
        return "all_one_step_reachable_moving_sources"
    return "highest_attention_moving_sender"


def _selective_revalidation_provenance(warning_policy: str) -> str:
    if warning_policy == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER:
        return (
            "rescore_after_each_serial_hold_and_each_tentative_fair_"
            "readmission"
        )
    return "rescore_after_holds_and_each_tentative_fair_readmission"


def load_runtime_bundle(
    checkpoint: Path | str = BEST_CHECKPOINT,
    *,
    threshold: float | None = None,
) -> RuntimeBundle:
    """Load the frozen checkpoint once for a complete benchmark run."""

    device = torch.device("cpu")
    model, payload = load_runtime_model(Path(checkpoint), device)
    resolved = resolve_decision_threshold(dict(payload), threshold)
    return model, payload, device, resolved


def minimum_point_square_distance(
    point: np.ndarray,
    center: np.ndarray,
    half_size: float,
) -> float:
    """Euclidean distance from a point to a closed axis-aligned square."""

    delta = np.maximum(np.abs(point - center) - float(half_size), 0.0)
    return float(np.linalg.norm(delta))


def select_local_obstacle_senders(
    movers: Sequence[Agent],
    obstacles: Sequence[Agent],
    *,
    maximum_step: float,
) -> list[Agent]:
    """Return every square attainable by an active mover in one step.

    The reach calculation encloses the full-circle repair search.  Therefore,
    an obstacle omitted here cannot intersect any candidate center segment at
    the current timestamp.
    """

    active = [agent for agent in movers if agent.active]
    return [
        obstacle
        for obstacle in obstacles
        if any(
            minimum_point_square_distance(
                np.asarray(agent.position, dtype=float),
                np.asarray(obstacle.position, dtype=float),
                float(obstacle.radius),
            )
            <= float(maximum_step) + float(agent.radius) + 1.0e-12
            for agent in active
        )
    ]


def count_attainable_obstacle_message_edges(
    movers: Sequence[Agent],
    obstacles: Sequence[Agent],
    directions: Mapping[int, np.ndarray],
) -> int:
    """Count proposal-specific obstacle-to-receiver edges.

    This mirrors the swept adapter's lossless broad phase.  A square sends to
    receiver ``i`` only when its current Euclidean distance from ``i`` is no
    greater than the receiver's declared step plus disc radius.  The helper is
    diagnostic only: it does not alter the entity list or controller action.
    """

    count = 0
    for agent in movers:
        if not agent.active:
            continue
        agent_id = int(agent.agent_id)
        direction = np.asarray(directions[agent_id], dtype=float)
        declared_step = float(agent.current_speed) * float(
            np.linalg.norm(direction)
        )
        for obstacle in obstacles:
            if not obstacle.active:
                continue
            if (
                minimum_point_square_distance(
                    np.asarray(agent.position, dtype=float),
                    np.asarray(obstacle.position, dtype=float),
                    float(obstacle.radius),
                )
                <= declared_step + float(agent.radius) + 1.0e-12
            ):
                count += 1
    return count


def count_swept_aabb_obstacle_message_edges(
    movers: Sequence[Agent],
    obstacles: Sequence[Agent],
    directions: Mapping[int, np.ndarray],
) -> int:
    """Count obstacle edges retained by the runtime swept-AABB mask."""

    count = 0
    for agent in movers:
        if not agent.active:
            continue
        agent_id = int(agent.agent_id)
        declared = (
            np.asarray(agent.position, dtype=float)
            + float(agent.current_speed)
            * np.asarray(directions[agent_id], dtype=float)
        )
        low = np.minimum(agent.position, declared) - float(agent.radius)
        high = np.maximum(agent.position, declared) + float(agent.radius)
        for obstacle in obstacles:
            obstacle_low = obstacle.position - float(obstacle.radius)
            obstacle_high = obstacle.position + float(obstacle.radius)
            if bool(np.all(low <= obstacle_high) and np.all(obstacle_low <= high)):
                count += 1
    return count


def _uses_per_receiver_obstacle_edges(
    checkpoint_payload: Mapping[str, object],
) -> bool:
    """Whether the loaded runtime actually applies the per-receiver mask."""

    contract = str(checkpoint_payload.get("graph_contract_id", ""))
    adapter = str(checkpoint_payload.get("runtime_feature_adapter", ""))
    return any(
        marker in contract or marker in adapter
        for marker in (
            "per_receiver_obstacle_edges",
            "per_receiver_one_step_reachable_sender_edges",
            "per_receiver_one_step_candidate_edges",
            "relative_swept_aabb_edges",
        )
    )


def _point(value: Sequence[float]) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"expected one finite xy point, got {value!r}")
    return point


def _build_entities(
    scenario: Mapping[str, object],
) -> tuple[list[Agent], list[Agent], dict[int, np.ndarray]]:
    starts = list(scenario["starts"])  # type: ignore[arg-type]
    radii = list(scenario["agent_radii"])  # type: ignore[arg-type]
    base_speeds = list(scenario["agent_base_speeds"])  # type: ignore[arg-type]
    assigned_goals = list(scenario["assigned_goals"])  # type: ignore[arg-type]
    if not (
        len(starts)
        == len(radii)
        == len(base_speeds)
        == len(assigned_goals)
    ):
        raise ValueError("starts, radii, speeds, and assigned goals must align")

    movers = [
        Agent(
            agent_id=agent_id,
            position=_point(start),
            radius=float(radii[agent_id]),
            base_speed=float(base_speeds[agent_id]),
            current_speed=float(base_speeds[agent_id]),
            is_obstacle=False,
            active=True,
        )
        for agent_id, start in enumerate(starts)
    ]
    obstacles = [
        Agent(
            agent_id=1000 + obstacle_id,
            position=_point(record["center"]),  # type: ignore[index]
            radius=float(record["half_size"]),  # type: ignore[index]
            base_speed=0.0,
            current_speed=0.0,
            is_obstacle=True,
            active=True,
        )
        for obstacle_id, record in enumerate(  # type: ignore[arg-type]
            scenario["obstacles"]
        )
    ]
    goals = {
        agent_id: _point(goal)
        for agent_id, goal in enumerate(assigned_goals)
    }
    return movers, obstacles, goals


def _waypoint_routes(
    scenario: Mapping[str, object],
    agent_count: int,
) -> dict[int, list[np.ndarray]]:
    raw = scenario.get("planned_waypoints")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("planned_waypoints must be a mapping")
    routes: dict[int, list[np.ndarray]] = {}
    for agent_id in range(agent_count):
        values = raw.get(str(agent_id), raw.get(agent_id))
        if values is None:
            raise ValueError(f"missing waypoint route for agent {agent_id}")
        route = [_point(value) for value in values]  # type: ignore[arg-type]
        if not route:
            raise ValueError(f"empty waypoint route for agent {agent_id}")
        routes[agent_id] = route
    return routes


def _positions(movers: Sequence[Agent]) -> dict[str, list[float]]:
    return {
        str(int(agent.agent_id)): [
            float(agent.position[0]),
            float(agent.position[1]),
        ]
        for agent in movers
    }


def _serialize_event(event: Mapping[str, object], timestep: int) -> dict[str, object]:
    serialized: dict[str, object] = {"timestep": int(timestep)}
    for key, value in event.items():
        if isinstance(value, np.generic):
            serialized[str(key)] = value.item()
        elif isinstance(value, np.ndarray):
            serialized[str(key)] = value.tolist()
        else:
            serialized[str(key)] = value
    return serialized


def _targets_for_timestamp(
    movers: Sequence[Agent],
    goals: Mapping[int, np.ndarray],
    routes: Mapping[int, Sequence[np.ndarray]],
    waypoint_indices: dict[int, int],
    *,
    waypoint_tolerance: float,
) -> dict[int, np.ndarray]:
    targets: dict[int, np.ndarray] = {}
    for agent in movers:
        if not agent.active:
            continue
        agent_id = int(agent.agent_id)
        if not routes:
            targets[agent_id] = goals[agent_id]
            continue
        route = routes[agent_id]
        waypoint_index = waypoint_indices[agent_id]
        while (
            waypoint_index < len(route) - 1
            and distance(agent.position, route[waypoint_index])
            <= waypoint_tolerance
        ):
            waypoint_index += 1
        waypoint_indices[agent_id] = waypoint_index
        targets[agent_id] = np.asarray(route[waypoint_index], dtype=float)
    return targets


def _propose_actions(
    movers: Sequence[Agent],
    targets: Mapping[int, np.ndarray],
    rng: np.random.Generator,
    *,
    angle_offsets_degrees: Mapping[int, float] | None = None,
) -> dict[int, np.ndarray]:
    """Propose goal-directed steps with optional map-free detour angles."""

    angle_offsets_degrees = angle_offsets_degrees or {}
    directions: dict[int, np.ndarray] = {}
    for agent in movers:
        if not agent.active:
            continue
        target = targets[int(agent.agent_id)]
        delta = target - agent.position
        remaining = float(np.linalg.norm(delta))
        agent_id = int(agent.agent_id)
        directions[agent_id] = normalize(
            rotate(
                normalize(delta),
                float(angle_offsets_degrees.get(agent_id, 0.0)),
            )
        )
        agent.current_speed = min(
            remaining,
            float(rng.uniform(INITIAL_ACTION_SPEED_MIN, ACTION_SPEED_MAX)),
        )
    return directions


def _repair_search_options(proposal_mode: str) -> dict[str, object]:
    """Return benchmark-only route-preserving repair constraints."""

    options: dict[str, object] = {
        "cap_speed_to_target": True,
        "require_target_progress": True,
    }
    if proposal_mode == "direct_goal":
        return options
    if proposal_mode == "map_waypoints":
        return {
            **options,
            "candidate_angles": (0.0,),
            "speed_reductions_only": True,
        }
    raise ValueError(f"unsupported proposal mode: {proposal_mode}")


def _reserve_common_target_arrivals(
    active: Sequence[Agent],
    targets: Mapping[int, np.ndarray],
    directions: dict[int, np.ndarray],
    wait_ages: Mapping[int, int],
    *,
    priority_offset: int,
    atol: float = 1.0e-10,
) -> tuple[list[int], list[int]]:
    """Hold all but one simultaneous arrival at each identical target.

    This is a controller reservation, not a geometric collision check.  An
    agent contends only when its current proposal ends at its own controller
    target, and agents are grouped only when those target coordinates are
    exactly equal.  Greatest wait age wins; ties rotate deterministically by
    agent ID across timestamps.
    """

    contenders: dict[tuple[float, float], list[Agent]] = {}
    for agent in active:
        agent_id = int(agent.agent_id)
        direction = np.asarray(directions[agent_id], dtype=float)
        speed = float(agent.current_speed)
        if speed <= atol or float(np.linalg.norm(direction)) <= atol:
            continue
        target = np.asarray(targets[agent_id], dtype=float)
        endpoint = agent.position + speed * direction
        if not np.allclose(endpoint, target, atol=atol, rtol=0.0):
            continue
        key = (float(target[0]), float(target[1]))
        contenders.setdefault(key, []).append(agent)

    winner_ids: list[int] = []
    held_ids: list[int] = []
    for group in contenders.values():
        if len(group) < 2:
            continue
        greatest_wait = max(
            int(wait_ages.get(int(agent.agent_id), 0)) for agent in group
        )
        tied_ids = sorted(
            int(agent.agent_id)
            for agent in group
            if int(wait_ages.get(int(agent.agent_id), 0)) == greatest_wait
        )
        winner_id = tied_ids[int(priority_offset) % len(tied_ids)]
        winner_ids.append(winner_id)
        for agent in group:
            agent_id = int(agent.agent_id)
            if agent_id == winner_id:
                continue
            directions[agent_id] = np.zeros(2, dtype=float)
            agent.current_speed = 0.0
            held_ids.append(agent_id)

    return sorted(winner_ids), sorted(held_ids)


def _repairable_warning_ids(
    predictions: Mapping[int, int],
    reservation_held_ids: Sequence[int],
) -> list[int]:
    """Return warned agents that the repair search may modify this timestamp."""

    protected = {int(agent_id) for agent_id in reservation_held_ids}
    return sorted(
        int(agent_id)
        for agent_id, prediction in predictions.items()
        if int(prediction) == 1 and int(agent_id) not in protected
    )


def _exact_swept_proposal_labels(
    movers: Sequence[Agent],
    obstacles: Sequence[Agent],
    directions: Mapping[int, np.ndarray],
    *,
    world_size: float,
) -> tuple[dict[int, int], list[dict[str, object]]]:
    """Return per-agent exact labels for one proposed synchronous action.

    This helper is an offline observer only.  It copies the current entities,
    applies the declared action to the copy, and evaluates exact swept
    disc--disc and disc--square geometry.  Neither the labels nor the events
    are returned to the controller.
    """

    before = copy.deepcopy(list(movers))
    after = copy.deepcopy(list(movers))
    for agent in after:
        if not agent.active or agent.is_obstacle:
            continue
        agent_id = int(agent.agent_id)
        direction = np.asarray(directions[agent_id], dtype=float)
        declared = agent.position + float(agent.current_speed) * direction
        if bool(np.any(declared < 0.0) or np.any(declared > world_size)):
            raise ValueError("controller declared a proposal outside the world")
        agent.position = declared

    events = get_swept_collision_events(
        before + copy.deepcopy(list(obstacles)),
        after + copy.deepcopy(list(obstacles)),
    )
    labels = {
        int(agent.agent_id): 0
        for agent in movers
        if agent.active and not agent.is_obstacle
    }
    for event in events:
        first = int(event["a"])
        if first in labels:
            labels[first] = 1
        second = int(event["b"])
        if second in labels:
            labels[second] = 1
    return labels, events


def _observe_binary_confusion(
    confusion: dict[str, int],
    predictions: Mapping[int, int],
    labels: Mapping[int, int],
) -> None:
    """Accumulate a binary confusion matrix over aligned agent IDs."""

    if set(predictions) != set(labels):
        raise ValueError("proposal predictions and exact labels must align")
    for agent_id, label in labels.items():
        prediction = int(predictions[agent_id])
        truth = int(label)
        if prediction not in (0, 1) or truth not in (0, 1):
            raise ValueError("proposal predictions and labels must be binary")
        confusion[
            "tp" if prediction and truth
            else "fp" if prediction
            else "fn" if truth
            else "tn"
        ] += 1


def run_episode(
    scenario: Mapping[str, object],
    runtime_bundle: RuntimeBundle,
    *,
    retain_trace: bool = False,
    selective_warning_policy: str = (
        SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE
    ),
) -> dict[str, object]:
    """Run one immutable scenario with the current continuous guard."""

    model, checkpoint_payload, device, threshold = runtime_bundle
    physical_edge_broad_phase = str(
        checkpoint_payload.get(
            "runtime_physical_edge_broad_phase",
            LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
        )
    )
    world_size = float(scenario["world_size"])
    max_timesteps = int(scenario["max_timesteps"])
    max_repair_attempts = int(scenario.get("max_repair_attempts", 5))
    stall_limit = int(scenario.get("stall_limit", 32))
    goal_tolerance = float(scenario.get("goal_tolerance", 0.7))
    waypoint_tolerance = float(scenario.get("waypoint_tolerance", 1.0e-8))
    maximum_step = float(scenario.get("maximum_step", ACTION_SPEED_MAX))
    proposal_mode = str(scenario["proposal_mode"])
    warning_resolution = str(
        scenario.get(
            "warning_resolution",
            "bounded_repair_then_selective_hold_v1",
        )
    )
    strict_warning_resolution = warning_resolution in {
        STRICT_WARNING_RESOLUTION,
        DETOUR_WARNING_RESOLUTION,
    }
    next_timestamp_detour_enabled = bool(
        scenario.get("next_timestamp_detour_enabled", False)
    )
    detour_angles_degrees = tuple(
        float(value)
        for value in scenario.get("detour_angles_degrees", ())
    )
    candidate_repair_enabled = bool(
        scenario.get("candidate_repair_enabled", True)
    )
    same_timestamp_readmission = bool(
        scenario.get("same_timestamp_readmission", True)
    )
    if strict_warning_resolution and (
        proposal_mode != "direct_goal"
        or candidate_repair_enabled
        or same_timestamp_readmission
        or max_repair_attempts != 0
    ):
        raise ValueError(
            "strict DirectToGoal semantics require zero candidate repair "
            "and no same-timestamp readmission"
        )
    if (
        warning_resolution == DETOUR_WARNING_RESOLUTION
        and (
            not next_timestamp_detour_enabled
            or not detour_angles_degrees
        )
    ):
        raise ValueError(
            "next-timestamp detour semantics require a nonempty fixed "
            "angle sequence"
        )
    if (
        next_timestamp_detour_enabled
        and warning_resolution != DETOUR_WARNING_RESOLUTION
    ):
        raise ValueError(
            "next-timestamp detours require the detour warning-resolution "
            "contract"
        )
    repair_search_options = _repair_search_options(proposal_mode)
    uses_per_receiver_obstacle_edges = _uses_per_receiver_obstacle_edges(
        checkpoint_payload
    )
    sender_scope = str(scenario.get("obstacle_sender_scope", "all"))
    if sender_scope not in {"all", "one_step_reachable_closed_ball"}:
        raise ValueError(f"unsupported obstacle sender scope: {sender_scope}")

    movers, obstacles, goals = _build_entities(scenario)
    routes = _waypoint_routes(scenario, len(movers))
    waypoint_indices = {
        agent_id: min(1, len(route) - 1)
        for agent_id, route in routes.items()
    }
    rng = np.random.default_rng(int(scenario["runtime_seed"]))
    wait_ages: dict[int, int] = {}
    detour_pending: set[int] = set()
    detour_indices: dict[int, int] = {
        int(agent.agent_id): 0 for agent in movers
    }
    path_lengths = {int(agent.agent_id): 0.0 for agent in movers}
    arrival_timestamps: dict[int, int | None] = {
        int(agent.agent_id): None for agent in movers
    }
    swept_events: list[dict[str, object]] = []
    endpoint_events: list[dict[str, object]] = []
    frames: list[dict[str, object]] = []
    initial_proposal_confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

    initial_events = get_swept_collision_events(
        copy.deepcopy(movers) + obstacles,
        copy.deepcopy(movers) + obstacles,
    )
    if initial_events:
        raise ValueError(
            "frozen scenario contains an initial collision: "
            f"{initial_events[:3]}"
        )

    counters = {
        "bounded_validation_checks": 0,
        "repair_candidate_checks": 0,
        "post_repair_validation_checks": 0,
        "selective_revalidation_checks": 0,
        "post_repair_warning_steps": 0,
        "post_repair_warned_agent_actions": 0,
        "pre_repair_warning_steps": 0,
        "pre_repair_warned_agent_actions": 0,
        "partial_hold_steps": 0,
        "full_joint_holds": 0,
        "held_agent_actions": 0,
        "executed_agent_actions": 0,
        "analytical_empty_graph_accepts": 0,
        "active_agent_proposals": 0,
        "repair_invocations": 0,
        "repair_steps": 0,
        "repair_budget_exhausted_steps": 0,
        "cascade_held_agent_actions": 0,
        "direct_warning_held_agent_actions": 0,
        "readmitted_agent_actions": 0,
        "reservation_conflict_steps": 0,
        "reservation_groups": 0,
        "reservation_held_agent_actions": 0,
        "obstacle_sender_instances": 0,
        "obstacle_message_edges": 0,
        "union_local_obstacle_message_edges": 0,
        "all_obstacle_message_edge_baseline": 0,
        "committed_gat_positive_moving_actions": 0,
        "initial_gat_assessments": 0,
        "initial_gat_agent_decisions": 0,
        "initial_exact_collision_joint_proposals": 0,
        "initial_exact_positive_agent_decisions": 0,
        "initial_predicted_positive_agent_decisions": 0,
        "next_timestamp_detour_proposals": 0,
        "next_timestamp_detour_executions": 0,
        "next_timestamp_detour_warnings": 0,
    }
    maximum_local_senders = 0
    maximum_wait_age = 0
    consecutive_stalls = 0
    status = "maximum_timesteps"
    started = time.perf_counter()
    timestamps = 0

    for timestep in range(max_timesteps):
        for agent in movers:
            if (
                agent.active
                and distance(agent.position, goals[int(agent.agent_id)])
                <= goal_tolerance
            ):
                agent.active = False
                arrival_timestamps[int(agent.agent_id)] = timestep
        active = [agent for agent in movers if agent.active]
        if not active:
            status = "complete"
            break

        counters["active_agent_proposals"] += len(active)

        timestamps = timestep + 1
        before_positions = {
            int(agent.agent_id): agent.position.copy() for agent in movers
        }
        before_movers = copy.deepcopy(movers)
        if sender_scope == "all":
            local_senders = list(obstacles)
        else:
            local_senders = select_local_obstacle_senders(
                movers,
                obstacles,
                maximum_step=maximum_step,
            )
        entities = movers + local_senders
        maximum_local_senders = max(maximum_local_senders, len(local_senders))
        union_local_obstacle_edges = len(local_senders) * len(active)
        counters["obstacle_sender_instances"] += len(local_senders)
        counters["union_local_obstacle_message_edges"] += (
            union_local_obstacle_edges
        )
        counters["all_obstacle_message_edge_baseline"] += (
            len(obstacles) * len(active)
        )

        targets = _targets_for_timestamp(
            movers,
            goals,
            routes,
            waypoint_indices,
            waypoint_tolerance=waypoint_tolerance,
        )
        detour_pending_before = sorted(
            int(agent.agent_id)
            for agent in active
            if int(agent.agent_id) in detour_pending
        )
        proposal_angle_offsets: dict[int, float] = {}
        if next_timestamp_detour_enabled:
            for agent_id in detour_pending_before:
                angle_index = detour_indices[agent_id] % len(
                    detour_angles_degrees
                )
                angle = detour_angles_degrees[angle_index]
                proposal_angle_offsets[agent_id] = (
                    angle if agent_id % 2 == 0 else -angle
                )
        counters["next_timestamp_detour_proposals"] += len(
            proposal_angle_offsets
        )
        directions = _propose_actions(
            movers,
            targets,
            rng,
            angle_offsets_degrees=proposal_angle_offsets,
        )
        reservation_winner_ids, reservation_held_ids = (
            _reserve_common_target_arrivals(
                active,
                targets,
                directions,
                wait_ages,
                priority_offset=timestep,
            )
        )
        if reservation_held_ids:
            counters["reservation_conflict_steps"] += 1
            counters["reservation_groups"] += len(reservation_winner_ids)
            counters["reservation_held_agent_actions"] += len(
                reservation_held_ids
            )
        if physical_edge_broad_phase == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE:
            attainable_obstacle_edges = count_swept_aabb_obstacle_message_edges(
                active,
                local_senders,
                directions,
            )
        else:
            attainable_obstacle_edges = count_attainable_obstacle_message_edges(
                active,
                local_senders,
                directions,
            )
        obstacle_edges = (
            attainable_obstacle_edges
            if uses_per_receiver_obstacle_edges
            else union_local_obstacle_edges
        )
        counters["obstacle_message_edges"] += obstacle_edges
        repair_counts: dict[int, int] = {}
        repair_targets: list[int] = []
        pre_repair_warned: list[int] = []
        initial_gat_probabilities: dict[int, float] = {}
        initial_gat_predictions: dict[int, int] = {}
        exact_proposal_labels, exact_proposal_events = (
            _exact_swept_proposal_labels(
                active,
                local_senders,
                directions,
                world_size=world_size,
            )
        )
        initial_proposed_positions = {
            int(agent.agent_id): (
                agent.position
                + float(agent.current_speed)
                * np.asarray(directions[int(agent.agent_id)], dtype=float)
            )
            for agent in active
        }

        def record_initial_assessment(
            scored_probabilities: Mapping[int, float],
            scored_predictions: Mapping[int, int],
        ) -> None:
            initial_gat_probabilities.update(
                {
                    int(agent_id): float(value)
                    for agent_id, value in scored_probabilities.items()
                }
            )
            initial_gat_predictions.update(
                {
                    int(agent_id): int(value)
                    for agent_id, value in scored_predictions.items()
                }
            )
            _observe_binary_confusion(
                initial_proposal_confusion,
                initial_gat_predictions,
                exact_proposal_labels,
            )
            counters["initial_gat_assessments"] += 1
            counters["initial_gat_agent_decisions"] += len(
                exact_proposal_labels
            )
            counters["initial_exact_collision_joint_proposals"] += int(
                bool(exact_proposal_events)
            )
            counters["initial_exact_positive_agent_decisions"] += sum(
                exact_proposal_labels.values()
            )
            counters["initial_predicted_positive_agent_decisions"] += sum(
                initial_gat_predictions.values()
            )

        analytical_safe = len(active) == 1 and not local_senders
        if analytical_safe:
            if exact_proposal_events:
                raise AssertionError(
                    "analytical empty-graph action has an exact collision"
                )
            only_id = int(active[0].agent_id)
            probabilities = {only_id: 0.0}
            predictions = {only_id: 0}
            attention: dict[tuple[int, int], float] = {}
            counters["analytical_empty_graph_accepts"] += 1
        else:
            attempts_used = 0
            if strict_warning_resolution:
                attempts_used = 1
                counters["bounded_validation_checks"] += 1
                probabilities, predictions, attention, _ = run_collision_check(
                    model,
                    entities,
                    directions,
                    device,
                    threshold,
                )
                warned = sorted(
                    int(agent_id)
                    for agent_id, prediction in predictions.items()
                    if int(prediction) == 1
                )
                record_initial_assessment(probabilities, predictions)
                pre_repair_warned = list(warned)
                if pre_repair_warned:
                    counters["pre_repair_warning_steps"] += 1
                    counters["pre_repair_warned_agent_actions"] += len(
                        pre_repair_warned
                    )
            else:
                for _ in range(max_repair_attempts):
                    attempts_used += 1
                    counters["bounded_validation_checks"] += 1
                    probabilities, predictions, attention, _ = (
                        run_collision_check(
                            model,
                            entities,
                            directions,
                            device,
                            threshold,
                        )
                    )
                    if attempts_used == 1:
                        record_initial_assessment(probabilities, predictions)
                    warned = sorted(
                        int(agent_id)
                        for agent_id, prediction in predictions.items()
                        if int(prediction) == 1
                    )
                    unsafe = _repairable_warning_ids(
                        predictions,
                        reservation_held_ids,
                    )
                    if attempts_used == 1:
                        pre_repair_warned = list(warned)
                        if pre_repair_warned:
                            counters["pre_repair_warning_steps"] += 1
                            counters["pre_repair_warned_agent_actions"] += len(
                                pre_repair_warned
                            )
                    if not unsafe:
                        break
                    repair_agent_id = choose_repair_agent(
                        unsafe,
                        attention,
                        probabilities,
                        entities,
                        repair_counts=repair_counts,
                        wait_ages=wait_ages,
                        priority_offset=timestep,
                    )
                    if repair_agent_id is None:
                        break
                    repair_targets.append(int(repair_agent_id))
                    counters["repair_invocations"] += 1
                    repair_counts[repair_agent_id] = (
                        repair_counts.get(repair_agent_id, 0) + 1
                    )
                    became_safe, _, _, candidate_checks = (
                        repair_action_by_global_improvement(
                            model,
                            entities,
                            targets[int(repair_agent_id)],
                            directions,
                            int(repair_agent_id),
                            device,
                            threshold,
                            initial_probabilities=probabilities,
                            initial_predictions=predictions,
                            **repair_search_options,
                        )
                    )
                    counters["repair_candidate_checks"] += int(
                        candidate_checks
                    )
                    if became_safe:
                        break

                counters["post_repair_validation_checks"] += 1
                probabilities, predictions, attention, _ = (
                    run_collision_check(
                        model,
                        entities,
                        directions,
                        device,
                        threshold,
                    )
                )
            if repair_targets:
                counters["repair_steps"] += 1
            if (
                not strict_warning_resolution
                and
                attempts_used >= max_repair_attempts
                and any(int(value) == 1 for value in predictions.values())
            ):
                counters["repair_budget_exhausted_steps"] += 1

        initial_warned = sorted(
            int(agent_id)
            for agent_id, prediction in predictions.items()
            if int(prediction) == 1
        )
        if initial_warned:
            counters["post_repair_warning_steps"] += 1
            counters["post_repair_warned_agent_actions"] += len(initial_warned)

        if analytical_safe:
            final_probabilities = probabilities
            final_predictions = predictions
            final_attention = attention
            held_ids: list[int] = []
            resolution_held_ids: list[int] = []
            cascade_held_ids: list[int] = []
            direct_warning_held_ids: list[int] = []
            readmitted_ids: list[int] = []
        else:
            decision = resolve_selective_action(
                model,
                entities,
                directions,
                device,
                threshold,
                initial_probabilities=probabilities,
                initial_predictions=predictions,
                initial_attention=attention,
                wait_ages=wait_ages,
                admission_offset=timestep,
                world_size=world_size,
                warning_policy=selective_warning_policy,
                sticky_warnings=strict_warning_resolution,
                allow_readmission=same_timestamp_readmission,
            )
            if decision.warning_policy != selective_warning_policy:
                raise AssertionError("selective resolver changed warning policy")
            counters["selective_revalidation_checks"] += int(
                decision.selection_checks
            )
            final_probabilities = decision.final_probabilities
            final_predictions = decision.final_predictions
            final_attention = decision.final_attention
            held_ids = list(decision.final_held_ids)
            resolution_held_ids = list(decision.cascade_held_ids)
            if (
                selective_warning_policy
                == SELECTIVE_WARNING_POLICY_MOVING_ONLY
            ):
                direct_warning_held_ids = list(resolution_held_ids)
                cascade_held_ids = []
            else:
                direct_warning_held_ids = []
                cascade_held_ids = list(resolution_held_ids)
            readmitted_ids = list(decision.readmitted_ids)
            if strict_warning_resolution:
                ever_warned = set(decision.cascade_held_ids)
                if decision.readmitted_ids:
                    raise AssertionError(
                        "strict warning resolution readmitted a held action"
                    )
                if ever_warned - set(decision.final_held_ids):
                    raise AssertionError(
                        "strict warning resolution released an action warned "
                        "during the current timestamp"
                    )
            counters["cascade_held_agent_actions"] += len(
                set(cascade_held_ids)
            )
            counters["direct_warning_held_agent_actions"] += len(
                set(direct_warning_held_ids)
            )
            counters["readmitted_agent_actions"] += len(readmitted_ids)

        movers_by_id = {
            int(agent.agent_id): agent for agent in movers if agent.active
        }
        reactivated_reservations = [
            agent_id
            for agent_id in reservation_held_ids
            if float(movers_by_id[agent_id].current_speed) > 1.0e-12
            or float(np.linalg.norm(directions[agent_id])) > 1.0e-12
        ]
        if reactivated_reservations:
            raise AssertionError(
                "repair reactivated capacity-reserved agents: "
                f"{reactivated_reservations}"
            )
        held_ids = sorted(set(held_ids) | set(reservation_held_ids))

        moved_ids = commit_validated_mixed_action(
            entities,
            directions,
            final_predictions,
            attention=final_attention,
            world_size=world_size,
            warning_policy=selective_warning_policy,
        )
        warned_commits = [
            agent_id
            for agent_id in moved_ids
            if int(final_predictions.get(agent_id, 1)) != 0
        ]
        counters["committed_gat_positive_moving_actions"] += len(
            warned_commits
        )
        if warned_commits:
            raise AssertionError(
                "selective guard committed GAT-positive movers: "
                f"{warned_commits}"
            )

        if next_timestamp_detour_enabled:
            warning_held = set(int(value) for value in resolution_held_ids)
            detour_proposed = set(proposal_angle_offsets)
            counters["next_timestamp_detour_warnings"] += len(
                warning_held & detour_proposed
            )
            counters["next_timestamp_detour_executions"] += len(
                set(moved_ids) & detour_proposed
            )
            for agent in active:
                agent_id = int(agent.agent_id)
                if agent_id in warning_held:
                    detour_pending.add(agent_id)
                    if agent_id in detour_proposed:
                        detour_indices[agent_id] = (
                            detour_indices[agent_id] + 1
                        ) % len(detour_angles_degrees)
                    continue
                if agent_id in detour_proposed:
                    if agent_id in moved_ids:
                        detour_pending.discard(agent_id)
                    else:
                        detour_pending.add(agent_id)
                        detour_indices[agent_id] = (
                            detour_indices[agent_id] + 1
                        ) % len(detour_angles_degrees)
                    continue
                if agent_id in moved_ids:
                    detour_pending.discard(agent_id)

        if held_ids:
            counters["held_agent_actions"] += len(held_ids)
            if moved_ids:
                counters["partial_hold_steps"] += 1
            else:
                counters["full_joint_holds"] += 1
        counters["executed_agent_actions"] += len(moved_ids)
        for agent in active:
            agent_id = int(agent.agent_id)
            wait_ages[agent_id] = (
                wait_ages.get(agent_id, 0) + 1
                if agent_id in held_ids
                else 0
            )
            maximum_wait_age = max(maximum_wait_age, wait_ages[agent_id])
            path_lengths[agent_id] += float(
                np.linalg.norm(agent.position - before_positions[agent_id])
            )

        after_movers = copy.deepcopy(movers)
        # ``local_senders`` is a lossless broad phase for this complete
        # timestep: it was selected before motion with a reach of
        # ``maximum_step + radius``.  A square outside that set cannot meet
        # any active disc segment or its endpoint, so auditing only these
        # squares gives exactly the same collision verdict while avoiding an
        # all-map scan on dense 50x50 worlds.
        step_events = get_swept_collision_events(
            before_movers + local_senders,
            after_movers + local_senders,
        )
        serialized_events = [
            _serialize_event(event, timestep) for event in step_events
        ]
        swept_events.extend(serialized_events)
        raw_endpoint_events = get_actual_collision_events(
            movers + local_senders
        )
        serialized_endpoint_events = [
            _serialize_event(event, timestep) for event in raw_endpoint_events
        ]
        endpoint_events.extend(serialized_endpoint_events)

        arrived_ids: list[int] = []
        for agent in active:
            agent_id = int(agent.agent_id)
            if distance(agent.position, goals[agent_id]) <= goal_tolerance:
                agent.active = False
                arrival_timestamps[agent_id] = timestep + 1
                arrived_ids.append(agent_id)

        if retain_trace:
            frames.append(
                {
                    "timestep": timestep,
                    "positions_before": {
                        str(agent_id): point.tolist()
                        for agent_id, point in before_positions.items()
                    },
                    "positions_after": _positions(movers),
                    "active_before": [int(agent.agent_id) for agent in active],
                    "local_obstacle_sender_count": len(local_senders),
                    "obstacle_message_edges": obstacle_edges,
                    "union_local_obstacle_message_edges": (
                        union_local_obstacle_edges
                    ),
                    "controller_targets": {
                        str(agent_id): target.tolist()
                        for agent_id, target in targets.items()
                    },
                    "detour_pending_before": detour_pending_before,
                    "proposal_angle_offsets_degrees": {
                        str(key): float(value)
                        for key, value in proposal_angle_offsets.items()
                    },
                    "reservation_winner_ids": reservation_winner_ids,
                    "reservation_held_ids": reservation_held_ids,
                    "repair_targets": repair_targets,
                    "pre_repair_warned_ids": pre_repair_warned,
                    "post_repair_warned_ids": initial_warned,
                    "selective_resolution_held_ids": resolution_held_ids,
                    "direct_warning_held_ids": direct_warning_held_ids,
                    "cascade_held_ids": cascade_held_ids,
                    "readmitted_ids": readmitted_ids,
                    "held_ids": held_ids,
                    "moved_ids": moved_ids,
                    "arrived_ids": arrived_ids,
                    "executed_probabilities": {
                        str(key): float(value)
                        for key, value in final_probabilities.items()
                    },
                    "executed_predictions": {
                        str(key): int(value)
                        for key, value in final_predictions.items()
                    },
                    "initial_gat_probabilities": {
                        str(key): float(value)
                        for key, value in initial_gat_probabilities.items()
                    },
                    "initial_gat_predictions": {
                        str(key): int(value)
                        for key, value in initial_gat_predictions.items()
                    },
                    "initial_proposed_positions": {
                        str(key): value.tolist()
                        for key, value in initial_proposed_positions.items()
                    },
                    "initial_exact_swept_labels": {
                        str(key): int(value)
                        for key, value in exact_proposal_labels.items()
                    },
                    "initial_exact_swept_events": [
                        _serialize_event(event, timestep)
                        for event in exact_proposal_events
                    ],
                    "swept_audit_events": serialized_events,
                    "endpoint_audit_events": serialized_endpoint_events,
                }
            )

        if step_events:
            status = "safety_violation"
            break
        if not any(agent.active for agent in movers):
            status = "complete"
            break
        if moved_ids or arrived_ids:
            consecutive_stalls = 0
        else:
            consecutive_stalls += 1
        if consecutive_stalls >= stall_limit:
            status = "stalled"
            break

    elapsed = time.perf_counter() - started
    agents_arrived = sum(not agent.active for agent in movers)
    completed = agents_arrived == len(movers)
    agent_agent_events = sum(
        event["type"] == "swept_agent_agent" for event in swept_events
    )
    agent_obstacle_events = sum(
        event["type"] == "swept_agent_square_obstacle"
        for event in swept_events
    )
    endpoint_agent_agent_events = sum(
        event["type"] == "agent_agent" for event in endpoint_events
    )
    endpoint_agent_obstacle_events = sum(
        event["type"] == "agent_square_obstacle"
        for event in endpoint_events
    )
    counters["gat_forward_passes"] = (
        counters["bounded_validation_checks"]
        + counters["repair_candidate_checks"]
        + counters["selective_revalidation_checks"]
        + counters["post_repair_validation_checks"]
    )
    for key, value in initial_proposal_confusion.items():
        counters[f"initial_proposal_{key}"] = int(value)
    baseline_edges = counters["all_obstacle_message_edge_baseline"]
    union_local_edges = counters["union_local_obstacle_message_edges"]
    sender_edge_reduction = (
        1.0 - counters["obstacle_message_edges"] / baseline_edges
        if baseline_edges
        else 0.0
    )
    receiver_edge_reduction = (
        1.0 - counters["obstacle_message_edges"] / union_local_edges
        if union_local_edges
        else 0.0
    )
    union_edge_reduction = (
        1.0 - union_local_edges / baseline_edges
        if baseline_edges
        else 0.0
    )
    result: dict[str, object] = {
        "schema_version": "continuous_guard_episode_result_v1",
        "episode_id": str(scenario["episode_id"]),
        "suite": str(scenario["suite"]),
        "scenario_sha256": str(scenario["scenario_sha256"]),
        "model": {
            "model_type": checkpoint_payload.get("model_type"),
            "graph_contract_id": checkpoint_payload.get("graph_contract_id"),
            "decision_threshold": float(threshold),
            "runtime_inference_mode": checkpoint_payload.get(
                "runtime_inference_mode", "single_full_view"
            ),
            "typed_view_thresholds": checkpoint_payload.get(
                "typed_view_thresholds"
            ),
            "typed_fusion": checkpoint_payload.get("typed_fusion"),
            "input_features": 7,
            "attention_heads": 4,
            "runtime_physical_edge_broad_phase": physical_edge_broad_phase,
        },
        "controller": {
            "proposal_mode": proposal_mode,
            "maximum_repair_attempts": max_repair_attempts,
            "warning_resolution": warning_resolution,
            "candidate_repair_enabled": candidate_repair_enabled,
            "same_timestamp_readmission": same_timestamp_readmission,
            "next_timestamp_detour_enabled": (
                next_timestamp_detour_enabled
            ),
            "detour_angles_degrees": list(detour_angles_degrees),
            "detour_side_policy": (
                "mirror_fixed_angle_sequence_by_agent_id"
                if next_timestamp_detour_enabled
                else "disabled"
            ),
            "detour_retry_policy": (
                "one_fresh_gat_scored_heading_per_timestamp"
                if next_timestamp_detour_enabled
                else "disabled"
            ),
            "unresolved_risk_policy": (
                "sticky_hold_with_revalidation"
                if strict_warning_resolution
                else "selective_hold_with_revalidation"
            ),
            "selective_warning_policy": selective_warning_policy,
            "held_receiver_warning_propagation": (
                _held_receiver_warning_propagation(
                    selective_warning_policy
                )
            ),
            "selective_hold_counter_semantics": {
                "direct_warning_held_agent_actions": (
                    "unique moving proposals held after direct GAT warnings"
                ),
                "cascade_held_agent_actions": (
                    "unique movers held by a held-receiver-propagating "
                    "resolver, including direct and policy-propagated "
                    "warnings; zero when propagation is disabled"
                ),
            },
            "selective_revalidation_policy": (
                "rescore_after_each_sticky_hold_no_readmission"
                if strict_warning_resolution
                else _selective_revalidation_provenance(
                    selective_warning_policy
                )
            ),
            "commit_policy": "refuse_every_gat_positive_moving_proposal",
            "repair_speed_cap": (
                "remaining_controller_target_distance"
                if candidate_repair_enabled
                else "disabled"
            ),
            "repair_progress_policy": (
                "strictly_decrease_target_distance"
                if candidate_repair_enabled
                else "disabled"
            ),
            "common_target_reservation": (
                "capacity_one_wait_age_then_rotating_id"
            ),
            "waypoint_repair_policy": (
                "straight_speed_reductions_only"
                if candidate_repair_enabled
                and proposal_mode == "map_waypoints"
                else "disabled"
                if not candidate_repair_enabled
                else "not_applicable"
            ),
            "obstacle_sender_scope": sender_scope,
            "obstacle_edge_scope": (
                "per_receiver_expanded_swept_aabb"
                if physical_edge_broad_phase
                == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                else "per_receiver_proposal_attainable"
                if uses_per_receiver_obstacle_edges
                else "union_local_all_receivers"
            ),
            "swept_geometry_role": (
                "offline_first_proposal_classification_and_post_commit_"
                "safety_audit_only"
            ),
            "audit_obstacle_scope": (
                "lossless_one_step_reachable_closed_ball"
            ),
            "goals_enter_gat": False,
            "global_map_enters_gat": False,
        },
        "summary": {
            "status": status,
            "completed": completed,
            "safe": len(swept_events) == 0,
            "completed_and_safe": completed and len(swept_events) == 0,
            "timestamps": timestamps,
            "agents_total": len(movers),
            "agents_arrived": agents_arrived,
            "goal_location_count": len(scenario["goals"]),  # type: ignore[arg-type]
            "remaining_agents": len(movers) - agents_arrived,
            "consecutive_stalls_at_end": consecutive_stalls,
            "swept_collision_events": len(swept_events),
            "swept_agent_agent_events": agent_agent_events,
            "swept_agent_obstacle_events": agent_obstacle_events,
            "endpoint_collision_events": len(endpoint_events),
            "endpoint_agent_agent_events": endpoint_agent_agent_events,
            "endpoint_agent_obstacle_events": endpoint_agent_obstacle_events,
            "swept_only_collision_episode": bool(
                swept_events and not endpoint_events
            ),
            "maximum_local_obstacle_senders": maximum_local_senders,
            "maximum_wait_age": maximum_wait_age,
            "obstacle_message_edge_reduction": sender_edge_reduction,
            "obstacle_sender_edge_reduction": sender_edge_reduction,
            "obstacle_message_edge_reduction_from_union_local": (
                receiver_edge_reduction
            ),
            "union_local_obstacle_edge_reduction": union_edge_reduction,
            "wall_seconds": elapsed,
            **counters,
        },
        "arrival_timestamps": {
            str(key): value for key, value in arrival_timestamps.items()
        },
        "path_lengths": {
            str(key): float(value) for key, value in path_lengths.items()
        },
        "swept_audit_events": swept_events,
        "endpoint_audit_events": endpoint_events,
        "offline_proposal_audit": {
            "contract": {
                "assessment": (
                    "first GAT-scored joint proposal at each timestamp, "
                    "after deterministic common-target reservation and "
                    "before learned repair"
                ),
                "exact_geometry_influenced_control": False,
                "analytical_empty_graph_actions_excluded": True,
                "unit": "active-agent decision",
            },
            "confusion": dict(initial_proposal_confusion),
        },
    }
    if retain_trace:
        result["frames"] = frames
    return result


__all__ = [
    "RuntimeBundle",
    "count_attainable_obstacle_message_edges",
    "count_swept_aabb_obstacle_message_edges",
    "load_runtime_bundle",
    "minimum_point_square_distance",
    "run_episode",
    "select_local_obstacle_senders",
]
