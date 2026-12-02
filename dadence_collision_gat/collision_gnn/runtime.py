from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .checkpoint import (
    build_multihead_from_legacy_checkpoint,
    load_multihead_checkpoint,
)
from .config import (
    ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    ROTATION_ANGLES,
    SPEED_SCALES,
    THRESHOLD,
    WORLD_SIZE,
)
from .graph import build_runtime_graph
from ..world.agents import get_moving_agents, initialize_world_entities
from ..world.audit import get_actual_collision_events
from ..world.geometry import clip_to_world, distance, normalize, rotate


NUM_AGENTS = 10
MAX_TIMESTEPS = 180
GOAL_RADIUS = 0.7
MAX_REPAIR_ATTEMPTS = 5
AGENT_RADIUS_MIN = 0.15
AGENT_RADIUS_MAX = 0.35
OBSTACLE_HALF_SIZE = 0.75
OBSTACLE_POSITIONS = (
    (8.0, 8.0),
    (12.0, 12.0),
    (16.0, 16.0),
    (10.0, 15.0),
    (15.0, 10.0),
)

# Controller-only search set. Training augmentation remains unchanged.
RUNTIME_ROTATION_ANGLES = (
    0,
    15,
    -15,
    30,
    -30,
    45,
    -45,
    60,
    -60,
    75,
    -75,
    90,
    -90,
    105,
    -105,
    120,
    -120,
    135,
    -135,
    150,
    -150,
    165,
    -165,
    180,
)


SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE = (
    "moving_plus_attended_held_receiver"
)
SELECTIVE_WARNING_POLICY_MOVING_ONLY = "moving_proposals_only"
SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER = (
    "moving_plus_reachable_held_receiver"
)
_SELECTIVE_WARNING_POLICIES = frozenset(
    (
        SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
        SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
    )
)

_SELECTIVE_REACH_EPS = 1.0e-12


@dataclass
class SelectiveActionDecision:
    """Auditable result of resolving one mixed move/wait joint action."""

    initial_warned_ids: List[int]
    cascade_held_ids: List[int]
    readmitted_ids: List[int]
    final_held_ids: List[int]
    final_moving_ids: List[int]
    final_probabilities: Dict[int, float]
    final_predictions: Dict[int, int]
    final_attention: Dict[Tuple[int, int], float]
    selection_checks: int
    full_joint_hold: bool
    warning_policy: str


def resolve_decision_threshold(
    payload: Dict[str, object],
    override: Optional[float] = None,
) -> float:
    """Resolve one runtime threshold, honoring calibrated checkpoint metadata."""

    value = (
        override
        if override is not None
        else payload.get("decision_threshold", payload.get("threshold", THRESHOLD))
    )
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Decision threshold must be within [0, 1], got {value!r}")
    return threshold


def load_runtime_model(
    checkpoint: Path,
    device: torch.device,
    legacy_heads: int = 4,
):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("model_type"):
        return load_multihead_checkpoint(checkpoint, device)
    model, payload = build_multihead_from_legacy_checkpoint(
        checkpoint,
        device,
        num_heads=legacy_heads,
    )
    model.eval()
    return model, payload


@torch.no_grad()
def run_collision_check(
    model,
    agents: Sequence[object],
    directions: Dict[int, np.ndarray],
    device: torch.device,
    threshold: float,
):
    if not get_moving_agents(agents):
        return {}, {}, {}, {}

    graph, active_ids, moving_indices = build_runtime_graph(
        agents,
        directions,
        device,
    )
    logits, head_attention = model(
        graph.x,
        graph.edge_index,
        return_attention=True,
    )
    probabilities_tensor = torch.sigmoid(logits)
    probabilities = {
        active_ids[index]: float(probabilities_tensor[index].item())
        for index in moving_indices
    }
    predictions = {
        agent_id: int(probability >= threshold)
        for agent_id, probability in probabilities.items()
    }

    mean_attention = head_attention.mean(dim=1)
    attention = {}
    attention_heads = {}
    if graph.edge_index.numel() > 0:
        for edge_idx in range(graph.edge_index.size(1)):
            source = active_ids[int(graph.edge_index[0, edge_idx])]
            target = active_ids[int(graph.edge_index[1, edge_idx])]
            attention[(source, target)] = float(mean_attention[edge_idx].item())
            attention_heads[(source, target)] = [
                float(value)
                for value in head_attention[edge_idx].detach().cpu().tolist()
            ]
    return probabilities, predictions, attention, attention_heads


def propose_goal_actions(agents, goal, rng):
    directions = {}
    for agent in agents:
        if not agent.active:
            continue
        if agent.is_obstacle:
            directions[agent.agent_id] = np.zeros(2, dtype=float)
            agent.current_speed = 0.0
        else:
            directions[agent.agent_id] = normalize(goal - agent.position)
            agent.current_speed = float(
                rng.uniform(INITIAL_ACTION_SPEED_MIN, ACTION_SPEED_MAX)
            )
    return directions


def most_suspicious_pair(unsafe_agents, attention):
    best_pair = None
    best_attention = -1.0
    for pair, value in attention.items():
        if pair[1] not in unsafe_agents:
            continue
        if value > best_attention:
            best_attention = value
            best_pair = pair
    return best_pair


def choose_repair_agent(
    unsafe_agents,
    attention,
    probabilities,
    agents,
    repair_counts=None,
    wait_ages=None,
    priority_offset=0,
):
    by_id = {agent.agent_id: agent for agent in agents}
    moving = [
        agent_id
        for agent_id in unsafe_agents
        if agent_id in by_id and not by_id[agent_id].is_obstacle
    ]
    if moving:
        if repair_counts is not None:
            wait_ages = wait_ages or {}
            ordered_ids = sorted(moving)
            if ordered_ids:
                offset = int(priority_offset) % len(ordered_ids)
                ordered_ids = ordered_ids[offset:] + ordered_ids[:offset]
            cyclic_rank = {
                agent_id: rank for rank, agent_id in enumerate(ordered_ids)
            }
            return min(
                moving,
                key=lambda agent_id: (
                    int(repair_counts.get(agent_id, 0)),
                    -int(wait_ages.get(agent_id, 0)),
                    -float(probabilities.get(agent_id, 1.0)),
                    cyclic_rank[agent_id],
                ),
            )
        return max(moving, key=lambda agent_id: probabilities[agent_id])
    pair = most_suspicious_pair(unsafe_agents, attention)
    if pair is None:
        return None
    for agent_id in pair:
        if agent_id in by_id and not by_id[agent_id].is_obstacle:
            return agent_id
    return None


def repair_action_by_best_improvement(
    model,
    agents,
    goal,
    directions,
    repair_agent_id,
    device,
    threshold,
):
    agent = next(item for item in agents if item.agent_id == repair_agent_id)
    original_direction = directions[repair_agent_id].copy()
    original_speed = agent.current_speed
    goal_direction = normalize(goal - agent.position)
    probabilities, _, _, _ = run_collision_check(
        model, agents, directions, device, threshold
    )
    original_probability = probabilities.get(repair_agent_id, 1.0)
    best_direction = original_direction.copy()
    best_speed = original_speed
    best_probability = original_probability

    for speed_scale in SPEED_SCALES:
        candidate_speed = agent.base_speed * speed_scale
        agent.current_speed = candidate_speed
        for angle in ROTATION_ANGLES:
            if angle == 0:
                continue
            candidate_direction = normalize(rotate(goal_direction, angle))
            if float(np.dot(candidate_direction, goal_direction)) <= 0.0:
                continue
            directions[repair_agent_id] = candidate_direction
            candidate_probabilities, candidate_predictions, _, _ = run_collision_check(
                model, agents, directions, device, threshold
            )
            candidate_probability = candidate_probabilities.get(repair_agent_id, 1.0)
            if candidate_probability < best_probability:
                best_probability = candidate_probability
                best_direction = candidate_direction.copy()
                best_speed = candidate_speed
            if candidate_predictions.get(repair_agent_id, 0) == 0:
                directions[repair_agent_id] = candidate_direction
                agent.current_speed = candidate_speed
                return True, candidate_probability

    directions[repair_agent_id] = best_direction
    agent.current_speed = best_speed
    return False, best_probability


def _joint_risk_score(probabilities, predictions, mover_ids, threshold):
    unsafe = [
        agent_id
        for agent_id in mover_ids
        if predictions.get(agent_id) != 0
    ]
    values = [float(probabilities.get(agent_id, 1.0)) for agent_id in mover_ids]
    return (
        len(unsafe),
        max(values, default=0.0),
        sum(max(0.0, value - threshold) for value in values),
    )


def repair_action_by_global_improvement(
    model,
    agents,
    goal,
    directions,
    repair_agent_id,
    device,
    threshold,
    initial_probabilities=None,
    initial_predictions=None,
    candidate_angles=None,
    cap_speed_to_target=False,
    require_target_progress=False,
    speed_reductions_only=False,
):
    """Score repair candidates on the joint graph.

    The optional constraints are deliberately disabled by default so existing
    controller callers retain the historical full-circle search.  A waypoint
    controller can opt into target-distance speed capping, strict progress,
    and straight speed reductions without exposing its route or map to the
    collision model.
    """

    moving_agents = get_moving_agents(agents)
    mover_ids = [int(agent.agent_id) for agent in moving_agents]
    agent = next(item for item in moving_agents if item.agent_id == repair_agent_id)
    original_direction = directions[repair_agent_id].copy()
    original_speed = float(agent.current_speed)
    target_delta = np.asarray(goal, dtype=float) - agent.position
    target_distance = float(np.linalg.norm(target_delta))
    goal_direction = normalize(target_delta)
    search_angles = (
        RUNTIME_ROTATION_ANGLES
        if candidate_angles is None
        else tuple(float(angle) for angle in candidate_angles)
    )
    if initial_probabilities is None or initial_predictions is None:
        initial_probabilities, initial_predictions, _, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
    best_direction = original_direction.copy()
    best_speed = original_speed
    best_probabilities = dict(initial_probabilities)
    best_predictions = dict(initial_predictions)
    best_score = _joint_risk_score(
        best_probabilities,
        best_predictions,
        mover_ids,
        threshold,
    )
    candidate_checks = 0

    seen_candidates = set()
    for speed_scale in SPEED_SCALES:
        candidate_speed = float(agent.base_speed * speed_scale)
        if speed_reductions_only:
            candidate_speed = min(candidate_speed, original_speed)
        if cap_speed_to_target:
            candidate_speed = min(candidate_speed, target_distance)
        for angle in search_angles:
            candidate_direction = normalize(rotate(goal_direction, angle))
            candidate_key = (
                round(candidate_speed, 12),
                round(float(candidate_direction[0]), 12),
                round(float(candidate_direction[1]), 12),
            )
            if candidate_key in seen_candidates:
                continue
            seen_candidates.add(candidate_key)
            if (
                np.allclose(candidate_direction, original_direction, atol=1e-12)
                and math.isclose(candidate_speed, original_speed, abs_tol=1e-12)
            ):
                continue
            if require_target_progress:
                candidate_endpoint = (
                    agent.position + candidate_speed * candidate_direction
                )
                candidate_distance = float(
                    np.linalg.norm(np.asarray(goal, dtype=float) - candidate_endpoint)
                )
                if candidate_distance >= target_distance - 1.0e-12:
                    continue
            directions[repair_agent_id] = candidate_direction
            agent.current_speed = candidate_speed
            probabilities, predictions, _, _ = run_collision_check(
                model, agents, directions, device, threshold
            )
            candidate_checks += 1
            score = _joint_risk_score(
                probabilities,
                predictions,
                mover_ids,
                threshold,
            )
            if score < best_score:
                best_score = score
                best_direction = candidate_direction.copy()
                best_speed = candidate_speed
                best_probabilities = dict(probabilities)
                best_predictions = dict(predictions)
            if score[0] == 0:
                directions[repair_agent_id] = candidate_direction
                agent.current_speed = candidate_speed
                return True, probabilities, predictions, candidate_checks

    directions[repair_agent_id] = best_direction
    agent.current_speed = best_speed
    return (
        best_score[0] == 0,
        best_probabilities,
        best_predictions,
        candidate_checks,
    )


def _action_moves(
    agent,
    directions,
    atol=1e-12,
    world_size=WORLD_SIZE,
):
    if (
        float(agent.current_speed) <= atol
        or np.linalg.norm(directions[agent.agent_id]) <= atol
    ):
        return False
    endpoint = clip_to_world(
        agent.position + agent.current_speed * directions[agent.agent_id],
        world_size,
    )
    return not np.allclose(endpoint, agent.position, atol=atol, rtol=0.0)


def _set_hold(agent, directions):
    directions[agent.agent_id] = np.zeros(2, dtype=float)
    agent.current_speed = 0.0


def _moving_warning_ids(
    agents,
    directions,
    predictions,
    *,
    world_size=WORLD_SIZE,
):
    return sorted(
        int(agent.agent_id)
        for agent in get_moving_agents(agents)
        if _action_moves(agent, directions, world_size=world_size)
        and predictions.get(agent.agent_id) != 0
    )


def _moving_source_can_reach_held_receiver(
    source,
    receiver,
    directions,
    *,
    world_size=WORLD_SIZE,
    eps=_SELECTIVE_REACH_EPS,
):
    """Return whether a mover's closed one-step ball reaches a receiver.

    This is deliberately a lossless broad-phase test.  It uses the source's
    actual clipped step length and the two body radii, but does not use exact
    swept geometry in the controller.
    """

    if not _action_moves(source, directions, world_size=world_size):
        return False
    endpoint = clip_to_world(
        source.position
        + float(source.current_speed) * directions[source.agent_id],
        world_size,
    )
    step_length = float(np.linalg.norm(endpoint - source.position))
    center_distance = float(
        np.linalg.norm(source.position - receiver.position)
    )
    reach = step_length + float(source.radius) + float(receiver.radius)
    return center_distance <= reach + float(eps)


def _reachable_held_receiver_warning_ids(
    agents,
    directions,
    predictions,
    *,
    world_size=WORLD_SIZE,
):
    """Return direct warnings plus movers near warned held receivers."""

    moving_agents = get_moving_agents(agents)
    unsafe = set(
        _moving_warning_ids(
            agents,
            directions,
            predictions,
            world_size=world_size,
        )
    )
    held_receivers = [
        receiver
        for receiver in moving_agents
        if not _action_moves(receiver, directions, world_size=world_size)
        and predictions.get(receiver.agent_id) != 0
    ]
    for source in moving_agents:
        if not _action_moves(source, directions, world_size=world_size):
            continue
        if any(
            _moving_source_can_reach_held_receiver(
                source,
                receiver,
                directions,
                world_size=world_size,
            )
            for receiver in held_receivers
        ):
            unsafe.add(int(source.agent_id))
    return sorted(unsafe)


def _unsafe_action_ids(
    agents,
    directions,
    predictions,
    attention,
    *,
    world_size=WORLD_SIZE,
):
    """Return moving actions warned directly or by an attended held receiver."""

    moving_agents = get_moving_agents(agents)
    by_id = {int(agent.agent_id): agent for agent in moving_agents}
    unsafe = set(
        _moving_warning_ids(
            agents,
            directions,
            predictions,
            world_size=world_size,
        )
    )
    for receiver_id, receiver in by_id.items():
        if predictions.get(receiver_id) != 1 or _action_moves(
            receiver,
            directions,
            world_size=world_size,
        ):
            continue
        candidates = [
            (float(weight), int(source_id))
            for (source_id, target_id), weight in attention.items()
            if int(target_id) == receiver_id
            and int(source_id) in by_id
            and _action_moves(
                by_id[int(source_id)],
                directions,
                world_size=world_size,
            )
        ]
        if candidates:
            unsafe.add(max(candidates)[1])
    return sorted(unsafe)


def _selective_warning_ids(
    agents,
    directions,
    predictions,
    attention,
    *,
    warning_policy,
    world_size=WORLD_SIZE,
):
    """Return unsafe moving proposals under one explicit resolver policy.

    The historical policy propagates a warning on an already-held receiver to
    its highest-attention moving sender.  The moving-only policy considers
    only receivers whose proposals still move.  The reach-gated policy adds
    every mover whose closed one-step ball reaches a positive or missing held
    receiver.  Every policy fails closed on a missing moving prediction.
    """

    if warning_policy not in _SELECTIVE_WARNING_POLICIES:
        raise ValueError(
            "unsupported selective warning policy: "
            f"{warning_policy!r}"
        )
    if warning_policy == SELECTIVE_WARNING_POLICY_MOVING_ONLY:
        return _moving_warning_ids(
            agents,
            directions,
            predictions,
            world_size=world_size,
        )
    if warning_policy == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER:
        return _reachable_held_receiver_warning_ids(
            agents,
            directions,
            predictions,
            world_size=world_size,
        )
    return _unsafe_action_ids(
        agents,
        directions,
        predictions,
        attention,
        world_size=world_size,
    )


def _admission_priority_key(
    agent_id,
    wait_ages,
    admission_offset,
    agent_count,
):
    """Sort older waiters first, then rotate deterministic ID precedence."""

    return (
        -int(wait_ages.get(agent_id, 0)),
        (int(agent_id) - int(admission_offset)) % max(int(agent_count), 1),
    )


def resolve_selective_action(
    model,
    agents,
    directions,
    device,
    threshold,
    *,
    initial_probabilities=None,
    initial_predictions=None,
    initial_attention=None,
    wait_ages=None,
    admission_offset=0,
    world_size=WORLD_SIZE,
    warning_policy=SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
    sticky_warnings=False,
    allow_readmission=True,
):
    """Resolve an unsafe proposal into a revalidated mixed move/wait action.

    ``warning_policy`` is opt-in.  Existing callers retain the historical
    attention cascade.  The continuous benchmark may instead use moving-only
    warnings or the reach-gated held-receiver policy.  The reach-gated policy
    holds the lowest-priority unsafe mover one at a time.  Every hold and
    tentative readmission is followed by a fresh model evaluation.

    With ``sticky_warnings=True``, every moving proposal warned in any
    assessment during the current timestamp is held for the rest of that
    timestamp.  ``allow_readmission=False`` then prevents those saved actions
    from being retried until the next timestamp.  Both options default to the
    historical behavior for backward compatibility.
    """

    if warning_policy not in _SELECTIVE_WARNING_POLICIES:
        raise ValueError(
            "unsupported selective warning policy: "
            f"{warning_policy!r}"
        )

    moving_agents = get_moving_agents(agents)
    if not moving_agents:
        return SelectiveActionDecision(
            initial_warned_ids=[],
            cascade_held_ids=[],
            readmitted_ids=[],
            final_held_ids=[],
            final_moving_ids=[],
            final_probabilities={},
            final_predictions={},
            final_attention={},
            selection_checks=0,
            full_joint_hold=False,
            warning_policy=warning_policy,
        )
    wait_ages = wait_ages or {}
    saved_actions = {
        int(agent.agent_id): (
            directions[agent.agent_id].copy(),
            float(agent.current_speed),
        )
        for agent in moving_agents
    }
    if (
        initial_probabilities is None
        or initial_predictions is None
        or initial_attention is None
    ):
        (
            initial_probabilities,
            initial_predictions,
            initial_attention,
            _,
        ) = run_collision_check(model, agents, directions, device, threshold)
        selection_checks = 1
    else:
        selection_checks = 0

    initial_warned = _moving_warning_ids(
        agents,
        directions,
        initial_predictions,
        world_size=world_size,
    )
    held = set()
    cascade_held = []
    probabilities = dict(initial_probabilities)
    predictions = dict(initial_predictions)
    attention = dict(initial_attention)
    by_id = {int(agent.agent_id): agent for agent in moving_agents}

    if sticky_warnings and initial_warned:
        for agent_id in initial_warned:
            _set_hold(by_id[agent_id], directions)
            held.add(agent_id)
            cascade_held.append(agent_id)
        probabilities, predictions, attention, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
        selection_checks += 1

    while True:
        newly_warned = _selective_warning_ids(
            agents,
            directions,
            predictions,
            attention,
            warning_policy=warning_policy,
            world_size=world_size,
        )
        newly_warned = [
            agent_id for agent_id in newly_warned if agent_id not in held
        ]
        if not newly_warned:
            break
        if (
            not sticky_warnings
            and warning_policy
            == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
        ):
            newly_warned = [
                max(
                    newly_warned,
                    key=lambda agent_id: _admission_priority_key(
                        agent_id,
                        wait_ages,
                        admission_offset,
                        len(moving_agents),
                    ),
                )
            ]
        for agent_id in newly_warned:
            _set_hold(by_id[agent_id], directions)
            held.add(agent_id)
            cascade_held.append(agent_id)
        probabilities, predictions, attention, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
        selection_checks += 1

    readmitted = []
    if allow_readmission:
        ordered_held = sorted(
            held,
            key=lambda agent_id: _admission_priority_key(
                agent_id,
                wait_ages,
                admission_offset,
                len(moving_agents),
            ),
        )
        for agent_id in ordered_held:
            direction, speed = saved_actions[agent_id]
            directions[agent_id] = direction.copy()
            by_id[agent_id].current_speed = speed
            (
                candidate_probabilities,
                candidate_predictions,
                candidate_attention,
                _,
            ) = run_collision_check(
                model, agents, directions, device, threshold
            )
            selection_checks += 1
            if not _selective_warning_ids(
                agents,
                directions,
                candidate_predictions,
                candidate_attention,
                warning_policy=warning_policy,
                world_size=world_size,
            ):
                probabilities = candidate_probabilities
                predictions = candidate_predictions
                attention = candidate_attention
                held.remove(agent_id)
                readmitted.append(agent_id)
            else:
                _set_hold(by_id[agent_id], directions)

    probabilities, predictions, attention, _ = run_collision_check(
        model, agents, directions, device, threshold
    )
    selection_checks += 1
    final_warnings = _selective_warning_ids(
        agents,
        directions,
        predictions,
        attention,
        warning_policy=warning_policy,
        world_size=world_size,
    )
    while final_warnings:
        if (
            not sticky_warnings
            and warning_policy
            == SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
        ):
            final_warnings = [
                max(
                    final_warnings,
                    key=lambda agent_id: _admission_priority_key(
                        agent_id,
                        wait_ages,
                        admission_offset,
                        len(moving_agents),
                    ),
                )
            ]
        for agent_id in final_warnings:
            _set_hold(by_id[agent_id], directions)
            held.add(agent_id)
            if agent_id not in cascade_held:
                cascade_held.append(agent_id)
        probabilities, predictions, attention, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
        selection_checks += 1
        if (
            warning_policy
            != SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
        ):
            break
        final_warnings = _selective_warning_ids(
            agents,
            directions,
            predictions,
            attention,
            warning_policy=warning_policy,
            world_size=world_size,
        )

    final_moving = sorted(
        int(agent.agent_id)
        for agent in moving_agents
        if _action_moves(agent, directions, world_size=world_size)
    )
    final_held = sorted(
        int(agent.agent_id)
        for agent in moving_agents
        if int(agent.agent_id) not in final_moving
    )
    remaining_warnings = _selective_warning_ids(
        agents,
        directions,
        predictions,
        attention,
        warning_policy=warning_policy,
        world_size=world_size,
    )
    if remaining_warnings:
        for agent_id in remaining_warnings:
            if agent_id not in cascade_held:
                cascade_held.append(agent_id)
        for agent in moving_agents:
            _set_hold(agent, directions)
        probabilities, predictions, attention, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
        selection_checks += 1
        final_moving = []
        final_held = sorted(int(agent.agent_id) for agent in moving_agents)

    return SelectiveActionDecision(
        initial_warned_ids=sorted(initial_warned),
        cascade_held_ids=sorted(set(cascade_held)),
        readmitted_ids=sorted(readmitted),
        final_held_ids=final_held,
        final_moving_ids=final_moving,
        final_probabilities=dict(probabilities),
        final_predictions=dict(predictions),
        final_attention=dict(attention),
        selection_checks=selection_checks,
        full_joint_hold=bool(final_held and not final_moving),
        warning_policy=warning_policy,
    )


def commit_validated_mixed_action(
    agents,
    directions,
    predictions,
    attention=None,
    world_size=WORLD_SIZE,
    warning_policy=SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
):
    """Commit a mixed action iff every policy-selected mover is safe.

    Under every policy, a moving proposal with a positive or missing GAT
    prediction is refused.  Held-receiver propagation, when enabled, uses the
    same policy predicate as selective resolution.
    """

    moving_agents = get_moving_agents(agents)
    unsafe_movers = _selective_warning_ids(
        agents,
        directions,
        predictions,
        attention or {},
        warning_policy=warning_policy,
        world_size=world_size,
    )
    if unsafe_movers:
        for agent in moving_agents:
            _set_hold(agent, directions)
        return []
    moved_ids = []
    for agent in moving_agents:
        if not _action_moves(agent, directions, world_size=world_size):
            continue
        agent.position = clip_to_world(
            agent.position + agent.current_speed * directions[agent.agent_id],
            world_size,
        )
        moved_ids.append(int(agent.agent_id))
    return sorted(moved_ids)


def commit_joint_action_if_safe(
    agents: Sequence[object],
    directions: Dict[int, np.ndarray],
    predictions: Dict[int, int],
    world_size: float = WORLD_SIZE,
) -> bool:
    """Commit a joint action only when every active mover is predicted safe.

    A missing prediction is treated as unsafe.  If any active mover is warned,
    the entire synchronous action is rejected and every mover executes an
    explicit zero-speed hold for this timestamp.
    """

    moving_agents = [
        agent for agent in agents if agent.active and not agent.is_obstacle
    ]
    joint_action_is_safe = all(
        predictions.get(agent.agent_id) == 0 for agent in moving_agents
    )
    if not joint_action_is_safe:
        for agent in moving_agents:
            directions[agent.agent_id] = np.zeros(2, dtype=float)
            agent.current_speed = 0.0
        return False

    for agent in moving_agents:
        agent.position = clip_to_world(
            agent.position + agent.current_speed * directions[agent.agent_id],
            world_size,
        )
    return True


def event_was_predicted(event: Dict[str, object]) -> bool:
    predictions = [event.get("pred_a"), event.get("pred_b")]
    return any(prediction == 1 for prediction in predictions)


def simulate_checkpoint(
    checkpoint: Path,
    seed: int = 13,
    threshold: Optional[float] = None,
    max_timesteps: int = MAX_TIMESTEPS,
    max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
    verbose: bool = False,
    collision_free_initialization: bool = True,
) -> Dict[str, object]:
    device = torch.device("cpu")
    model, payload = load_runtime_model(checkpoint, device)
    threshold = resolve_decision_threshold(payload, threshold)
    agents = initialize_world_entities(
        num_agents=NUM_AGENTS,
        world_size=WORLD_SIZE,
        start_mode="clustered",
        min_radius=AGENT_RADIUS_MIN,
        max_radius=AGENT_RADIUS_MAX,
        use_obstacles=True,
        obstacle_positions=list(OBSTACLE_POSITIONS),
        obstacle_radius=OBSTACLE_HALF_SIZE,
        seed=seed,
        avoid_initial_overlaps=collision_free_initialization,
    )
    rng = np.random.default_rng(seed + 10_000)
    goal = np.array([WORLD_SIZE - 1.0, WORLD_SIZE - 1.0], dtype=float)
    events = []
    total_repair_checks = 0
    repair_candidate_checks = 0
    selective_revalidation_checks = 0
    timesteps_executed = 0
    safety_holds = 0
    partial_hold_steps = 0
    full_joint_holds = 0
    held_agent_actions = 0
    executed_agent_actions = 0
    wait_ages: Dict[int, int] = {}

    for timestep in range(max_timesteps):
        if not get_moving_agents(agents):
            break
        timesteps_executed = timestep + 1
        directions = propose_goal_actions(agents, goal, rng)
        repair_counts: Dict[int, int] = {}

        for _ in range(max_repair_attempts):
            total_repair_checks += 1
            probabilities, predictions, attention, _ = run_collision_check(
                model, agents, directions, device, threshold
            )
            unsafe = [agent_id for agent_id, pred in predictions.items() if pred == 1]
            if not unsafe:
                break
            repair_agent_id = choose_repair_agent(
                unsafe,
                attention,
                probabilities,
                agents,
                repair_counts=repair_counts,
                wait_ages=wait_ages,
                priority_offset=timestep,
            )
            if repair_agent_id is None:
                break
            repair_counts[repair_agent_id] = (
                repair_counts.get(repair_agent_id, 0) + 1
            )
            became_joint_safe, _, _, candidate_checks = (
                repair_action_by_global_improvement(
                    model,
                    agents,
                    goal,
                    directions,
                    repair_agent_id,
                    device,
                    threshold,
                    initial_probabilities=probabilities,
                    initial_predictions=predictions,
                )
            )
            repair_candidate_checks += candidate_checks
            if became_joint_safe:
                break

        probabilities, predictions, attention, _ = run_collision_check(
            model, agents, directions, device, threshold
        )
        decision = resolve_selective_action(
            model,
            agents,
            directions,
            device,
            threshold,
            initial_probabilities=probabilities,
            initial_predictions=predictions,
            initial_attention=attention,
            wait_ages=wait_ages,
            admission_offset=timestep,
        )
        selective_revalidation_checks += decision.selection_checks
        moved_ids = commit_validated_mixed_action(
            agents,
            directions,
            decision.final_predictions,
            attention=decision.final_attention,
        )
        probabilities = decision.final_probabilities
        predictions = decision.final_predictions
        held_ids = decision.final_held_ids
        if held_ids:
            safety_holds += 1
            held_agent_actions += len(held_ids)
            if moved_ids:
                partial_hold_steps += 1
            else:
                full_joint_holds += 1
        executed_agent_actions += len(moved_ids)
        active_ids = {
            int(agent.agent_id) for agent in get_moving_agents(agents)
        }
        for agent_id in active_ids:
            if agent_id in held_ids:
                wait_ages[agent_id] = wait_ages.get(agent_id, 0) + 1
            else:
                wait_ages[agent_id] = 0

        step_events = get_actual_collision_events(agents)
        for event in step_events:
            event = dict(event)
            event["timestep"] = timestep
            event["p_a"] = probabilities.get(event["a"])
            event["pred_a"] = predictions.get(event["a"])
            event["p_b"] = probabilities.get(event["b"])
            event["pred_b"] = predictions.get(event["b"])
            event["predicted_event"] = event_was_predicted(event)
            events.append(event)

        for agent in agents:
            if (
                agent.active
                and not agent.is_obstacle
                and distance(agent.position, goal) <= GOAL_RADIUS
            ):
                agent.active = False

        if verbose:
            print(
                f"t={timestep:03d} active={len(get_moving_agents(agents))} "
                f"held={held_ids} moved={moved_ids} "
                f"collisions={len(step_events)}",
                flush=True,
            )

    agent_agent = sum(event["type"] == "agent_agent" for event in events)
    agent_obstacle = sum(
        event["type"] == "agent_square_obstacle" for event in events
    )
    false_negative_events = sum(not event["predicted_event"] for event in events)
    predicted_events = len(events) - false_negative_events
    completed = len(get_moving_agents(agents)) == 0

    return {
        "checkpoint": str(checkpoint),
        "model_type": payload.get("model_type", "legacy_converted_to_multihead"),
        "seed": seed,
        "threshold": threshold,
        "unresolved_risk_policy": "selective_hold_with_revalidation",
        "collision_free_initialization": collision_free_initialization,
        "timesteps": timesteps_executed,
        "completed": completed,
        "remaining_agents": len(get_moving_agents(agents)),
        "repair_checks": total_repair_checks,
        "repair_candidate_checks": repair_candidate_checks,
        "selective_revalidation_checks": selective_revalidation_checks,
        "safety_holds": safety_holds,
        "partial_hold_steps": partial_hold_steps,
        "full_joint_holds": full_joint_holds,
        "held_agent_actions": held_agent_actions,
        "executed_agent_actions": executed_agent_actions,
        "total_collision_events": len(events),
        "false_negative_events": false_negative_events,
        "predicted_but_executed_events": predicted_events,
        "agent_agent_events": agent_agent,
        "agent_obstacle_events": agent_obstacle,
        "events": events,
    }
