"""Record the goal-motion runtime as animation-ready, auditable frames.

The recorder intentionally mirrors :func:`runtime.simulate_checkpoint`.  The
collision labels stored in every frame are computed by the same post-execution
geometry referee used by the simulator.  They are never fed back into the
model or repair policy.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import (
    ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    WORLD_SIZE,
)
from .runtime import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    GOAL_RADIUS,
    MAX_REPAIR_ATTEMPTS,
    MAX_TIMESTEPS,
    NUM_AGENTS,
    OBSTACLE_HALF_SIZE,
    OBSTACLE_POSITIONS,
    choose_repair_agent,
    clip_to_world,
    commit_validated_mixed_action,
    distance,
    event_was_predicted,
    get_actual_collision_events,
    get_moving_agents,
    initialize_world_entities,
    load_runtime_model,
    propose_goal_actions,
    repair_action_by_global_improvement,
    resolve_selective_action,
    resolve_decision_threshold,
    run_collision_check,
)


OUTCOME_NAMES = ("TP", "FP", "TN", "FN")


def _point(value: np.ndarray) -> List[float]:
    return [float(value[0]), float(value[1])]


def _event_labels(events: List[Dict[str, object]], moving_ids: List[int]):
    labels = {agent_id: 0 for agent_id in moving_ids}
    for event in events:
        first = int(event["a"])
        if first in labels:
            labels[first] = 1
        if event["type"] == "agent_agent":
            second = int(event["b"])
            if second in labels:
                labels[second] = 1
    return labels


def _outcome(prediction: int, label: int) -> str:
    if prediction == 1 and label == 1:
        return "TP"
    if prediction == 1 and label == 0:
        return "FP"
    if prediction == 0 and label == 0:
        return "TN"
    return "FN"


def _empty_counts() -> Dict[str, int]:
    return {name: 0 for name in OUTCOME_NAMES}


def _copy_event(event: Dict[str, object]) -> Dict[str, object]:
    """Convert NumPy scalar values in referee events to JSON-safe values."""

    copied: Dict[str, object] = {}
    for key, value in event.items():
        if isinstance(value, np.generic):
            copied[key] = value.item()
        else:
            copied[key] = value
    return copied


@torch.no_grad()
def collect_episode_trace(
    checkpoint: Path,
    seed: int = 13,
    threshold: Optional[float] = None,
    max_timesteps: int = MAX_TIMESTEPS,
    max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> Dict[str, object]:
    """Run one checkpoint and return exact, animation-ready decision frames."""

    checkpoint = Path(checkpoint)
    device = torch.device("cpu")
    model, payload = load_runtime_model(checkpoint, device)
    decision_threshold = resolve_decision_threshold(payload, threshold)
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
        avoid_initial_overlaps=True,
    )
    rng = np.random.default_rng(seed + 10_000)
    goal = np.array([WORLD_SIZE - 1.0, WORLD_SIZE - 1.0], dtype=float)

    obstacles = [
        {
            "agent_id": int(agent.agent_id),
            "position": _point(agent.position),
            "half_size": float(agent.radius),
        }
        for agent in agents
        if agent.is_obstacle
    ]
    frames: List[Dict[str, object]] = []
    all_events: List[Dict[str, object]] = []
    cumulative_confusion = _empty_counts()
    cumulative_fn_events = 0
    total_repair_checks = 0
    repair_candidate_checks = 0
    selective_revalidation_checks = 0
    safety_holds = 0
    partial_hold_steps = 0
    full_joint_holds = 0
    held_agent_actions = 0
    executed_agent_actions = 0
    wait_ages: Dict[int, int] = {}

    for timestep in range(max_timesteps):
        moving_before = get_moving_agents(agents)
        if not moving_before:
            break

        start_state = {
            int(agent.agent_id): {
                "position": agent.position.copy(),
                "radius": float(agent.radius),
            }
            for agent in moving_before
        }
        directions = propose_goal_actions(agents, goal, rng)
        proposed_actions = {
            int(agent.agent_id): {
                "direction": directions[agent.agent_id].copy(),
                "speed": float(agent.current_speed),
                "endpoint": clip_to_world(
                    agent.position
                    + agent.current_speed * directions[agent.agent_id],
                    WORLD_SIZE,
                ),
            }
            for agent in moving_before
        }

        step_repair_checks = 0
        repair_targets: List[int] = []
        repair_counts: Dict[int, int] = {}
        for _ in range(max_repair_attempts):
            total_repair_checks += 1
            step_repair_checks += 1
            probabilities, predictions, attention, _ = run_collision_check(
                model,
                agents,
                directions,
                device,
                decision_threshold,
            )
            unsafe = [
                agent_id
                for agent_id, prediction in predictions.items()
                if prediction == 1
            ]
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
            repair_targets.append(int(repair_agent_id))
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
                    decision_threshold,
                    initial_probabilities=probabilities,
                    initial_predictions=predictions,
                )
            )
            repair_candidate_checks += candidate_checks
            if became_joint_safe:
                break

        probabilities, predictions, attention, _ = run_collision_check(
            model,
            agents,
            directions,
            device,
            decision_threshold,
        )
        validation_probabilities = dict(probabilities)
        validation_predictions = dict(predictions)
        unresolved_unsafe_agents = sorted(
            int(agent_id)
            for agent_id, prediction in validation_predictions.items()
            if int(prediction) == 1
        )
        validated_actions = {
            int(agent.agent_id): {
                "direction": directions[agent.agent_id].copy(),
                "speed": float(agent.current_speed),
                "endpoint": clip_to_world(
                    agent.position
                    + agent.current_speed * directions[agent.agent_id],
                    WORLD_SIZE,
                ),
            }
            for agent in moving_before
        }
        decision = resolve_selective_action(
            model,
            agents,
            directions,
            device,
            decision_threshold,
            initial_probabilities=validation_probabilities,
            initial_predictions=validation_predictions,
            initial_attention=attention,
            wait_ages=wait_ages,
            admission_offset=timestep,
        )
        selective_revalidation_checks += decision.selection_checks
        executed_moving_agent_ids = commit_validated_mixed_action(
            agents,
            directions,
            decision.final_predictions,
            attention=decision.final_attention,
        )
        probabilities = decision.final_probabilities
        predictions = decision.final_predictions
        cascade_held_agent_ids = decision.cascade_held_ids
        readmitted_agent_ids = decision.readmitted_ids
        held_agent_ids = decision.final_held_ids
        full_joint_hold = decision.full_joint_hold
        committed = bool(executed_moving_agent_ids)
        if held_agent_ids:
            safety_holds += 1
            held_agent_actions += len(held_agent_ids)
            if committed:
                partial_hold_steps += 1
            else:
                full_joint_holds += 1
        executed_agent_actions += len(executed_moving_agent_ids)
        active_ids = {
            int(agent.agent_id) for agent in get_moving_agents(agents)
        }
        for agent_id in active_ids:
            if agent_id in held_agent_ids:
                wait_ages[agent_id] = wait_ages.get(agent_id, 0) + 1
            else:
                wait_ages[agent_id] = 0

        executed_actions: Dict[int, Dict[str, object]] = {}
        for agent in moving_before:
            agent_id = int(agent.agent_id)
            executed_actions[agent_id] = {
                "direction": directions[agent_id].copy(),
                "speed": float(agent.current_speed),
                "endpoint": agent.position.copy(),
            }

        raw_step_events = get_actual_collision_events(agents)
        moving_ids = [int(agent.agent_id) for agent in moving_before]
        labels = _event_labels(raw_step_events, moving_ids)
        step_confusion = _empty_counts()
        agent_rows: List[Dict[str, object]] = []
        altered_agents: List[int] = []

        for agent in moving_before:
            agent_id = int(agent.agent_id)
            prediction = int(predictions[agent_id])
            label = int(labels[agent_id])
            outcome = _outcome(prediction, label)
            step_confusion[outcome] += 1
            cumulative_confusion[outcome] += 1

            proposed = proposed_actions[agent_id]
            validated = validated_actions[agent_id]
            executed = executed_actions[agent_id]
            altered_by_repair = bool(
                not np.allclose(
                    proposed["endpoint"],
                    validated["endpoint"],
                    atol=1e-9,
                )
            )
            altered_by_controller = bool(
                not np.allclose(
                    proposed["endpoint"],
                    executed["endpoint"],
                    atol=1e-9,
                )
            )
            if altered_by_controller:
                altered_agents.append(agent_id)
            agent_held = agent_id in held_agent_ids
            agent_rows.append(
                {
                    "agent_id": agent_id,
                    "radius": start_state[agent_id]["radius"],
                    "start": _point(start_state[agent_id]["position"]),
                    "proposed_endpoint": _point(proposed["endpoint"]),
                    "executed_endpoint": _point(executed["endpoint"]),
                    "proposed_direction": _point(proposed["direction"]),
                    "executed_direction": _point(executed["direction"]),
                    "proposed_speed": float(proposed["speed"]),
                    "validated_endpoint": _point(validated["endpoint"]),
                    "validated_direction": _point(validated["direction"]),
                    "validated_speed": float(validated["speed"]),
                    "executed_speed": float(executed["speed"]),
                    "altered_by_repair": altered_by_repair,
                    "altered_by_controller": altered_by_controller,
                    "held_for_safety": agent_held,
                    "hold_reason": (
                        "global_fallback"
                        if agent_held and full_joint_hold
                        else "selective_veto"
                        if agent_held
                        else None
                    ),
                    "validation_probability": float(
                        validation_probabilities[agent_id]
                    ),
                    "validation_prediction": int(
                        validation_predictions[agent_id]
                    ),
                    "probability": float(probabilities[agent_id]),
                    "prediction": prediction,
                    "final_validation_probability": float(
                        probabilities[agent_id]
                    ),
                    "final_validation_prediction": prediction,
                    "true_endpoint_label": label,
                    "outcome": outcome,
                }
            )

        step_events: List[Dict[str, object]] = []
        step_fn_events = 0
        for raw_event in raw_step_events:
            event = _copy_event(raw_event)
            event["timestep"] = timestep
            event["p_a"] = probabilities.get(event["a"])
            event["pred_a"] = predictions.get(event["a"])
            event["p_b"] = probabilities.get(event["b"])
            event["pred_b"] = predictions.get(event["b"])
            event["predicted_event"] = event_was_predicted(event)
            if not event["predicted_event"]:
                step_fn_events += 1
            step_events.append(event)
            all_events.append(event)
        cumulative_fn_events += step_fn_events

        for agent in moving_before:
            if distance(agent.position, goal) <= GOAL_RADIUS:
                agent.active = False

        frames.append(
            {
                "timestep": timestep,
                "active_agents_before_move": len(moving_before),
                "active_agents_after_goal_check": len(get_moving_agents(agents)),
                "repair_checks": step_repair_checks,
                "repair_targets": repair_targets,
                "joint_action_committed": committed,
                "held_for_safety": full_joint_hold,
                "selective_hold_applied": bool(held_agent_ids),
                "full_joint_hold": full_joint_hold,
                "initial_warned_agent_ids": unresolved_unsafe_agents,
                "cascade_held_agent_ids": cascade_held_agent_ids,
                "readmitted_agent_ids": readmitted_agent_ids,
                "held_agent_ids": held_agent_ids,
                "executed_moving_agent_ids": executed_moving_agent_ids,
                "unresolved_unsafe_agents": unresolved_unsafe_agents,
                "warned_moving_actions_executed": [],
                "altered_agents": altered_agents,
                "agents": agent_rows,
                "events": step_events,
                "step_confusion": dict(step_confusion),
                "cumulative_confusion": dict(cumulative_confusion),
                "step_collision_events": len(step_events),
                "step_false_negative_events": step_fn_events,
                "cumulative_collision_events": len(all_events),
                "cumulative_false_negative_events": cumulative_fn_events,
            }
        )

    agent_agent = sum(event["type"] == "agent_agent" for event in all_events)
    agent_obstacle = sum(
        event["type"] == "agent_square_obstacle" for event in all_events
    )
    completed = len(get_moving_agents(agents)) == 0
    summary = {
        "timesteps": len(frames),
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
        "total_collision_events": len(all_events),
        "false_negative_events": cumulative_fn_events,
        "predicted_but_executed_events": len(all_events) - cumulative_fn_events,
        "agent_agent_events": agent_agent,
        "agent_obstacle_events": agent_obstacle,
        "agent_step_confusion": cumulative_confusion,
    }
    return {
        "trace_schema": "goal_motion_endpoint_labels_v4_selective_hold",
        "checkpoint": str(checkpoint),
        "model_type": payload.get("model_type", "legacy_converted_to_multihead"),
        "seed": int(seed),
        "threshold": decision_threshold,
        "unresolved_risk_policy": "selective_hold_with_revalidation",
        "collision_free_initialization": True,
        "world_size": float(WORLD_SIZE),
        "goal": _point(goal),
        "goal_radius": float(GOAL_RADIUS),
        "obstacles": obstacles,
        "summary": summary,
        "frames": frames,
    }


def parity_summary(trace: Dict[str, object]) -> Dict[str, object]:
    """Return the fields directly comparable to ``simulate_checkpoint``."""

    keys = (
        "timesteps",
        "completed",
        "remaining_agents",
        "repair_checks",
        "repair_candidate_checks",
        "selective_revalidation_checks",
        "safety_holds",
        "partial_hold_steps",
        "full_joint_holds",
        "held_agent_actions",
        "executed_agent_actions",
        "total_collision_events",
        "false_negative_events",
        "predicted_but_executed_events",
        "agent_agent_events",
        "agent_obstacle_events",
    )
    summary = trace["summary"]
    return {key: summary[key] for key in keys}


@torch.no_grad()
def evaluate_recorded_actions(
    checkpoint: Path,
    action_trace: Dict[str, object],
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    """Score one model on another controller's exact recorded state/actions.

    No action is repaired or re-simulated here.  Every evaluator receives the
    same pre-action positions, radii, executed directions, and executed speeds;
    the exact endpoint labels remain those already recorded by the geometry
    referee.  This is the controlled model-only comparison.
    """

    checkpoint = Path(checkpoint)
    device = torch.device("cpu")
    model, payload = load_runtime_model(checkpoint, device)
    decision_threshold = resolve_decision_threshold(payload, threshold)
    cumulative_confusion = _empty_counts()
    cumulative_fn_events = 0
    evaluated_frames: List[Dict[str, object]] = []

    for reference_frame in action_trace["frames"]:
        agents = []
        directions: Dict[int, np.ndarray] = {}
        labels: Dict[int, int] = {}
        for row in reference_frame["agents"]:
            agent_id = int(row["agent_id"])
            agents.append(
                SimpleNamespace(
                    agent_id=agent_id,
                    position=np.asarray(row["start"], dtype=float),
                    radius=float(row["radius"]),
                    base_speed=float(row["executed_speed"]),
                    current_speed=float(row["executed_speed"]),
                    is_obstacle=False,
                    active=True,
                )
            )
            directions[agent_id] = np.asarray(
                row["executed_direction"],
                dtype=float,
            )
            labels[agent_id] = int(row["true_endpoint_label"])

        for obstacle in action_trace["obstacles"]:
            obstacle_id = int(obstacle["agent_id"])
            agents.append(
                SimpleNamespace(
                    agent_id=obstacle_id,
                    position=np.asarray(obstacle["position"], dtype=float),
                    radius=float(obstacle["half_size"]),
                    base_speed=0.0,
                    current_speed=0.0,
                    is_obstacle=True,
                    active=True,
                )
            )
            directions[obstacle_id] = np.zeros(2, dtype=float)

        probabilities, predictions, _, _ = run_collision_check(
            model,
            agents,
            directions,
            device,
            decision_threshold,
        )
        step_confusion = _empty_counts()
        evaluated_agents = []
        for agent_id, label in labels.items():
            prediction = int(predictions[agent_id])
            outcome = _outcome(prediction, label)
            step_confusion[outcome] += 1
            cumulative_confusion[outcome] += 1
            evaluated_agents.append(
                {
                    "agent_id": agent_id,
                    "probability": float(probabilities[agent_id]),
                    "prediction": prediction,
                    "true_endpoint_label": label,
                    "outcome": outcome,
                }
            )

        event_predictions = []
        step_fn_events = 0
        for reference_event in reference_frame["events"]:
            first = int(reference_event["a"])
            second = int(reference_event["b"])
            pred_a = predictions.get(first)
            pred_b = predictions.get(second)
            predicted_event = any(value == 1 for value in (pred_a, pred_b))
            if not predicted_event:
                step_fn_events += 1
            event_predictions.append(
                {
                    "a": first,
                    "b": second,
                    "p_a": probabilities.get(first),
                    "pred_a": pred_a,
                    "p_b": probabilities.get(second),
                    "pred_b": pred_b,
                    "predicted_event": predicted_event,
                }
            )
        cumulative_fn_events += step_fn_events
        evaluated_frames.append(
            {
                "timestep": int(reference_frame["timestep"]),
                "agents": evaluated_agents,
                "event_predictions": event_predictions,
                "step_confusion": step_confusion,
                "cumulative_confusion": dict(cumulative_confusion),
                "step_false_negative_events": step_fn_events,
                "cumulative_false_negative_events": cumulative_fn_events,
            }
        )

    total_events = int(action_trace["summary"]["total_collision_events"])
    return {
        "checkpoint": str(checkpoint),
        "model_type": payload.get("model_type", "legacy_converted_to_multihead"),
        "threshold": decision_threshold,
        "action_source_checkpoint": action_trace["checkpoint"],
        "controlled_same_actions": True,
        "summary": {
            "agent_step_confusion": cumulative_confusion,
            "total_collision_events": total_events,
            "false_negative_events": cumulative_fn_events,
            "predicted_events": total_events - cumulative_fn_events,
        },
        "frames": evaluated_frames,
    }


def overlay_recorded_predictions(
    action_trace: Dict[str, object],
    evaluation: Dict[str, object],
) -> Dict[str, object]:
    """Return a drawable trace with controlled evaluator predictions overlaid."""

    if len(action_trace["frames"]) != len(evaluation["frames"]):
        raise ValueError("Action trace and evaluation must have equal frame counts")
    overlay = copy.deepcopy(action_trace)
    overlay["checkpoint"] = evaluation["checkpoint"]
    overlay["model_type"] = evaluation["model_type"]
    overlay["threshold"] = evaluation["threshold"]
    overlay["control_mode"] = "replay_of_recorded_actions"
    overlay["action_source_checkpoint"] = evaluation["action_source_checkpoint"]

    for frame, evaluated in zip(overlay["frames"], evaluation["frames"]):
        by_id = {int(row["agent_id"]): row for row in evaluated["agents"]}
        for row in frame["agents"]:
            prediction = by_id[int(row["agent_id"])]
            row["probability"] = prediction["probability"]
            row["prediction"] = prediction["prediction"]
            row["true_endpoint_label"] = prediction["true_endpoint_label"]
            row["outcome"] = prediction["outcome"]

        for event, event_prediction in zip(
            frame["events"],
            evaluated["event_predictions"],
        ):
            event.update(event_prediction)
        frame["step_confusion"] = evaluated["step_confusion"]
        frame["cumulative_confusion"] = evaluated["cumulative_confusion"]
        frame["step_false_negative_events"] = evaluated[
            "step_false_negative_events"
        ]
        frame["cumulative_false_negative_events"] = evaluated[
            "cumulative_false_negative_events"
        ]

    overlay["summary"]["false_negative_events"] = evaluation["summary"][
        "false_negative_events"
    ]
    overlay["summary"]["predicted_but_executed_events"] = evaluation["summary"][
        "predicted_events"
    ]
    overlay["summary"]["agent_step_confusion"] = evaluation["summary"][
        "agent_step_confusion"
    ]
    return overlay
