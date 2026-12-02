"""Obstacle-blind multi-goal D* control gated by the final collision GAT.

Every agent owns an independent D* Lite planner whose initial graph is the
complete square cardinal grid. The true PNG obstacle map is never supplied to
those planners. At each timestamp only obstacle cells in the union of active
agents' one-step action spaces become sender-only GAT nodes.

An obstacle-attributed GAT veto permanently shares the proposed target as a
blocked cell across all planners. Agent-attributed vetoes and deterministic
priority losses create one-agent directed blocks that expire next timestamp.
Exact geometry remains post-decision audit and cannot shield an accepted move.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .entities import (
    DiscreteAgent,
    ExactCauseLabels,
    exact_discrete_cause_labels,
)
from .obstacle_senders import (
    OBSTACLE_SENDER_POLICY_VERSIONS,
    OBSTACLE_SENDER_SCOPES,
    ObstacleSenderScope,
    action_space_obstacle_senders,
)

from .config import (
    AVOID_IMMEDIATE_BACKTRACKING,
    CONTROLLER_CYCLE_POLICY,
    DSTAR_CONTROLLER_POLICY,
    NONMOVING_VETO_POLICY,
    MAX_STEP_FLOOR,
    MAX_STEP_MULTIPLIER,
    MAX_CONSECUTIVE_STALLS,
    MAX_REPAIR_ROUNDS,
)
from .controller import ObstacleBlindDStarController
from .grid import Cell


TRACE_SCHEMA_VERSION = "obstacle_blind_true_world_actionspace_gat_v3"
MESSAGE_MODES = ("full", "agents_only", "obstacles_only")
TRUTH_KEY_BY_MODE = {
    "full": "any",
    "agents_only": "agent",
    "obstacles_only": "obstacle",
}


@dataclass(frozen=True)
class PriorityResolution:
    proposals: dict[int, Cell]
    interventions: list[dict[str, object]]


def resolve_deterministic_priority(
    positions: Mapping[int, Cell],
    proposals: Mapping[int, Cell],
) -> PriorityResolution:
    """Resolve visible joint-action conflicts without exact collision labels."""

    if set(positions) != set(proposals):
        raise ValueError("positions and proposals must have identical IDs")
    current = {int(key): tuple(value) for key, value in positions.items()}
    resolved = {int(key): tuple(value) for key, value in proposals.items()}
    interventions: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()

    def add(payload: dict[str, object], key: tuple[object, ...]) -> None:
        if key not in seen:
            seen.add(key)
            interventions.append(payload)

    for _ in range(max(1, len(current) * 4)):
        changed = False
        claims: dict[Cell, list[int]] = {}
        for agent_id, target in resolved.items():
            claims.setdefault(target, []).append(agent_id)
        for target, raw_claimants in sorted(claims.items()):
            if len(raw_claimants) < 2:
                continue
            claimants = sorted(raw_claimants)
            stationary = [
                agent_id
                for agent_id in claimants
                if current[agent_id] == target
                and resolved[agent_id] == current[agent_id]
            ]
            winner = min(stationary) if stationary else min(claimants)
            for loser in claimants:
                if loser == winner or resolved[loser] == current[loser]:
                    continue
                original_target = resolved[loser]
                resolved[loser] = current[loser]
                changed = True
                add(
                    {
                        "type": "same_target",
                        "agents": claimants,
                        "winner": winner,
                        "blocked_agent": loser,
                        "cell": _cell_payload(target),
                        "blocked_proposal": _cell_payload(original_target),
                    },
                    ("same_target", tuple(claimants), winner, loser, target),
                )

        agent_ids = sorted(current)
        for offset, left in enumerate(agent_ids):
            for right in agent_ids[offset + 1 :]:
                if (
                    resolved[left] == current[right]
                    and resolved[right] == current[left]
                    and resolved[left] != current[left]
                    and resolved[right] != current[right]
                ):
                    winner = min(left, right)
                    loser = max(left, right)
                    original_target = resolved[loser]
                    resolved[loser] = current[loser]
                    changed = True
                    add(
                        {
                            "type": "head_on_swap",
                            "agents": [left, right],
                            "winner": winner,
                            "blocked_agent": loser,
                            "edge": [
                                _cell_payload(current[left]),
                                _cell_payload(current[right]),
                            ],
                            "blocked_proposal": _cell_payload(original_target),
                        },
                        ("head_on_swap", left, right),
                    )

        stationary_by_cell = {
            current[agent_id]: agent_id
            for agent_id in agent_ids
            if resolved[agent_id] == current[agent_id]
        }
        for agent_id in agent_ids:
            target = resolved[agent_id]
            if target == current[agent_id]:
                continue
            occupant = stationary_by_cell.get(target)
            if occupant is None or occupant == agent_id:
                continue
            original_target = target
            resolved[agent_id] = current[agent_id]
            changed = True
            add(
                {
                    "type": "nonmoving_occupied",
                    "agents": [agent_id, occupant],
                    "occupant": occupant,
                    "winner": occupant,
                    "blocked_agent": agent_id,
                    "cell": _cell_payload(target),
                    "blocked_proposal": _cell_payload(original_target),
                },
                ("nonmoving_occupied", agent_id, occupant, target),
            )
        if not changed:
            return PriorityResolution(resolved, interventions)
    raise RuntimeError("priority resolution did not reach a fixed point")


def _cell_payload(cell: Cell) -> list[int]:
    return [int(cell[0]), int(cell[1])]


def _positions_payload(
    positions: Mapping[int, Cell],
) -> dict[str, list[int]]:
    return {
        str(agent_id): _cell_payload(positions[agent_id])
        for agent_id in sorted(positions)
    }


def _assessment_payload(assessment: object) -> dict[str, object]:
    return {
        "unsafe_agents": [
            int(value) for value in sorted(assessment.unsafe_agents)
        ],
        "causes": {
            str(agent_id): str(assessment.causes[agent_id])
            for agent_id in sorted(assessment.causes)
        },
        "passes": {
            mode: {
                "threshold": float(assessment.passes[mode].threshold),
                "probabilities": {
                    str(agent_id): float(value)
                    for agent_id, value in sorted(
                        assessment.passes[mode].probabilities.items()
                    )
                },
                "predictions": {
                    str(agent_id): int(value)
                    for agent_id, value in sorted(
                        assessment.passes[mode].predictions.items()
                    )
                },
            }
            for mode in MESSAGE_MODES
        },
    }


def _validate_assessment(
    assessment: object,
    active_ids: Sequence[int],
) -> None:
    expected = set(active_ids)
    if set(assessment.passes) != set(MESSAGE_MODES):
        raise ValueError("checker must return all three message views")
    if set(assessment.causes) != expected:
        raise ValueError("checker must return one cause per active agent")
    expected_unsafe = {
        agent_id
        for agent_id in expected
        if bool(assessment.passes["full"].predictions[agent_id])
        or bool(
            assessment.passes["obstacles_only"].predictions[agent_id]
        )
    }
    if set(assessment.unsafe_agents) != expected_unsafe:
        raise ValueError("checker does not implement the deployed OR veto")


def _exact_payload(labels: ExactCauseLabels) -> dict[str, object]:
    return {
        "labels": {
            str(agent_id): values
            for agent_id, values in sorted(
                labels.labels_by_agent().items()
            )
        },
        "events": [dict(value) for value in labels.events],
        "collision_agents": [
            int(agent_id)
            for index, agent_id in enumerate(labels.mover_ids)
            if bool(labels.any_collision[index])
        ],
        "used_for_control": False,
    }


def _empty_confusion() -> dict[str, dict[str, int]]:
    return {
        mode: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        for mode in MESSAGE_MODES
    }


def _observe_confusion(
    counts: dict[str, dict[str, int]],
    assessment: object,
    labels: ExactCauseLabels,
) -> None:
    exact = labels.labels_by_agent()
    for mode in MESSAGE_MODES:
        truth_name = TRUTH_KEY_BY_MODE[mode]
        for agent_id, values in exact.items():
            truth = bool(values[truth_name])
            predicted = bool(
                assessment.passes[mode].predictions[agent_id]
            )
            key = (
                "tp"
                if truth and predicted
                else "fn"
                if truth
                else "fp"
                if predicted
                else "tn"
            )
            counts[mode][key] += 1


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def _confusion_payload(
    counts: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for mode in MESSAGE_MODES:
        tp = int(counts[mode]["tp"])
        fp = int(counts[mode]["fp"])
        tn = int(counts[mode]["tn"])
        fn = int(counts[mode]["fn"])
        support = tp + fp + tn + fn
        result[mode] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "support": support,
            "positive_support": tp + fn,
            "negative_support": tn + fp,
            "accuracy": _ratio(tp + tn, support),
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }
    return result


def _model_payload(checker: object) -> dict[str, object]:
    provenance = getattr(checker, "provenance_payload", None)
    if callable(provenance):
        return dict(provenance())
    return {}


def simulate_discrete_scenario(
    world: object,
    scenario: object,
    checker: object,
    *,
    goal_mode: str = "common",
    max_steps: int | None = None,
    max_repair_rounds: int = MAX_REPAIR_ROUNDS,
    max_consecutive_stalls: int = MAX_CONSECUTIVE_STALLS,
    required_agent_count: int | None = None,
    obstacle_sender_scope: ObstacleSenderScope = "action_space",
) -> dict[str, object]:
    """Run one frozen true-world scenario without supplying obstacles to D*.

    Ground-truth obstacle cells are used only for timestamp-local GAT sender
    selection and post-decision audit. They are never passed to the planners.
    """

    world_validator = getattr(world, "validate", None)
    if callable(world_validator):
        world_validator()
    scenario_validator = getattr(scenario, "validate", None)
    if callable(scenario_validator):
        scenario_validator(world)
    size = int(getattr(world, "size"))
    starts = tuple(tuple(cell) for cell in getattr(scenario, "starts"))
    goals_method = getattr(scenario, "goals_for_mode")
    goals = tuple(tuple(cell) for cell in goals_method(goal_mode))
    obstacle_cells = frozenset(getattr(world, "obstacle_cells"))
    free_cells = frozenset(getattr(world, "free_cells"))
    if not starts or len(starts) != len(goals):
        raise ValueError("scenario must provide aligned starts and goals")
    if (
        required_agent_count is not None
        and len(starts) != int(required_agent_count)
    ):
        raise ValueError("scenario agent count differs from protocol lock")
    if len(set(starts)) != len(starts):
        raise ValueError("agent starts must be unique")
    if any(cell not in free_cells for cell in starts + goals):
        raise ValueError("every start and assigned goal must be free")
    if obstacle_sender_scope not in OBSTACLE_SENDER_SCOPES:
        raise ValueError("unsupported obstacle sender scope")
    if obstacle_sender_scope != "action_space":
        raise ValueError(
            "the obstacle-blind final protocol requires action-space senders"
        )
    frozen_longest = int(getattr(scenario, "max_shortest_path"))
    step_limit = (
        max(MAX_STEP_FLOOR, MAX_STEP_MULTIPLIER * frozen_longest)
        if max_steps is None
        else int(max_steps)
    )
    if step_limit < 1:
        raise ValueError("max_steps must be positive")
    if max_repair_rounds < 0:
        raise ValueError("max_repair_rounds cannot be negative")
    if max_consecutive_stalls < 1:
        raise ValueError("max_consecutive_stalls must be positive")

    reset = getattr(checker, "reset_telemetry", None)
    if callable(reset):
        reset()
    agents = [
        DiscreteAgent(
            agent_id=agent_id,
            cell=starts[agent_id],
            goal=goals[agent_id],
        )
        for agent_id in range(len(starts))
    ]
    positions = {
        agent_id: starts[agent_id]
        for agent_id in range(len(starts))
    }
    controller = ObstacleBlindDStarController(
        size,
        starts,
        goals,
        avoid_immediate_backtracking=AVOID_IMMEDIATE_BACKTRACKING,
    )

    frames: list[dict[str, object]] = []
    arrivals: list[dict[str, int]] = []
    path_lengths = {agent_id: 0 for agent_id in positions}
    status = "max_steps"
    consecutive_stalls = 0
    assessments = 0
    gat_veto_rounds = 0
    gat_vetoes = 0
    obstacle_attributed_vetoes = 0
    control_gat_veto_rounds = 0
    control_gat_vetoes = 0
    ignored_nonmoving_vetoes = 0
    repeated_joint_state_breaks = 0
    priority_replans = 0
    uncommitted_ticks = 0
    blind_obstacle_proposals = 0
    accepted_collision_actions = 0
    executed_collision_movers = 0
    sender_instances = 0
    dense_sender_instances = 0
    sender_edges = 0
    dense_sender_edges = 0
    sender_counts: list[int] = []
    confusion = _empty_confusion()
    naive_confusion = _empty_confusion()
    movers_audited = 0
    naive_audits = 0
    naive_collision_joint_proposals = 0
    replans = 0
    priority_counts = {
        "same_target": 0,
        "head_on_swap": 0,
        "nonmoving_occupied": 0,
    }

    for tick in range(step_limit):
        active = sorted(
            (agent for agent in agents if agent.active),
            key=lambda item: item.agent_id,
        )
        if not active:
            status = "complete"
            break
        active_ids = [agent.agent_id for agent in active]
        restored, restore_expansions = controller.begin_tick(tick)
        before = dict(positions)
        known_obstacles_before = controller.known_obstacle_cells
        joint_action_space, obstacle_senders = (
            action_space_obstacle_senders(
                (positions[agent_id] for agent_id in active_ids),
                obstacle_cells,
                size=size,
                scope="action_space",
            )
        )
        sender_counts.append(len(obstacle_senders))

        accepted: dict[int, Cell] | None = None
        naive_proposals: dict[int, Cell] | None = None
        naive_gat: dict[str, object] | None = None
        assessment_rounds: list[dict[str, object]] = []
        frame_interventions: list[dict[str, object]] = []
        frame_discoveries: list[dict[str, object]] = []
        frame_obstacle_proposals: set[int] = set()

        for repair_round in range(max_repair_rounds + 1):
            proposals, no_path, cycle_updates = controller.propose(
                positions,
                active_ids,
                tick=tick,
                repair_round=repair_round,
            )
            frame_interventions.extend(cycle_updates)
            replans += len(cycle_updates)
            repeated_joint_state_breaks += sum(
                int(
                    value.get("cause")
                    == "repeated_joint_state"
                )
                for value in cycle_updates
            )
            if naive_proposals is None:
                naive_proposals = dict(proposals)

            obstacle_proposal_ids = {
                agent_id
                for agent_id, target in proposals.items()
                if target in obstacle_cells
            }
            frame_obstacle_proposals.update(obstacle_proposal_ids)
            blind_obstacle_proposals += len(obstacle_proposal_ids)

            assessment = checker.assess(
                active,
                proposals,
                obstacle_senders,
                size,
            )
            _validate_assessment(assessment, active_ids)
            assessments += 1
            sender_instances += len(obstacle_senders)
            dense_sender_instances += len(obstacle_cells)
            sender_edges += len(obstacle_senders) * len(active_ids)
            dense_sender_edges += len(obstacle_cells) * len(active_ids)
            gat_payload = _assessment_payload(assessment)
            raw_unsafe_agents = {
                int(value) for value in assessment.unsafe_agents
            }
            moving_unsafe_agents = sorted(
                agent_id
                for agent_id in raw_unsafe_agents
                if proposals[agent_id] != positions[agent_id]
            )
            ignored_nonmoving_agents = sorted(
                raw_unsafe_agents - set(moving_unsafe_agents)
            )
            is_naive = naive_gat is None
            if naive_gat is None:
                naive_gat = gat_payload
            exact_assessed = exact_discrete_cause_labels(
                active,
                proposals,
                obstacle_cells,
            )
            _observe_confusion(confusion, assessment, exact_assessed)
            movers_audited += len(active_ids)
            if is_naive:
                _observe_confusion(
                    naive_confusion,
                    assessment,
                    exact_assessed,
                )
                naive_audits += 1
                naive_collision_joint_proposals += int(
                    bool(
                        _exact_payload(exact_assessed)[
                            "collision_agents"
                        ]
                    )
                )

            round_payload: dict[str, object] = {
                "round": repair_round,
                "proposals": _positions_payload(proposals),
                "no_path_agents": list(no_path),
                "gat": gat_payload,
                "control_unsafe_agents": moving_unsafe_agents,
                "ignored_nonmoving_veto_agents": (
                    ignored_nonmoving_agents
                ),
                "exact_audit": _exact_payload(exact_assessed),
                "planner_obstacle_proposal_agents": sorted(
                    obstacle_proposal_ids
                ),
                "joint_action_space_size": len(joint_action_space),
                "gat_obstacle_sender_count": len(obstacle_senders),
                "interventions": list(cycle_updates),
                "control_decision": "",
            }
            round_interventions = round_payload["interventions"]
            assert isinstance(round_interventions, list)

            if assessment.unsafe_agents:
                gat_veto_rounds += 1
                gat_vetoes += len(assessment.unsafe_agents)
                obstacle_attributed_vetoes += sum(
                    int(
                        bool(
                            assessment.passes[
                                "obstacles_only"
                            ].predictions[agent_id]
                        )
                    )
                    for agent_id in assessment.unsafe_agents
                )
            priority = resolve_deterministic_priority(
                {
                    agent_id: positions[agent_id]
                    for agent_id in active_ids
                },
                proposals,
            )
            if priority.interventions:
                interventions, changed = controller.apply_priority_blocks(
                    positions,
                    proposals,
                    priority.interventions,
                    tick=tick,
                    repair_round=repair_round,
                )
                round_interventions.extend(interventions)
                frame_interventions.extend(interventions)
                priority_replans += sum(
                    int(
                        value.get("action")
                        == "private_edge_block_replan"
                    )
                    for value in interventions
                )
                new_priority_replans = sum(
                    int(
                        value.get("action")
                        == "private_edge_block_replan"
                    )
                    for value in interventions
                )
                replans += new_priority_replans
                for value in interventions:
                    kind = str(value["type"])
                    if kind in priority_counts:
                        priority_counts[kind] += 1
                round_payload["control_decision"] = (
                    "priority_private_block_replan"
                    if changed and repair_round < max_repair_rounds
                    else "priority_uncommitted"
                )
                assessment_rounds.append(round_payload)
                if changed and repair_round < max_repair_rounds:
                    continue
                break

            ignored_nonmoving_vetoes += len(
                ignored_nonmoving_agents
            )
            if moving_unsafe_agents:
                control_gat_veto_rounds += 1
                control_gat_vetoes += len(moving_unsafe_agents)
                updates, changed = controller.apply_gat_vetoes(
                    positions,
                    proposals,
                    assessment,
                    tick=tick,
                    repair_round=repair_round,
                    unsafe_agent_ids=moving_unsafe_agents,
                )
                round_interventions.extend(updates)
                frame_interventions.extend(updates)
                replans += sum(
                    int(
                        value["action"]
                        in {
                            "shared_permanent_block_replan",
                            "private_edge_block_replan",
                        }
                    )
                    for value in updates
                )
                frame_discoveries.extend(
                    value
                    for value in updates
                    if value["type"] == "gat_obstacle_veto"
                    and value["action"]
                    == "shared_permanent_block_replan"
                )
                round_payload["control_decision"] = (
                    "gat_memory_update_replan"
                    if changed and repair_round < max_repair_rounds
                    else "gat_uncommitted"
                )
                assessment_rounds.append(round_payload)
                if changed and repair_round < max_repair_rounds:
                    continue
                break

            accepted = dict(proposals)
            round_payload["control_decision"] = (
                "accepted_ignored_nonmoving_veto"
                if ignored_nonmoving_agents
                else "accepted"
            )
            assessment_rounds.append(round_payload)
            break

        if naive_proposals is None or naive_gat is None:
            raise RuntimeError("tick produced no GAT assessment")

        committed = accepted is not None
        executed = (
            accepted
            if accepted is not None
            else {
                agent_id: positions[agent_id]
                for agent_id in active_ids
            }
        )
        if not committed:
            uncommitted_ticks += 1
        exact_executed = exact_discrete_cause_labels(
            active,
            executed,
            obstacle_cells,
        )
        exact_executed_payload = _exact_payload(exact_executed)
        collision_ids = list(
            exact_executed_payload["collision_agents"]  # type: ignore[arg-type]
        )
        accepted_collision_actions += int(bool(collision_ids))
        executed_collision_movers += len(collision_ids)

        moved = False
        arrived_this_tick: list[int] = []
        if committed:
            for agent_id in active_ids:
                if executed[agent_id] != positions[agent_id]:
                    moved = True
                    path_lengths[agent_id] += 1
            controller.commit(positions, executed, active_ids)
            for agent in active:
                agent.cell = positions[agent.agent_id]
                if agent.cell == agent.goal:
                    agent.retire(tick)
                    arrived_this_tick.append(agent.agent_id)
                    arrivals.append(
                        {"agent_id": agent.agent_id, "tick": tick}
                    )

        if moved or arrived_this_tick:
            consecutive_stalls = 0
        else:
            consecutive_stalls += 1
        after = dict(positions)
        frames.append(
            {
                "tick": tick,
                "before_positions": _positions_payload(before),
                "active_before": active_ids,
                "naive_proposals": _positions_payload(naive_proposals),
                "gat": naive_gat,
                "assessment_rounds": assessment_rounds,
                "executed_proposals": _positions_payload(executed),
                "committed": committed,
                "after_positions": _positions_payload(after),
                "active_after": [
                    agent.agent_id for agent in agents if agent.active
                ],
                "arrivals": arrived_this_tick,
                "priority_interventions": frame_interventions,
                "restored_private_blocks": restored,
                "restore_dstar_expansions": {
                    str(key): int(value)
                    for key, value in sorted(restore_expansions.items())
                },
                "planner_obstacle_proposals": len(
                    frame_obstacle_proposals
                ),
                "planner_wall_proposals": len(
                    frame_obstacle_proposals
                ),
                "planner_obstacle_proposal_agents": sorted(
                    frame_obstacle_proposals
                ),
                "joint_action_space": [
                    _cell_payload(cell)
                    for cell in sorted(joint_action_space)
                ],
                "gat_obstacle_senders": [
                    _cell_payload(cell)
                    for cell in sorted(obstacle_senders)
                ],
                "shared_obstacle_discoveries": frame_discoveries,
                "shared_known_obstacle_cells_before": [
                    _cell_payload(cell)
                    for cell in sorted(known_obstacles_before)
                ],
                "shared_known_obstacle_cells": [
                    _cell_payload(cell)
                    for cell in sorted(
                        controller.known_obstacle_cells
                    )
                ],
                "exact_executed_audit": exact_executed_payload,
                "consecutive_stalls": consecutive_stalls,
            }
        )

        if collision_ids:
            # The invalid accepted move has already been committed. This stop
            # prevents a corrupted physical state from contaminating later
            # frames; it does not retroactively shield the action.
            status = "safety_violation"
            break
        if not any(agent.active for agent in agents):
            status = "complete"
            break
        if consecutive_stalls >= max_consecutive_stalls:
            status = "stalled"
            break

    completed = not any(agent.active for agent in agents)
    if completed:
        status = "complete"
    learned = controller.known_obstacle_cells
    true_discoveries = learned & obstacle_cells
    false_discoveries = learned - obstacle_cells
    sender_reduction = (
        1.0 - sender_instances / dense_sender_instances
        if dense_sender_instances
        else 0.0
    )
    total_expansions = sum(
        planner.dstar.expansions
        for planner in controller.memory.planners.values()
    )
    route_lengths = tuple(
        int(value) for value in getattr(scenario, "route_lengths")
    )
    arrived_ids = {
        int(record["agent_id"]) for record in arrivals
    }
    path_excess = {
        str(agent_id): (
            path_lengths[agent_id] - route_lengths[agent_id]
            if agent_id in arrived_ids
            else None
        )
        for agent_id in sorted(path_lengths)
    }
    arrived_excess = [
        int(value)
        for value in path_excess.values()
        if value is not None
    ]
    target_cells = tuple(
        tuple(cell) for cell in getattr(scenario, "target_cells")
    )
    world_id = str(getattr(world, "world_id"))
    world_sha256 = str(getattr(world, "sha256"))
    scenario_id = str(getattr(scenario, "scenario_id"))
    episode_id = str(getattr(scenario, "episode_id"))
    priority_counts["total"] = sum(priority_counts.values())
    safe = accepted_collision_actions == 0
    sender_policy = OBSTACLE_SENDER_POLICY_VERSIONS[
        obstacle_sender_scope
    ]

    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "scenario": {
            "name": world_id,
            "scenario_id": scenario_id,
            "world_id": world_id,
            "size": size,
            "goal_mode": goal_mode,
            "starts": [_cell_payload(cell) for cell in starts],
            "goals": [_cell_payload(cell) for cell in goals],
            "common_goal": (
                _cell_payload(goals[0])
                if goal_mode == "common"
                else None
            ),
            "distinct_goals": None,
            "multiple_targets": (
                [_cell_payload(cell) for cell in target_cells]
                if goal_mode == "multiple"
                else None
            ),
            "free_cell_count": len(free_cells),
            "obstacle_cell_count": len(obstacle_cells),
            "obstacle_cells": [
                _cell_payload(cell)
                for cell in sorted(obstacle_cells)
            ],
            "source_sha256": world_sha256,
            "relative_path": world_id,
            "coordinate_convention": "cell_xy_equals_png_column_row",
        },
        "configuration": {
            "goal_mode": goal_mode,
            "max_steps": step_limit,
            "max_repair_rounds": max_repair_rounds,
            "max_consecutive_stalls": max_consecutive_stalls,
            "required_agent_count": required_agent_count,
            "controller_policy": DSTAR_CONTROLLER_POLICY,
            "controller_cycle_policy": CONTROLLER_CYCLE_POLICY,
            "avoid_immediate_backtracking": (
                AVOID_IMMEDIATE_BACKTRACKING
            ),
            "nonmoving_veto_policy": NONMOVING_VETO_POLICY,
            "initial_obstacle_cells_supplied_to_controller": [],
            "obstacle_sender_scope": obstacle_sender_scope,
            "obstacle_sender_policy_version": sender_policy,
        },
        "model": _model_payload(checker),
        "controller_contract": {
            "known_map": False,
            "planner": (
                f"independent D* Lite over the complete {size}x{size} cardinal "
                "grid; no obstacle map supplied initially"
            ),
            "initial_obstacle_knowledge": "empty",
            "obstacle_memory": (
                "obstacle-attributed GAT veto permanently blocks the "
                "proposed cell for every planner"
            ),
            "agent_memory": (
                "agent/mixed/ambiguous veto or priority loss blocks one "
                "directed edge for that agent until the next timestamp"
            ),
            "obstacle_messages": (
                "true obstacle cells in the union of active agents' wait "
                "plus four-cardinal one-step action spaces; every selected "
                "sender messages every active mover"
            ),
            "cycle_memory": (
                "backtracking remains available because the map is only "
                "partially learned; a repeated joint state with unchanged "
                "shared wall knowledge triggers one rotating, one-tick "
                "private nominal-edge block"
            ),
            "nonmoving_veto": (
                "after deterministic priority makes the joint proposal "
                "conflict-free, raw GAT vetoes on stationary waits remain "
                "in the trace but do not reject the joint action"
            ),
            "goals": f"{goal_mode} known absorbing targets",
            "exact_labels": (
                "post-decision audit only; never changes action acceptance; "
                "an already-committed violation terminates the corrupted run"
            ),
        },
        "initial_agents": [
            {
                "agent_id": agent_id,
                "start": _cell_payload(starts[agent_id]),
                "goal": _cell_payload(goals[agent_id]),
            }
            for agent_id in range(len(starts))
        ],
        "frames": frames,
        "offline_audit": {
            "contract": {
                "influenced_action_acceptance": False,
                "exact_labels_returned_to_controller": False,
                "naive_proposal_audit": True,
                "executed_action_audit": True,
                "safety_violation_stops_after_commit": True,
            },
            "naive_joint_proposals_audited": naive_audits,
            "all_assessed_joint_proposals": assessments,
            "mover_proposals_audited": movers_audited,
            "naive_exact_collision_joint_proposals": (
                naive_collision_joint_proposals
            ),
            "executed_exact_collision_joint_actions": (
                accepted_collision_actions
            ),
            "executed_exact_collision_movers": (
                executed_collision_movers
            ),
            "gat_per_mode_confusion": _confusion_payload(confusion),
            "naive_gat_per_mode_confusion": _confusion_payload(
                naive_confusion
            ),
        },
        "summary": {
            "status": status,
            "completed": completed,
            "safe": safe,
            "completed_and_safe": completed and safe,
            "ticks": len(frames),
            "agents_total": len(agents),
            "agents_arrived": len(arrivals),
            "completion_rate": len(arrivals) / len(agents),
            "arrival_order": arrivals,
            "active_remaining": [
                agent.agent_id for agent in agents if agent.active
            ],
            "final_positions": _positions_payload(positions),
            "oracle_distances": {
                str(agent_id): route_lengths[agent_id]
                for agent_id in range(len(route_lengths))
            },
            "path_lengths": {
                str(key): int(value)
                for key, value in sorted(path_lengths.items())
            },
            "path_excess": path_excess,
            "path_excess_total_arrived": sum(arrived_excess),
            "path_excess_mean_arrived": (
                sum(arrived_excess) / len(arrived_excess)
                if arrived_excess
                else None
            ),
            "path_excess_max_arrived": (
                max(arrived_excess) if arrived_excess else None
            ),
            "free_graph_nodes": len(free_cells),
            "initial_dstar_graph_nodes_per_agent": size * size,
            "accepted_collision_actions": accepted_collision_actions,
            "safety_violations": accepted_collision_actions,
            "executed_exact_collision_movers": (
                executed_collision_movers
            ),
            "blind_planner_obstacle_proposals": blind_obstacle_proposals,
            "planner_wall_proposals": blind_obstacle_proposals,
            "planner_wall_proposals_zero": (
                blind_obstacle_proposals == 0
            ),
            "gat_assessments": assessments,
            "gat_veto_rounds": gat_veto_rounds,
            "gat_vetoes": gat_vetoes,
            "control_gat_veto_rounds": control_gat_veto_rounds,
            "control_gat_vetoes": control_gat_vetoes,
            "ignored_nonmoving_vetoes": ignored_nonmoving_vetoes,
            "repeated_joint_state_breaks": repeated_joint_state_breaks,
            "model_veto_rounds": gat_veto_rounds,
            "model_vetoes": gat_vetoes,
            "obstacle_attributed_vetoes": obstacle_attributed_vetoes,
            "priority_replans": priority_replans,
            "priority_conflicts": priority_counts,
            "replans": replans,
            "uncommitted_ticks": uncommitted_ticks,
            "shared_obstacles_learned": len(learned),
            "true_obstacles_learned": len(true_discoveries),
            "false_obstacles_learned": len(false_discoveries),
            "false_learned_cells": [
                _cell_payload(cell) for cell in sorted(false_discoveries)
            ],
            "shared_known_obstacle_cells": [
                _cell_payload(cell) for cell in sorted(learned)
            ],
            "gat_obstacle_sender_instances": sender_instances,
            "gat_all_world_sender_instances_baseline": (
                dense_sender_instances
            ),
            "gat_obstacle_sender_edges": sender_edges,
            "gat_all_world_sender_edges_baseline": dense_sender_edges,
            "gat_obstacle_sender_reduction_rate": sender_reduction,
            "gat_obstacle_sender_edge_reduction_rate": (
                1.0 - sender_edges / dense_sender_edges
                if dense_sender_edges
                else 0.0
            ),
            "gat_obstacle_sender_scope": obstacle_sender_scope,
            "gat_obstacle_sender_policy_version": sender_policy,
            "gat_obstacle_senders_mean_per_assessment": (
                sender_instances / assessments if assessments else 0.0
            ),
            "gat_obstacle_senders_min_per_assessment": (
                min(sender_counts) if sender_counts else 0
            ),
            "gat_obstacle_senders_max_per_assessment": (
                max(sender_counts) if sender_counts else 0
            ),
            "gat_per_mode_confusion": _confusion_payload(confusion),
            "naive_gat_per_mode_confusion": _confusion_payload(
                naive_confusion
            ),
            "dstar_total_expansions": int(total_expansions),
        },
    }


__all__ = [
    "MESSAGE_MODES",
    "TRACE_SCHEMA_VERSION",
    "resolve_deterministic_priority",
    "simulate_discrete_scenario",
]
