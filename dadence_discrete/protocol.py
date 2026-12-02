"""Outcome-blind selection and immutable protocol manifest construction."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import (
    AGENT_COUNT_MAX,
    AGENT_COUNT_MIN,
    ANIMATION_EPISODE_IDS,
    AVOID_IMMEDIATE_BACKTRACKING,
    CHECKPOINT_PATH,
    CONTROLLER_CYCLE_POLICY,
    DATA_ROOT,
    DIVISIONS,
    EXPECTED_ORDERED_SOURCE_SHA256,
    EXPECTED_PAIRED_EPISODES_SHA256,
    GOAL_COUNTS_BY_DIVISION,
    GOAL_MODES,
    MANIFEST_PATH,
    MAX_CONSECUTIVE_STALLS,
    MAX_REPAIR_ROUNDS,
    MAX_STEP_FLOOR,
    MAX_STEP_MULTIPLIER,
    NONMOVING_VETO_POLICY,
    OBSTACLE_SENDER_RUNTIME_POLICY,
    DSTAR_CONTROLLER_POLICY,
    PAIRED_KNOWN_MAP_MANIFEST_SHA256,
    PILOT_EPISODE_ID,
    PROTOCOL_VERSION,
    RUNTIME_CAUSE_THRESHOLDS,
    RUNTIME_THRESHOLD_POLICY,
    SAFETY_GATE_POLICY,
    SCENARIO_SELECTION_VERSION,
    SELECTION_SEED,
    SOURCE_SELECTION_VERSION,
    TOTAL_ANIMATIONS,
    TOTAL_WORLDS,
    TRAINED_AGENT_COUNT_RANGE,
    TRAINED_WORLD_SIZES,
    WORLD_COUNTS_BY_DIVISION,
    ensure_artifact_directories,
)
from .io_utils import atomic_write_json, load_json, sha256_file
from .scenarios import build_clustered_target_scenario
from .worlds import TrueWorld, discover_worlds


MANIFEST_SCHEMA_VERSION = "dadence_discrete_obstacle_blind_manifest_v3"
SELECTION_RANK_VERSION = "sha256_source_selection_world_hash_v2"


def _canonical_sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _selection_rank(world: TrueWorld) -> str:
    material = (
        f"{SOURCE_SELECTION_VERSION}\0{world.world_id}\0{world.sha256}"
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _source_pool_identity(worlds: tuple[TrueWorld, ...]) -> str:
    return _canonical_sha256(
        {
            "sources": [
                [world.world_id, world.sha256]
                for world in sorted(
                    worlds,
                    key=lambda value: value.world_id,
                )
            ]
        }
    )


def _target_count(
    *,
    division_index: int,
    local_rank: int,
    goal_mode: str,
) -> int:
    if goal_mode == "common":
        return 1
    multiple_ordinal = local_rank // 2
    return 3 + ((division_index - 1 + multiple_ordinal) % 4)


def _goal_mode(*, division_index: int, local_rank: int) -> str:
    # The odd-sized divisions use opposite starting parity so the complete
    # benchmark is exactly 50 common and 50 multiple-target episodes.
    if division_index == 3:
        return "multiple" if local_rank % 2 == 0 else "common"
    return "common" if local_rank % 2 == 0 else "multiple"


def _episode_id(
    *,
    division_index: int,
    local_rank: int,
    world: TrueWorld,
    goal_mode: str,
) -> str:
    return (
        f"d{division_index:02d}_r{local_rank:02d}_"
        f"{goal_mode}_{world.sha256[:10]}"
    )


def build_manifest(
    *,
    data_root: Path | str = DATA_ROOT,
    checkpoint: Path | str = CHECKPOINT_PATH,
) -> dict[str, object]:
    """Build all selections and scenarios before any model execution."""

    worlds = discover_worlds(data_root)
    checkpoint_path = Path(checkpoint).expanduser().resolve(strict=True)
    by_division: dict[str, list[TrueWorld]] = {
        division: [] for division in DIVISIONS
    }
    for world in worlds:
        by_division[world.metadata.division].append(world)

    episodes: list[dict[str, object]] = []
    for division_index, division in enumerate(DIVISIONS, start=1):
        candidates = by_division[division]
        requested = WORLD_COUNTS_BY_DIVISION[division]
        if len(candidates) < requested:
            raise ValueError(
                f"{division} contains fewer than {requested} valid worlds"
            )
        selected = sorted(
            candidates,
            key=lambda world: (
                _selection_rank(world),
                world.world_id,
            ),
        )[:requested]
        for local_rank, world in enumerate(selected):
            global_index = len(episodes)
            goal_mode = _goal_mode(
                division_index=division_index,
                local_rank=local_rank,
            )
            agent_count = AGENT_COUNT_MIN + (
                global_index
                % (AGENT_COUNT_MAX - AGENT_COUNT_MIN + 1)
            )
            target_count = _target_count(
                division_index=division_index,
                local_rank=local_rank,
                goal_mode=goal_mode,
            )
            episode_id = _episode_id(
                division_index=division_index,
                local_rank=local_rank,
                world=world,
                goal_mode=goal_mode,
            )
            scenario = build_clustered_target_scenario(
                world,
                episode_id=episode_id,
                seed=SELECTION_SEED,
                goal_mode=goal_mode,
                agent_count=agent_count,
                target_count=target_count,
            )
            episodes.append(
                {
                    "episode_index": global_index,
                    "episode_id": episode_id,
                    "division": division,
                    "division_index": division_index,
                    "division_selection_rank": local_rank,
                    "selection_rank_sha256": _selection_rank(world),
                    "goal_mode": goal_mode,
                    "agent_count": agent_count,
                    "target_count": target_count,
                    "max_steps": max(
                        MAX_STEP_FLOOR,
                        MAX_STEP_MULTIPLIER
                        * scenario.max_shortest_path,
                    ),
                    "world": world.metadata.as_dict(),
                    "scenario": scenario.as_dict(),
                    "retain_animation_trace": False,
                }
            )

    by_episode_id = {
        str(episode["episode_id"]): episode for episode in episodes
    }
    try:
        animation_episodes = [
            by_episode_id[episode_id]
            for episode_id in ANIMATION_EPISODE_IDS
        ]
    except KeyError as error:
        raise RuntimeError(
            "locked comparison animation is absent from the source protocol"
        ) from error
    for episode in animation_episodes:
        episode["retain_animation_trace"] = True
    animation_ids = list(ANIMATION_EPISODE_IDS)

    goal_counts = Counter(
        str(episode["goal_mode"]) for episode in episodes
    )
    division_counts = Counter(
        str(episode["division"]) for episode in episodes
    )
    size_counts = Counter(
        int(episode["world"]["size"])  # type: ignore[index]
        for episode in episodes
    )
    agent_counts = Counter(
        int(episode["agent_count"]) for episode in episodes
    )
    target_counts = Counter(
        int(episode["target_count"])
        for episode in episodes
        if episode["goal_mode"] == "multiple"
    )
    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "selection": {
            "frozen_before_model_execution": True,
            "uses_model_outputs": False,
            "uses_controller_outcomes": False,
            "rank_version": SELECTION_RANK_VERSION,
            "source_selection_version": SOURCE_SELECTION_VERSION,
            "scenario_selection_version": SCENARIO_SELECTION_VERSION,
            "selection_seed": SELECTION_SEED,
            "source_pool_count": len(worlds),
            "source_pool_identity_sha256": _source_pool_identity(worlds),
            "divisions": list(DIVISIONS),
            "world_counts_by_division": dict(
                WORLD_COUNTS_BY_DIVISION
            ),
            "goal_counts_by_division": dict(
                GOAL_COUNTS_BY_DIVISION
            ),
            "excluded_size_250_sources": True,
            "same_100_sources_as_v1": True,
            "paired_known_map_manifest_sha256": (
                PAIRED_KNOWN_MAP_MANIFEST_SHA256
            ),
            "paired_episode_records_sha256": (
                EXPECTED_PAIRED_EPISODES_SHA256
            ),
        },
        "checkpoint": {
            "filename": checkpoint_path.name,
            "sha256": sha256_file(checkpoint_path),
            "safety_gate_policy": SAFETY_GATE_POLICY,
            "trained_world_sizes": list(TRAINED_WORLD_SIZES),
            "trained_agent_count_range": list(
                TRAINED_AGENT_COUNT_RANGE
            ),
        },
        "runtime": {
            "planner": (
                "independent D* Lite on the complete square cardinal grid"
            ),
            "controller_policy": DSTAR_CONTROLLER_POLICY,
            "initial_obstacle_knowledge": "empty",
            "initial_obstacle_cells_supplied_to_controller": [],
            "obstacle_sender_policy": (
                OBSTACLE_SENDER_RUNTIME_POLICY
            ),
            "obstacle_sensing_semantics": (
                "ground-truth obstacle cells in the timestamp-local union "
                "of active agents' one-step action spaces"
            ),
            "shared_obstacle_memory": (
                "obstacle-attributed proposed cells block every incident "
                "edge permanently for every D* planner"
            ),
            "private_agent_memory": (
                "agent-attributed and priority-rejected directed edges are "
                "private to one agent for one timestamp"
            ),
            "threshold_policy": RUNTIME_THRESHOLD_POLICY,
            "cause_thresholds": dict(RUNTIME_CAUSE_THRESHOLDS),
            "controller_cycle_policy": CONTROLLER_CYCLE_POLICY,
            "avoid_immediate_backtracking": (
                AVOID_IMMEDIATE_BACKTRACKING
            ),
            "nonmoving_veto_policy": NONMOVING_VETO_POLICY,
            "nonmoving_veto_invariant": (
                "after deterministic priority reaches a conflict-free "
                "proposal, a stationary action cannot introduce a new "
                "collision and its raw GAT veto is audit-only"
            ),
            "repeated_joint_state_escape": (
                "if active IDs/positions recur without a new shared wall, "
                "one nominal moving edge is deterministically selected in "
                "rotation and blocked privately for that timestamp"
            ),
            "max_step_policy": (
                f"paired locked budget max({MAX_STEP_FLOOR}, "
                f"{MAX_STEP_MULTIPLIER} * offline true-map route length); "
                "the route and obstacle map are not supplied to D*"
            ),
            "max_repair_rounds": MAX_REPAIR_ROUNDS,
            "max_consecutive_stalls": MAX_CONSECUTIVE_STALLS,
            "priority": (
                "stationary occupant then lowest agent ID; absorbing targets"
            ),
        },
        "scope": {
            "episode_count": TOTAL_WORLDS,
            "animation_count": TOTAL_ANIMATIONS,
            "agent_count_range": [
                AGENT_COUNT_MIN,
                AGENT_COUNT_MAX,
            ],
            "goal_modes": list(GOAL_MODES),
            "multiple_target_count_range": [3, 6],
            "known_map": False,
            "planner_obstacle_blind": True,
            "sensor_blind": False,
            "ground_truth_obstacles_used_for_action_space_senders": True,
            "ground_truth_obstacles_supplied_to_dstar": False,
            "discrete_only": True,
            "ood_agent_count": True,
            "all_selected_sizes_within_training_range": True,
            "dynamic_sender_policy_is_post_training": True,
            "runtime_policy_selected_after_v2_regression_analysis": True,
            "liveness_policy_selected_after_v4_full_replay": True,
            "cycle_break_policy_selected_after_v5_full_replay": True,
            "obstacle_blind_policy_piloted_before_full_replay": True,
            "pilot_episode_id": PILOT_EPISODE_ID,
            "paired_engineering_replay": True,
            "sealed_test_claim": False,
            "starts_minimum_manhattan_spacing": 2,
            "animations_locked_for_before_after_comparison": True,
        },
        "distributions": {
            "by_division": dict(sorted(division_counts.items())),
            "by_goal_mode": dict(sorted(goal_counts.items())),
            "by_size": {
                str(key): value for key, value in sorted(size_counts.items())
            },
            "by_agent_count": {
                str(key): value for key, value in sorted(agent_counts.items())
            },
            "multiple_target_count": {
                str(key): value for key, value in sorted(target_counts.items())
            },
        },
        "animation_episode_ids": animation_ids,
        "episodes": episodes,
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    validate_manifest(manifest)
    return manifest


def validate_manifest(
    manifest: Mapping[str, object],
    *,
    checkpoint: Path | str | None = None,
) -> None:
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema")
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("manifest protocol version mismatch")
    claimed = manifest.get("manifest_sha256")
    unsigned = {
        key: value
        for key, value in manifest.items()
        if key != "manifest_sha256"
    }
    if claimed != _canonical_sha256(unsigned):
        raise ValueError("manifest self-hash mismatch")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != TOTAL_WORLDS:
        raise ValueError("manifest must contain exactly 100 episodes")
    if _canonical_sha256(episodes) != EXPECTED_PAIRED_EPISODES_SHA256:
        raise ValueError(
            "manifest episodes differ from the paired known-map benchmark"
        )
    ids = [str(episode["episode_id"]) for episode in episodes]
    worlds = [
        str(episode["world"]["world_id"])  # type: ignore[index]
        for episode in episodes
    ]
    if len(set(ids)) != TOTAL_WORLDS or len(set(worlds)) != TOTAL_WORLDS:
        raise ValueError("manifest episode/source identities are not unique")
    ordered_source_material = "\n".join(
        (
            f"{episode['world']['world_id']} "  # type: ignore[index]
            f"{episode['world']['sha256']}"  # type: ignore[index]
        )
        for episode in episodes
    ).encode("utf-8")
    ordered_source_sha256 = hashlib.sha256(
        ordered_source_material
    ).hexdigest()
    if ordered_source_sha256 != EXPECTED_ORDERED_SOURCE_SHA256:
        raise ValueError("manifest does not contain the locked v1 source set")
    agent_counts = Counter(
        int(episode["agent_count"]) for episode in episodes
    )
    expected_agent_counts = Counter(
        AGENT_COUNT_MIN
        + index % (AGENT_COUNT_MAX - AGENT_COUNT_MIN + 1)
        for index in range(TOTAL_WORLDS)
    )
    if agent_counts != expected_agent_counts:
        raise ValueError("manifest has the wrong 7–13 agent distribution")
    if any(
        int(episode["scenario"]["start_min_manhattan_spacing"])  # type: ignore[index]
        < 2
        for episode in episodes
    ):
        raise ValueError("manifest contains insufficiently spaced starts")
    animation_ids = manifest.get("animation_episode_ids")
    if (
        not isinstance(animation_ids, list)
        or animation_ids != list(ANIMATION_EPISODE_IDS)
    ):
        raise ValueError("manifest animation IDs differ from the locked set")
    retained_ids = [
        str(episode["episode_id"])
        for episode in episodes
        if bool(episode["retain_animation_trace"])
    ]
    if retained_ids != list(ANIMATION_EPISODE_IDS):
        raise ValueError("manifest trace-retention flags are not locked")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("manifest runtime contract is missing")
    if runtime.get("threshold_policy") != RUNTIME_THRESHOLD_POLICY:
        raise ValueError("manifest threshold policy mismatch")
    if runtime.get("cause_thresholds") != RUNTIME_CAUSE_THRESHOLDS:
        raise ValueError("manifest runtime thresholds mismatch")
    if runtime.get("controller_cycle_policy") != CONTROLLER_CYCLE_POLICY:
        raise ValueError("manifest controller cycle policy mismatch")
    if runtime.get("controller_policy") != DSTAR_CONTROLLER_POLICY:
        raise ValueError("manifest D* controller policy mismatch")
    if runtime.get("nonmoving_veto_policy") != NONMOVING_VETO_POLICY:
        raise ValueError("manifest nonmoving-veto policy mismatch")
    if runtime.get("initial_obstacle_knowledge") != "empty":
        raise ValueError("D* must begin without obstacle knowledge")
    if runtime.get("initial_obstacle_cells_supplied_to_controller") != []:
        raise ValueError("manifest supplies obstacle cells to D*")
    if (
        runtime.get("obstacle_sender_policy")
        != OBSTACLE_SENDER_RUNTIME_POLICY
    ):
        raise ValueError("manifest obstacle sender policy mismatch")
    if (
        runtime.get("avoid_immediate_backtracking")
        is not AVOID_IMMEDIATE_BACKTRACKING
    ):
        raise ValueError("manifest anti-backtracking policy mismatch")
    selected_animation_episodes = [
        episode
        for episode in episodes
        if episode["episode_id"] in set(animation_ids)
    ]
    animation_divisions = Counter(
        str(episode["division"])
        for episode in selected_animation_episodes
    )
    if animation_divisions != {
        "divided_world_1": 3,
        "divided_world_2": 3,
        "divided_world_3": 4,
    }:
        raise ValueError("animation division distribution is not 3/3/4")
    for division in DIVISIONS:
        group = [
            episode
            for episode in episodes
            if episode["division"] == division
        ]
        expected_count = WORLD_COUNTS_BY_DIVISION[division]
        if len(group) != expected_count:
            raise ValueError(
                f"{division} must contain {expected_count} episodes"
            )
        counts = Counter(
            str(episode["goal_mode"]) for episode in group
        )
        if counts != GOAL_COUNTS_BY_DIVISION[division]:
            raise ValueError(f"{division} has the wrong goal-mode split")
    if checkpoint is not None:
        record = manifest.get("checkpoint")
        if not isinstance(record, Mapping):
            raise ValueError("manifest checkpoint record is missing")
        if sha256_file(checkpoint) != record.get("sha256"):
            raise ValueError("checkpoint differs from manifest lock")


def write_manifest(
    *,
    output_path: Path | str = MANIFEST_PATH,
    data_root: Path | str = DATA_ROOT,
    checkpoint: Path | str = CHECKPOINT_PATH,
) -> dict[str, object]:
    ensure_artifact_directories()
    manifest = build_manifest(
        data_root=data_root,
        checkpoint=checkpoint,
    )
    atomic_write_json(manifest, output_path)
    return manifest


def load_manifest(
    path: Path | str = MANIFEST_PATH,
    *,
    checkpoint: Path | str | None = None,
) -> dict[str, Any]:
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("manifest must be a JSON object")
    result = dict(payload)
    validate_manifest(result, checkpoint=checkpoint)
    return result


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "SELECTION_RANK_VERSION",
    "build_manifest",
    "load_manifest",
    "validate_manifest",
    "write_manifest",
]
