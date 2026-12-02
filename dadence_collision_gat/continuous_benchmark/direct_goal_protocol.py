"""Training-disjoint DirectToGoal protocol for the continuous 100-world test.

The checkpoint is frozen before this protocol is built.  To avoid reusing the
ten controller episodes that supplied final fine-tuning proposals, the
synthetic suite uses new deterministic indices 50--99 and the PNG suite skips
the first five SHA-ranked Divided World 1 maps.  No model score or controller
outcome participates in selection.  Protocol v3 keeps the strict v2 veto, then
lets a blocked agent try a fixed map-free detour heading at the next timestamp.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Mapping

from ..deployment_swept_finetune.threshold_artifact import (
    load_typed_threshold_artifact,
)
from .protocol import (
    ARRIVAL_SEMANTICS,
    CHECKPOINT_CONTRACTS,
    COORDINATE_CONVENTION,
    DIRECT_GOAL_PROTOCOL_VERSION,
    DIVIDED_EPISODES,
    SCHEMA_VERSION,
    SYNTHETIC_EPISODES,
    ScenarioRecord,
    _build_divided_scenario,
    _build_synthetic_scenario,
    _canonical_sha256,
    _discover_divided_worlds,
    _selection_rank,
    _sha256_file,
    _suite_balance,
)


DIRECT_GOAL_GENERATOR_VERSION = "training_disjoint_direct_goal_transform_v3"
SYNTHETIC_INDEX_START = 50
DIVIDED_DEVELOPMENT_MAPS_SKIPPED = 5
DIRECT_GOAL_MAX_TIMESTEPS = 240
STRICT_WARNING_RESOLUTION = "sticky_hold_no_repair_no_readmission_v1"
DETOUR_WARNING_RESOLUTION = "sticky_hold_next_timestamp_detour_v1"
DETOUR_ANGLES_DEGREES = (30.0, 60.0, 90.0, -30.0, -60.0, -90.0)


def _as_direct_goal_record(record: ScenarioRecord) -> ScenarioRecord:
    payload = record.as_dict()
    source_scenario_sha256 = str(payload.pop("scenario_sha256"))
    payload["protocol_version"] = DIRECT_GOAL_PROTOCOL_VERSION
    payload["episode_id"] = f"direct_{payload['episode_id']}"
    payload["proposal_mode"] = "direct_goal"
    payload["max_timesteps"] = DIRECT_GOAL_MAX_TIMESTEPS
    payload["max_repair_attempts"] = 0
    payload["warning_resolution"] = DETOUR_WARNING_RESOLUTION
    payload["candidate_repair_enabled"] = False
    payload["same_timestamp_readmission"] = False
    payload["next_timestamp_detour_enabled"] = True
    payload["detour_angles_degrees"] = list(DETOUR_ANGLES_DEGREES)
    payload["controller_target"] = "assigned_goal"
    payload["scenario_transform_version"] = DIRECT_GOAL_GENERATOR_VERSION
    payload["source_waypoint_scenario_sha256"] = source_scenario_sha256
    payload.pop("planned_waypoints", None)
    payload.pop("route_validation", None)
    return ScenarioRecord.from_payload(payload)


def build_direct_goal_manifest(
    data_root: Path | str,
    checkpoint_path: Path | str,
    *,
    checkpoint_contract: str = "swept_raw7",
    typed_threshold_artifact: Path | str | None = None,
    swept_aabb_broad_phase: bool = True,
) -> dict[str, object]:
    """Build the locked training-disjoint 50+50 DirectToGoal test manifest."""

    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint is not a file: {checkpoint}")
    if checkpoint_contract not in CHECKPOINT_CONTRACTS:
        raise ValueError(f"unsupported checkpoint contract: {checkpoint_contract}")
    if checkpoint_contract not in {"swept_raw7", "swept_typed_raw7"}:
        raise ValueError("DirectToGoal final test requires a swept checkpoint")
    if not swept_aabb_broad_phase:
        raise ValueError("DirectToGoal final test locks the swept-AABB graph")
    if typed_threshold_artifact is not None and checkpoint_contract != "swept_typed_raw7":
        raise ValueError("typed threshold artifacts require swept_typed_raw7")

    checkpoint_sha256 = _sha256_file(checkpoint)
    threshold_lock = None
    if typed_threshold_artifact is not None:
        threshold_lock = load_typed_threshold_artifact(
            typed_threshold_artifact,
            expected_checkpoint_sha256=checkpoint_sha256,
        ).manifest_lock()

    synthetic_records = [
        _as_direct_goal_record(_build_synthetic_scenario(index))
        for index in range(
            SYNTHETIC_INDEX_START,
            SYNTHETIC_INDEX_START + SYNTHETIC_EPISODES,
        )
    ]

    source_pool = _discover_divided_worlds(data_root)
    ranked_worlds = sorted(
        source_pool,
        key=lambda world: (_selection_rank(world), world.source_relative_path),
    )
    selected_worlds = ranked_worlds[
        DIVIDED_DEVELOPMENT_MAPS_SKIPPED:
        DIVIDED_DEVELOPMENT_MAPS_SKIPPED + DIVIDED_EPISODES
    ]
    if len(selected_worlds) != DIVIDED_EPISODES:
        raise ValueError(
            "Divided World 1 requires at least 55 valid PNGs so five "
            "development maps can be excluded"
        )
    divided_records = [
        _as_direct_goal_record(_build_divided_scenario(index, world))
        for index, world in enumerate(
            selected_worlds,
            start=SYNTHETIC_INDEX_START,
        )
    ]

    synthetic = [record.as_dict() for record in synthetic_records]
    divided = [record.as_dict() for record in divided_records]
    episodes = synthetic + divided
    source_pool_identity = _canonical_sha256(
        [
            [world.source_relative_path, world.source_sha256]
            for world in sorted(
                source_pool,
                key=lambda item: item.source_relative_path,
            )
        ]
    )
    skipped_paths = [
        world.source_relative_path
        for world in ranked_worlds[:DIVIDED_DEVELOPMENT_MAPS_SKIPPED]
    ]
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": DIRECT_GOAL_PROTOCOL_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "arrival_semantics": ARRIVAL_SEMANTICS,
        "selection": {
            "frozen_before_model_execution": True,
            "uses_model_outputs": False,
            "uses_controller_outcomes": False,
            "controller_proposal_mode": "direct_goal",
            "synthetic_episode_indices": [50, 99],
            "synthetic_indices_used_for_final_finetuning": [0, 4],
            "divided_source_pool_count": len(source_pool),
            "divided_source_pool_identity_sha256": source_pool_identity,
            "divided_rank_offset": DIVIDED_DEVELOPMENT_MAPS_SKIPPED,
            "divided_development_maps_skipped": skipped_paths,
            "divided_selected_without_replacement": True,
            "scenario_transform_version": DIRECT_GOAL_GENERATOR_VERSION,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "filename": checkpoint.name,
            "sha256": checkpoint_sha256,
            "runtime_contract": checkpoint_contract,
            "runtime_options": {"swept_aabb_broad_phase": True},
            **(
                {"typed_threshold_artifact": threshold_lock}
                if threshold_lock is not None
                else {}
            ),
        },
        "suite_summary": {
            "synthetic_squares": _suite_balance(synthetic),
            "divided_world_1": {
                **_suite_balance(divided),
                "source_range_counts": {
                    key: value
                    for key, value in sorted(
                        Counter(
                            Path(str(record["source_relative_path"])).parent.name
                            for record in divided
                        ).items()
                    )
                },
            },
            "total_episodes": len(episodes),
        },
        "episodes": episodes,
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    return manifest


__all__ = [
    "DETOUR_ANGLES_DEGREES",
    "DETOUR_WARNING_RESOLUTION",
    "DIRECT_GOAL_GENERATOR_VERSION",
    "DIRECT_GOAL_MAX_TIMESTEPS",
    "STRICT_WARNING_RESOLUTION",
    "build_direct_goal_manifest",
]
