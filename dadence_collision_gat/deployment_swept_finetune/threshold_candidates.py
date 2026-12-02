"""Deterministic controller-threshold candidates from calibration data only.

This module intentionally reconstructs only the world groups assigned to the
calibration split recorded by a completed fine-tuning run.  It neither builds
nor evaluates validation, training, test, or controller-benchmark scenes.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import torch

from .contracts import DATASET_CONTRACT_ID, GRAPH_CONTRACT_ID, VIEWS
from .data import (
    DatasetConfig,
    SplitFractions,
    _build_world,
    _scene_payload,
    _scenes_for_world,
    _sha256,
)
from .graph import GraphSample, build_graph
from .threshold_artifact import ARTIFACT_SCHEMA_VERSION
from .training import (
    bounded_false_negative_threshold,
    collect_outputs,
    f2_optimal_threshold,
    load_source_checkpoint,
    sha256_file,
    zero_false_negative_threshold,
)


AGENT_FALSE_NEGATIVE_FRONTIER = (0, 1, 2, 5, 10)


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _verify_manifest(manifest: Mapping[str, object]) -> None:
    recorded = str(manifest.get("manifest_sha256", ""))
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    actual = hashlib.sha256(_canonical_json(unhashed).encode("utf-8")).hexdigest()
    if not recorded or recorded != actual:
        raise ValueError("dataset manifest SHA-256 is missing or invalid")


def _dataset_config(payload: Mapping[str, object]) -> DatasetConfig:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint metadata is missing")
    raw = metadata.get("dataset_config")
    if not isinstance(raw, Mapping):
        raise ValueError("checkpoint dataset_config is missing")
    raw_fractions = raw.get("fractions")
    if not isinstance(raw_fractions, Mapping):
        raise ValueError("checkpoint split fractions are missing")
    fractions = SplitFractions(
        train=float(raw_fractions["train"]),
        validation=float(raw_fractions["validation"]),
        calibration=float(raw_fractions["calibration"]),
        test=float(raw_fractions["test"]),
    )
    fractions.validate()
    return DatasetConfig(
        world_groups=int(raw["world_groups"]),
        proposals_per_group=int(raw["proposals_per_group"]),
        data_seed=int(raw["data_seed"]),
        split_seed=int(raw["split_seed"]),
        fractions=fractions,
    )


def _calibration_graphs(
    manifest: Mapping[str, object],
    config: DatasetConfig,
) -> tuple[list[GraphSample], list[str], list[str]]:
    records = manifest.get("groups")
    if not isinstance(records, list):
        raise ValueError("dataset manifest group records are missing")
    calibration_records = [
        record
        for record in records
        if isinstance(record, Mapping) and record.get("split") == "calibration"
    ]
    if not calibration_records:
        raise ValueError("dataset manifest has no calibration groups")

    graphs: list[GraphSample] = []
    group_ids: list[str] = []
    scene_hashes: list[str] = []
    for record in calibration_records:
        group_id = str(record["group_id"])
        prefix = "deployment-world-"
        if not group_id.startswith(prefix):
            raise ValueError(f"unsupported calibration group id: {group_id}")
        index = int(group_id.removeprefix(prefix))
        world = _build_world(index, config)
        if world.group_id != group_id:
            raise AssertionError("regenerated calibration group id drift")
        scenes = _scenes_for_world(world, config.proposals_per_group)
        regenerated_hashes = [_sha256(_scene_payload(scene)) for scene in scenes]
        recorded_hashes = [str(value) for value in record.get("scene_sha256", [])]
        if regenerated_hashes != recorded_hashes:
            raise ValueError(
                f"regenerated calibration scenes drifted for {group_id}"
            )
        graphs.extend(build_graph(scene) for scene in scenes)
        group_ids.append(group_id)
        scene_hashes.extend(regenerated_hashes)
    return graphs, group_ids, scene_hashes


def _outputs_sha256(
    outputs: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> str:
    digest = hashlib.sha256()
    for view in VIEWS:
        probabilities, labels = outputs[view]
        digest.update(view.encode("utf-8") + b"\0")
        digest.update(probabilities.detach().cpu().contiguous().numpy().tobytes())
        digest.update(labels.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def derive_threshold_candidates(
    checkpoint_path: Path,
    output_path: Path,
    *,
    dataset_manifest_path: Path | None = None,
    max_agent_false_negatives: int = 1,
    batch_size: int = 64,
    num_threads: int = 4,
    device_name: str = "cpu",
) -> dict[str, object]:
    """Record a relaxed agent threshold without touching sealed data.

    The obstacle threshold remains the checkpoint's zero-false-negative
    calibration threshold.  The derived agent threshold is intended only as a
    controller-development candidate; it does not replace the checkpoint's
    primary calibrated thresholds.
    """

    checkpoint = checkpoint_path.expanduser().resolve(strict=True)
    destination = output_path.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite threshold artifact: {destination}")

    torch.set_num_threads(int(num_threads))
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    model, checkpoint_payload = load_source_checkpoint(checkpoint, device)
    metadata = checkpoint_payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint metadata is missing")
    config = _dataset_config(checkpoint_payload)

    if dataset_manifest_path is None:
        manifest_name = str(metadata.get("dataset_manifest", "dataset_manifest.json"))
        manifest_path = checkpoint.parent / manifest_name
    else:
        manifest_path = dataset_manifest_path.expanduser().resolve(strict=True)
    manifest_path = manifest_path.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("dataset manifest must contain an object")
    _verify_manifest(manifest)

    expected_manifest_sha = str(metadata.get("dataset_manifest_sha256", ""))
    if manifest.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError("checkpoint and dataset manifest SHA-256 disagree")
    if manifest.get("dataset_contract_id") != metadata.get("dataset_contract_id"):
        raise ValueError("checkpoint and dataset manifest contracts disagree")
    if manifest.get("dataset_contract_id") != DATASET_CONTRACT_ID:
        raise ValueError("dataset manifest does not match the active v5 contract")
    if manifest.get("graph_contract_id") != GRAPH_CONTRACT_ID:
        raise ValueError("dataset manifest graph contract mismatch")
    if manifest.get("config") != {
        **asdict(config),
        "fractions": asdict(config.fractions),
    }:
        raise ValueError("checkpoint and dataset manifest configurations disagree")

    graphs, group_ids, scene_hashes = _calibration_graphs(manifest, config)
    outputs = collect_outputs(model, graphs, int(batch_size), device)
    checkpoint_thresholds = checkpoint_payload.get("thresholds")
    if not isinstance(checkpoint_thresholds, Mapping):
        raise ValueError("checkpoint thresholds are missing")

    zero_fn_reports: dict[str, object] = {}
    for view in VIEWS:
        threshold, report = zero_false_negative_threshold(*outputs[view])
        recorded = float(checkpoint_thresholds[view])
        if not math.isclose(threshold, recorded, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(
                f"reconstructed {view} calibration threshold does not match "
                "the checkpoint"
            )
        zero_fn_reports[view] = report

    relaxed_agent_threshold, relaxed_agent_report = (
        bounded_false_negative_threshold(
            *outputs["agent"],
            max_false_negatives=int(max_agent_false_negatives),
        )
    )
    agent_frontier: dict[str, object] = {}
    for allowance in AGENT_FALSE_NEGATIVE_FRONTIER:
        threshold, report = bounded_false_negative_threshold(
            *outputs["agent"],
            max_false_negatives=allowance,
        )
        agent_frontier[f"max_fn_{allowance}"] = {
            "threshold": threshold,
            "calibration": report,
        }
    f2_threshold, f2_report = f2_optimal_threshold(*outputs["agent"])
    agent_frontier["f2_optimal"] = {
        "threshold": f2_threshold,
        "calibration": f2_report,
    }
    artifact: dict[str, object] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "complete",
        "source_checkpoint": {
            "filename": checkpoint.name,
            "path_recorded_for_provenance_only": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "dataset": {
            "contract_id": manifest["dataset_contract_id"],
            "graph_contract_id": manifest["graph_contract_id"],
            "generator_version": manifest["generator_version"],
            "manifest_path_recorded_for_provenance_only": str(manifest_path),
            "manifest_sha256": manifest["manifest_sha256"],
            "calibration_group_count": len(group_ids),
            "calibration_graph_count": len(graphs),
            "calibration_group_ids": group_ids,
            "calibration_scene_hashes_sha256": hashlib.sha256(
                "\0".join(scene_hashes).encode("utf-8")
            ).hexdigest(),
            "calibration_outputs_sha256": _outputs_sha256(outputs),
            "generated_splits": ["calibration"],
            "non_calibration_groups_generated": False,
        },
        "checkpoint_zero_false_negative_calibration": {
            "thresholds": {
                view: float(checkpoint_thresholds[view]) for view in VIEWS
            },
            "views": zero_fn_reports,
        },
        "controller_development_candidate": {
            "runtime_inference_mode": "agent_only_or_obstacle_only",
            "agent": {
                "threshold": relaxed_agent_threshold,
                "calibration": relaxed_agent_report,
            },
            "obstacle": {
                "threshold": float(checkpoint_thresholds["obstacle"]),
                "calibration": zero_fn_reports["obstacle"],
                "policy": "retain_checkpoint_zero_false_negative_threshold",
            },
        },
        "agent_threshold_frontier": {
            "policy": (
                "predeclared_calibration_only_max_fn_0_1_2_5_10_and_f2_optimal"
            ),
            "predeclared_before_controller_evaluation": True,
            "obstacle_threshold_policy": (
                "retain_checkpoint_zero_false_negative_threshold"
            ),
            "obstacle_threshold": float(checkpoint_thresholds["obstacle"]),
            "candidates": agent_frontier,
        },
        "data_usage": {
            "training_split_used": False,
            "validation_split_used": False,
            "calibration_split_used": True,
            "sealed_test_split_used": False,
            "controller_benchmark_used": False,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return artifact


__all__ = [
    "AGENT_FALSE_NEGATIVE_FRONTIER",
    "ARTIFACT_SCHEMA_VERSION",
    "derive_threshold_candidates",
]
