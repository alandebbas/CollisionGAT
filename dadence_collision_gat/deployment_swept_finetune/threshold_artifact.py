"""Lightweight validation for typed controller-threshold artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping


ARTIFACT_SCHEMA_VERSION = "deployment_controller_threshold_candidates_v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"threshold artifact {name} is missing")
    return value


def _threshold(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"threshold artifact {name} must lie in [0, 1]")
    return result


@dataclass(frozen=True)
class TypedThresholdArtifact:
    path: Path
    sha256: str
    source_checkpoint_sha256: str
    agent_threshold: float
    obstacle_threshold: float
    max_agent_false_negatives: int
    dataset_contract_id: str
    dataset_manifest_sha256: str

    def manifest_lock(self) -> dict[str, object]:
        """Return the immutable fields recorded in a benchmark manifest."""

        return {
            "path": str(self.path),
            "filename": self.path.name,
            "sha256": self.sha256,
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "agent_threshold": self.agent_threshold,
            "obstacle_threshold": self.obstacle_threshold,
            "max_agent_false_negatives": self.max_agent_false_negatives,
            "dataset_contract_id": self.dataset_contract_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
        }


def load_typed_threshold_artifact(
    artifact_path: Path | str,
    *,
    expected_checkpoint_sha256: str | None = None,
) -> TypedThresholdArtifact:
    """Validate one calibration-only typed-threshold candidate artifact."""

    path = Path(artifact_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"threshold artifact is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("threshold artifact must contain a JSON object")
    if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError("threshold artifact schema mismatch")
    if payload.get("status") != "complete":
        raise ValueError("threshold artifact is not complete")

    source = _mapping(payload.get("source_checkpoint"), "source checkpoint")
    source_sha = str(source.get("sha256", ""))
    if len(source_sha) != 64 or any(
        character not in "0123456789abcdef" for character in source_sha
    ):
        raise ValueError("threshold artifact checkpoint SHA-256 is invalid")
    if (
        expected_checkpoint_sha256 is not None
        and source_sha != str(expected_checkpoint_sha256)
    ):
        raise ValueError("threshold artifact was derived from another checkpoint")

    candidate = _mapping(
        payload.get("controller_development_candidate"),
        "controller development candidate",
    )
    if candidate.get("runtime_inference_mode") != "agent_only_or_obstacle_only":
        raise ValueError("threshold artifact typed runtime mode mismatch")
    agent = _mapping(candidate.get("agent"), "agent candidate")
    obstacle = _mapping(candidate.get("obstacle"), "obstacle candidate")
    agent_threshold = _threshold(agent.get("threshold"), "agent threshold")
    obstacle_threshold = _threshold(
        obstacle.get("threshold"), "obstacle threshold"
    )
    agent_calibration = _mapping(
        agent.get("calibration"), "agent calibration report"
    )
    obstacle_calibration = _mapping(
        obstacle.get("calibration"), "obstacle calibration report"
    )
    allowance = int(agent_calibration.get("max_false_negatives", -1))
    false_negatives = int(agent_calibration.get("fn", allowance + 1))
    if allowance < 0 or false_negatives < 0 or false_negatives > allowance:
        raise ValueError("threshold artifact agent FN allowance is invalid")
    if not math.isclose(
        agent_threshold,
        _threshold(agent_calibration.get("threshold"), "agent report threshold"),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError("threshold artifact agent threshold/report mismatch")
    if int(obstacle_calibration.get("fn", -1)) != 0:
        raise ValueError("threshold artifact obstacle threshold is not zero-FN")
    if not math.isclose(
        obstacle_threshold,
        _threshold(
            obstacle_calibration.get("threshold"),
            "obstacle report threshold",
        ),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError("threshold artifact obstacle threshold/report mismatch")
    if obstacle.get("policy") != "retain_checkpoint_zero_false_negative_threshold":
        raise ValueError("threshold artifact obstacle policy mismatch")

    checkpoint_calibration = _mapping(
        payload.get("checkpoint_zero_false_negative_calibration"),
        "checkpoint calibration",
    )
    checkpoint_thresholds = _mapping(
        checkpoint_calibration.get("thresholds"),
        "checkpoint thresholds",
    )
    if not math.isclose(
        obstacle_threshold,
        _threshold(
            checkpoint_thresholds.get("obstacle"),
            "checkpoint obstacle threshold",
        ),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError("threshold artifact changed the obstacle threshold")

    usage = _mapping(payload.get("data_usage"), "data usage")
    expected_usage = {
        "training_split_used": False,
        "validation_split_used": False,
        "calibration_split_used": True,
        "sealed_test_split_used": False,
        "controller_benchmark_used": False,
    }
    if any(usage.get(key) is not value for key, value in expected_usage.items()):
        raise ValueError("threshold artifact data usage is incompatible")

    dataset = _mapping(payload.get("dataset"), "dataset provenance")
    if dataset.get("generated_splits") != ["calibration"]:
        raise ValueError("threshold artifact generated non-calibration splits")
    if dataset.get("non_calibration_groups_generated") is not False:
        raise ValueError("threshold artifact generated non-calibration groups")
    dataset_contract_id = str(dataset.get("contract_id", ""))
    dataset_manifest_sha = str(dataset.get("manifest_sha256", ""))
    if not dataset_contract_id or len(dataset_manifest_sha) != 64:
        raise ValueError("threshold artifact dataset provenance is incomplete")

    return TypedThresholdArtifact(
        path=path,
        sha256=_sha256_file(path),
        source_checkpoint_sha256=source_sha,
        agent_threshold=agent_threshold,
        obstacle_threshold=obstacle_threshold,
        max_agent_false_negatives=allowance,
        dataset_contract_id=dataset_contract_id,
        dataset_manifest_sha256=dataset_manifest_sha,
    )


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "TypedThresholdArtifact",
    "load_typed_threshold_artifact",
]
