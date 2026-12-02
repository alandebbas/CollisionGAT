"""Strict checkpoint I/O that rejects legacy endpoint-model contracts."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Mapping

import torch

from .contracts import (
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    VIEWS,
)
from .model import SweptCollisionGAT, count_parameters


CANONICAL_ARCHITECTURE = {
    "input_dim": 7,
    "hidden_dim": 64,
    "num_heads": 4,
    "head_dim": 16,
    "dropout": 0.10,
}
CANONICAL_PARAMETER_COUNT = 29_381


def _validate_model_architecture(model: SweptCollisionGAT) -> None:
    metadata = model.metadata()
    for key, expected in CANONICAL_ARCHITECTURE.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Cannot stamp the canonical MH4 contract: {key} must be "
                f"{expected!r}, got {metadata.get(key)!r}"
            )
    actual_parameters = count_parameters(model)
    if actual_parameters != CANONICAL_PARAMETER_COUNT:
        raise ValueError(
            f"Cannot stamp the canonical MH4 contract: expected "
            f"{CANONICAL_PARAMETER_COUNT} parameters, got {actual_parameters}"
        )


def _validate_thresholds(thresholds: Mapping[str, float]) -> None:
    if set(thresholds) != set(VIEWS):
        raise ValueError(
            f"Checkpoint thresholds must have exactly the keys {set(VIEWS)!r}"
        )
    for view in VIEWS:
        try:
            value = float(thresholds[view])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Threshold for {view!r} must be numeric") from error
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Threshold for {view!r} must be finite and in [0,1], got {value!r}"
            )


def checkpoint_payload(
    model: SweptCollisionGAT,
    thresholds: Mapping[str, float],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_model_architecture(model)
    _validate_thresholds(thresholds)
    return {
        "model_contract_id": MODEL_CONTRACT_ID,
        "graph_contract_id": GRAPH_CONTRACT_ID,
        "geometry_contract_id": GEOMETRY_CONTRACT_ID,
        "feature_names": list(FEATURE_NAMES),
        "architecture": model.metadata(),
        "state_dict": model.state_dict(),
        "thresholds": dict(thresholds),
        "metadata": dict(metadata),
    }


def save_checkpoint(
    path: Path,
    model: SweptCollisionGAT,
    thresholds: Mapping[str, float],
    metadata: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(model, thresholds, metadata), temporary)
    temporary.replace(path)


def _validate_payload(payload: Mapping[str, Any]) -> None:
    expected = {
        "model_contract_id": MODEL_CONTRACT_ID,
        "graph_contract_id": GRAPH_CONTRACT_ID,
        "geometry_contract_id": GEOMETRY_CONTRACT_ID,
        "feature_names": list(FEATURE_NAMES),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"Checkpoint {key} mismatch: expected {value!r}, got {payload.get(key)!r}. "
                "Legacy endpoint raw7 checkpoints are intentionally incompatible."
            )
    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, Mapping):
        raise ValueError("Checkpoint threshold mapping is missing")
    _validate_thresholds(thresholds)
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("Checkpoint architecture metadata is missing")
    for key, expected_value in CANONICAL_ARCHITECTURE.items():
        if architecture.get(key) != expected_value:
            raise ValueError(
                f"Checkpoint is not the canonical MH4 architecture: {key} "
                f"must be {expected_value!r}, got {architecture.get(key)!r}"
            )


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[SweptCollisionGAT, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must contain a mapping")
    _validate_payload(payload)
    architecture = payload["architecture"]
    model = SweptCollisionGAT(
        input_dim=int(architecture["input_dim"]),
        hidden_dim=int(architecture["hidden_dim"]),
        num_heads=int(architecture["num_heads"]),
        dropout=float(architecture["dropout"]),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    _validate_model_architecture(model)
    model.to(device)
    return model, dict(payload)
