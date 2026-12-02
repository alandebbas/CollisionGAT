"""Strict checkpoint I/O for the scaled dense raw-five collision GAT.

Tensor shapes alone are not a sufficient checkpoint contract.  This module
also fixes the five feature names and order, the grid-centered ``/ 50``
coordinate convention, dense four-head attention, graph semantics, and
dataset schema.  The top-k challenger and the former unscaled checkpoint are
therefore intentionally incompatible.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import torch

from discrete_dstar_gat_raw5.model import (
    HEAD_DIM,
    HIDDEN_DIM,
    INPUT_DIM,
    NODE_FEATURES,
    NUM_HEADS,
)

from .config import (
    COORDINATE_FRAME,
    COORDINATE_SCALE,
    COORDINATE_SCALING,
    GRAPH_CONTRACT,
    MESSAGE_MODES,
)
from .dataset import DATASET_SCHEMA_VERSION
from .model import DENSE_MODEL_TYPE, ScaledDenseRaw5GAT


CHECKPOINT_FORMAT_VERSION = 1


def _validated_threshold(value: object, *, name: str) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must be a finite number within [0, 1]"
        ) from error
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"{name} must be a finite number within [0, 1], got {value!r}"
        )
    return threshold


def resolve_decision_threshold(
    payload: Mapping[str, object],
    override: float | None = None,
) -> float:
    """Resolve a diagnostic override or the stored calibrated threshold."""

    value = (
        override
        if override is not None
        else payload.get(
            "decision_threshold",
            payload.get("threshold", 0.5),
        )
    )
    return _validated_threshold(value, name="decision threshold")


def _validate_state_dict(value: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("model_state_dict must be a non-empty mapping")
    for key, tensor in value.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(
                "model_state_dict must map string names to tensors"
            )
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(
                f"model_state_dict contains a non-finite tensor: {key}"
            )
    return value  # type: ignore[return-value]


def _validate_dataset_contract(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("dataset_contract must be a mapping")
    if value.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(
            "Scaled checkpoint dataset schema does not match this package"
        )
    return value


def validate_scaled_payload(payload: Mapping[str, object]) -> None:
    """Reject any checkpoint outside the scaled dense raw-five contract."""

    expected = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_type": DENSE_MODEL_TYPE,
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_heads": NUM_HEADS,
        "head_dim": HEAD_DIM,
        "uses_engineered_pair_features": False,
        "node_features": list(NODE_FEATURES),
        "coordinate_frame": COORDINATE_FRAME,
        "coordinate_scaling": COORDINATE_SCALING,
        "coordinate_scale": COORDINATE_SCALE,
        "obstacle_type_encoding": "binary_is_obstacle",
        "attention_support": "dense",
        "graph_contract": GRAPH_CONTRACT,
        "message_modes": list(MESSAGE_MODES),
    }
    for key, expected_value in expected.items():
        actual = payload.get(key)
        if actual != expected_value:
            raise ValueError(
                f"Scaled raw-five checkpoint contract mismatch for {key!r}: "
                f"expected {expected_value!r}, got {actual!r}"
            )

    dropout = payload.get("dropout")
    try:
        dropout_value = float(dropout)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid checkpoint dropout: {dropout!r}") from error
    if not math.isfinite(dropout_value) or not 0.0 <= dropout_value < 1.0:
        raise ValueError(f"Invalid checkpoint dropout: {dropout!r}")

    _validate_dataset_contract(payload.get("dataset_contract"))
    _validate_state_dict(payload.get("model_state_dict"))

    threshold = resolve_decision_threshold(payload)
    if "threshold" in payload and "decision_threshold" in payload:
        alias = _validated_threshold(
            payload["threshold"],
            name="threshold",
        )
        if not math.isclose(
            threshold,
            alias,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "threshold and decision_threshold disagree in checkpoint"
            )

    cause_thresholds = payload.get("cause_thresholds")
    if cause_thresholds is not None:
        if (
            not isinstance(cause_thresholds, Mapping)
            or set(cause_thresholds) != set(MESSAGE_MODES)
        ):
            raise ValueError(
                "cause_thresholds must contain exactly the three message modes"
            )
        for mode in MESSAGE_MODES:
            _validated_threshold(
                cause_thresholds[mode],
                name=f"{mode} threshold",
            )


def validate_promoted_payload(payload: Mapping[str, object]) -> None:
    """Require a passed promotion gate and all deployed thresholds."""

    validate_scaled_payload(payload)
    gate = payload.get("promotion_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ValueError(
            "Scaled checkpoint did not pass its promotion gate; set "
            "require_promoted=False only for an explicit diagnostic ablation"
        )
    thresholds = payload.get("cause_thresholds")
    if (
        not isinstance(thresholds, Mapping)
        or set(thresholds) != set(MESSAGE_MODES)
    ):
        raise ValueError(
            "A promoted checkpoint must store exactly the full, agents_only, "
            "and obstacles_only thresholds"
        )
    for mode in MESSAGE_MODES:
        _validated_threshold(
            thresholds[mode],
            name=f"stored {mode} threshold",
        )


def validate_scaled_checkpoint_payload(
    payload: Mapping[str, object],
    *,
    require_promoted: bool = True,
) -> None:
    """Validate the public checkpoint contract without loading model weights."""

    if require_promoted:
        validate_promoted_payload(payload)
    else:
        validate_scaled_payload(payload)


def load_payload(
    path: Path | str,
    device: torch.device,
    *,
    require_promoted: bool = True,
) -> Dict[str, Any]:
    """Load tensor-only checkpoint content and validate its full contract."""

    source = Path(path)
    payload = torch.load(
        source,
        map_location=device,
        weights_only=True,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a dictionary: {source}")
    if require_promoted:
        validate_promoted_payload(payload)
    else:
        validate_scaled_payload(payload)
    return payload


def load_scaled_checkpoint(
    path: Path | str,
    device: torch.device | None = None,
    *,
    require_promoted: bool = True,
) -> Tuple[ScaledDenseRaw5GAT, Dict[str, Any]]:
    """Load a strict scaled dense checkpoint with exact tensor matching."""

    target_device = device or torch.device("cpu")
    payload = load_payload(
        path,
        target_device,
        require_promoted=require_promoted,
    )
    model = ScaledDenseRaw5GAT(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_heads=int(payload["num_heads"]),
        dropout=float(payload["dropout"]),
    ).to(target_device)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"Checkpoint tensors do not match the scaled dense MH4 model: "
            f"{Path(path)}"
        ) from error
    model.eval()
    return model, payload


def _merge_dataset_contract(
    metadata: Mapping[str, Any],
) -> Dict[str, object]:
    raw = metadata.get("dataset_contract", {})
    if not isinstance(raw, Mapping):
        raise ValueError("metadata dataset_contract must be a mapping")
    result = dict(raw)
    existing = result.get("schema_version")
    if existing is not None and existing != DATASET_SCHEMA_VERSION:
        raise ValueError(
            "metadata cannot override the large-world dataset schema"
        )
    result["schema_version"] = DATASET_SCHEMA_VERSION
    return result


def serialize_scaled_checkpoint(
    model: ScaledDenseRaw5GAT,
    metadata: Mapping[str, Any] | None = None,
) -> Tuple[Dict[str, Any], bytes]:
    """Build strict payload bytes without prematurely publishing a path."""

    # CountRobustTopKRaw5GAT is a subclass, so an exact type check is
    # intentional: this release boundary accepts only the dense model.
    if type(model) is not ScaledDenseRaw5GAT:
        raise TypeError("model must be exactly ScaledDenseRaw5GAT")
    metadata_dict = dict(metadata or {})
    if "model_state_dict" in metadata_dict:
        raise ValueError("metadata cannot replace model_state_dict")

    architecture = model.architecture_metadata()
    protected = {
        **architecture,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "graph_contract": GRAPH_CONTRACT,
        "message_modes": list(MESSAGE_MODES),
    }
    for key, expected_value in protected.items():
        if key in metadata_dict and metadata_dict[key] != expected_value:
            raise ValueError(
                f"metadata cannot override contract field {key!r}: "
                f"{metadata_dict[key]!r} != {expected_value!r}"
            )

    threshold = resolve_decision_threshold(metadata_dict)
    if "threshold" in metadata_dict and "decision_threshold" in metadata_dict:
        alias = _validated_threshold(
            metadata_dict["threshold"],
            name="threshold",
        )
        if not math.isclose(
            threshold,
            alias,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "metadata threshold and decision_threshold must agree"
            )

    payload: Dict[str, Any] = {
        **metadata_dict,
        **protected,
        "dataset_contract": _merge_dataset_contract(metadata_dict),
        "threshold": threshold,
        "decision_threshold": threshold,
        "model_state_dict": model.state_dict(),
    }
    validate_scaled_payload(payload)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return payload, buffer.getvalue()


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_checkpoint_bytes(
    path: Path | str,
    serialized: bytes,
) -> Path:
    """Atomically publish already-serialized checkpoint bytes."""

    if not isinstance(serialized, bytes) or not serialized:
        raise ValueError("serialized checkpoint must be non-empty bytes")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, output)
        temporary_name = None
        _fsync_directory(output.parent)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return output


def save_scaled_checkpoint(
    path: Path | str,
    model: ScaledDenseRaw5GAT,
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Serialize and atomically save one scaled dense checkpoint."""

    payload, serialized = serialize_scaled_checkpoint(model, metadata)
    write_checkpoint_bytes(path, serialized)
    return payload


# Short aliases for callers already scoped to this package.
load_checkpoint = load_scaled_checkpoint
save_checkpoint = save_scaled_checkpoint
load_largeworld_checkpoint = load_scaled_checkpoint
save_largeworld_checkpoint = save_scaled_checkpoint


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "load_checkpoint",
    "load_largeworld_checkpoint",
    "load_payload",
    "load_scaled_checkpoint",
    "resolve_decision_threshold",
    "save_checkpoint",
    "save_largeworld_checkpoint",
    "save_scaled_checkpoint",
    "serialize_scaled_checkpoint",
    "validate_promoted_payload",
    "validate_scaled_checkpoint_payload",
    "validate_scaled_payload",
    "write_checkpoint_bytes",
]
