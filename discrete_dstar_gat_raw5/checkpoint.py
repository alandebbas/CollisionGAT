"""Strict checkpoint I/O for the discrete raw-five MH4 collision GAT.

The coordinate-frame identifier is architecture-critical.  In particular,
weights trained with the former entity-centroid preprocessing are rejected
even though their tensor shapes match the fixed-grid model.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import torch

from .model import (
    COORDINATE_FRAME,
    COORDINATE_SCALING,
    HEAD_DIM,
    HIDDEN_DIM,
    INPUT_DIM,
    MODEL_TYPE,
    NODE_FEATURES,
    NUM_HEADS,
    MultiHeadPairwiseAttentionGAT,
)


def _validated_threshold(value: object, *, name: str) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number within [0, 1]") from error
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"{name} must be a finite number within [0, 1], got {value!r}"
        )
    return threshold


def resolve_decision_threshold(
    payload: Mapping[str, object],
    override: float | None = None,
) -> float:
    """Resolve an override or the calibrated threshold stored in a payload."""

    value = (
        override
        if override is not None
        else payload.get(
            "decision_threshold",
            payload.get("threshold", 0.50),
        )
    )
    return _validated_threshold(value, name="decision threshold")


def load_payload(
    path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    payload = torch.load(
        Path(path),
        map_location=device,
        weights_only=True,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a dictionary: {path}")
    if "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint has no model_state_dict: {path}")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError(f"model_state_dict must be a mapping: {path}")
    return payload


def validate_raw5_payload(payload: Mapping[str, object]) -> None:
    """Reject checkpoints that do not exactly match the raw-five contract.

    This includes an exact coordinate-frame match, preventing silent reuse of
    shape-compatible weights trained under input-dependent centering.
    """

    expected = {
        "model_type": MODEL_TYPE,
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_heads": NUM_HEADS,
        "head_dim": HEAD_DIM,
        "uses_engineered_pair_features": False,
        "node_features": list(NODE_FEATURES),
        "coordinate_frame": COORDINATE_FRAME,
        "coordinate_scaling": COORDINATE_SCALING,
        "obstacle_type_encoding": "binary_is_obstacle",
    }
    for key, expected_value in expected.items():
        actual = payload.get(key)
        if actual != expected_value:
            raise ValueError(
                f"Raw-five checkpoint contract mismatch for {key!r}: "
                f"expected {expected_value!r}, got {actual!r}"
            )

    dropout = payload.get("dropout")
    try:
        dropout_value = float(dropout)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Raw-five checkpoint has invalid dropout: {dropout!r}"
        ) from error
    if not math.isfinite(dropout_value) or not 0.0 <= dropout_value < 1.0:
        raise ValueError(
            f"Raw-five checkpoint has invalid dropout: {dropout!r}"
        )

    threshold = resolve_decision_threshold(payload)
    if "threshold" in payload and "decision_threshold" in payload:
        stored_threshold = _validated_threshold(
            payload["threshold"],
            name="threshold",
        )
        if not math.isclose(
            threshold,
            stored_threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "threshold and decision_threshold disagree in checkpoint"
            )


def load_raw5_checkpoint(
    path: Path,
    device: torch.device,
) -> Tuple[MultiHeadPairwiseAttentionGAT, Dict[str, Any]]:
    payload = load_payload(Path(path), device)
    validate_raw5_payload(payload)
    model = MultiHeadPairwiseAttentionGAT(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_heads=int(payload["num_heads"]),
        dropout=float(payload["dropout"]),
    ).to(device)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"Checkpoint tensors do not match the raw-five MH4 model: {path}"
        ) from error
    model.eval()
    return model, payload


def save_raw5_checkpoint(
    path: Path,
    model: MultiHeadPairwiseAttentionGAT,
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Serialize and atomically save a strict raw-five checkpoint."""

    payload, serialized = serialize_raw5_checkpoint(model, metadata)
    write_raw5_checkpoint_bytes(path, serialized)
    return payload


def serialize_raw5_checkpoint(
    model: MultiHeadPairwiseAttentionGAT,
    metadata: Mapping[str, Any] | None = None,
) -> Tuple[Dict[str, Any], bytes]:
    """Build and serialize a checkpoint without exposing a filesystem path.

    The training release pipeline uses this to hash the exact bytes in memory,
    publish their run-scoped provenance, and only then expose those same bytes
    at the requested checkpoint path.
    """

    if not isinstance(model, MultiHeadPairwiseAttentionGAT):
        raise TypeError("model must be a raw-five MultiHeadPairwiseAttentionGAT")
    architecture = model.architecture_metadata()
    metadata_dict = dict(metadata or {})
    if "model_state_dict" in metadata_dict:
        raise ValueError("metadata cannot replace model_state_dict")

    for key, expected_value in architecture.items():
        if key in metadata_dict and metadata_dict[key] != expected_value:
            raise ValueError(
                f"metadata cannot override architecture field {key!r}: "
                f"{metadata_dict[key]!r} != {expected_value!r}"
            )

    threshold = resolve_decision_threshold(metadata_dict)
    if "threshold" in metadata_dict and "decision_threshold" in metadata_dict:
        threshold_alias = _validated_threshold(
            metadata_dict["threshold"],
            name="threshold",
        )
        if not math.isclose(
            threshold,
            threshold_alias,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "metadata threshold and decision_threshold must agree"
            )

    payload: Dict[str, Any] = {
        "format_version": 1,
        **metadata_dict,
        **architecture,
        "threshold": threshold,
        "decision_threshold": threshold,
        "model_state_dict": model.state_dict(),
    }
    validate_raw5_payload(payload)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return payload, buffer.getvalue()


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_raw5_checkpoint_bytes(path: Path, serialized: bytes) -> Path:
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


# Compact aliases for callers that are already scoped to this raw-five package.
load_checkpoint = load_raw5_checkpoint
save_checkpoint = save_raw5_checkpoint


__all__ = [
    "load_checkpoint",
    "load_payload",
    "load_raw5_checkpoint",
    "resolve_decision_threshold",
    "save_checkpoint",
    "save_raw5_checkpoint",
    "serialize_raw5_checkpoint",
    "validate_raw5_payload",
    "write_raw5_checkpoint_bytes",
]
