"""Adapter for the frozen swept-collision raw-seven checkpoint.

The clean runtime historically encoded a moving node as
``[p_x, p_y, d_x, d_y, speed, radius, is_obstacle]``.  The swept checkpoint
uses the equally minimal but different contract
``[p_x, p_y, q_x, q_y, ||q-p||, radius, is_obstacle]``.  This module keeps the
controller API unchanged and converts the runtime tensor immediately before
the model forward pass.  No relative displacement, clearance, or map feature
is introduced.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from ..collision_gnn.model import MultiHeadPairwiseAttentionGAT
from ..deployment_swept_finetune.contracts import (
    GRAPH_CONTRACT_ID,
    SOURCE_GRAPH_CONTRACT_IDS,
)
from ..deployment_swept_finetune.threshold_artifact import (
    load_typed_threshold_artifact,
)


SWEPT_MODEL_CONTRACT_ID = (
    "continuous_swept_raw7_agent_centroid_pq__mh4_pairwise_concat__"
    "euclidean_square_v1"
)
SWEPT_GRAPH_CONTRACT_ID = GRAPH_CONTRACT_ID
SWEPT_FEATURE_NAMES = (
    "centered_current_x",
    "centered_current_y",
    "centered_declared_x",
    "centered_declared_y",
    "step_size",
    "radius_or_square_half_size",
    "is_obstacle",
)

LEGACY_PHYSICAL_EDGE_BROAD_PHASE = "one_step_reachable_ball_v1"
SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE = "relative_swept_aabb_v1"
PHYSICAL_EDGE_BROAD_PHASES = frozenset(
    (
        LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
        SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    )
)


def to_declared_position_features(runtime_x: torch.Tensor) -> torch.Tensor:
    """Convert direction/speed raw seven into the swept checkpoint contract.

    The input positions may have been centered using all runtime nodes.  The
    swept contract instead centers on the current positions of receiving
    agents, so the receiver mean is removed once more.  A common translation
    cancels exactly; absolute world coordinates are not required.
    """

    if runtime_x.ndim != 2 or runtime_x.size(1) != 7:
        raise ValueError(
            f"expected runtime features with shape [nodes, 7], got "
            f"{tuple(runtime_x.shape)}"
        )
    obstacle_mask = runtime_x[:, 6] >= 0.5
    receiver_mask = ~obstacle_mask
    if not bool(receiver_mask.any()):
        raise ValueError("the swept graph requires at least one receiving agent")

    current = runtime_x[:, :2]
    receiver_centroid = current[receiver_mask].mean(dim=0)
    centered_current = current - receiver_centroid
    displacement = runtime_x[:, 2:4] * runtime_x[:, 4:5]
    centered_declared = centered_current + displacement
    centered_declared = torch.where(
        receiver_mask.unsqueeze(1),
        centered_declared,
        centered_current,
    )
    step_size = torch.where(
        receiver_mask,
        torch.linalg.vector_norm(displacement, dim=1),
        torch.zeros_like(runtime_x[:, 4]),
    ).unsqueeze(1)
    return torch.cat(
        (
            centered_current,
            centered_declared,
            step_size,
            runtime_x[:, 5:6],
            runtime_x[:, 6:7],
        ),
        dim=1,
    )


def swept_attainable_obstacle_edge_mask(
    swept_x: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Return the lossless per-receiver attainable-obstacle edge mask.

    Every agent-source edge is retained.  For an obstacle-source edge
    ``o -> i``, the square may message receiver ``i`` only when its Euclidean
    distance from ``i``'s current center is no greater than ``i``'s declared
    step plus disc radius.  A swept disc--square collision therefore cannot be
    removed by this broad phase.
    """

    if swept_x.ndim != 2 or swept_x.size(1) != 7:
        raise ValueError("swept features must have shape [nodes, 7]")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if edge_index.numel() == 0:
        return torch.ones(
            edge_index.size(1),
            dtype=torch.bool,
            device=edge_index.device,
        )
    obstacle_mask = swept_x[:, 6] >= 0.5
    sources, targets = edge_index
    if bool(obstacle_mask[targets].any()):
        raise ValueError("only agents may receive swept-graph messages")

    selected = ~obstacle_mask[sources]
    obstacle_edges = obstacle_mask[sources]
    if not bool(obstacle_edges.any()):
        return selected

    obstacle_sources = sources[obstacle_edges]
    receivers = targets[obstacle_edges]
    current = swept_x[:, :2]
    delta = torch.clamp(
        torch.abs(current[receivers] - current[obstacle_sources])
        - swept_x[obstacle_sources, 5:6],
        min=0.0,
    )
    distances = torch.linalg.vector_norm(delta, dim=1)
    reach = swept_x[receivers, 4] + swept_x[receivers, 5] + 1.0e-12
    selected[obstacle_edges] = distances <= reach
    return selected


def swept_attainable_agent_edge_mask(
    swept_x: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Return the lossless one-step attainable-agent edge mask.

    Obstacle-source edges are left untouched so this mask composes with
    :func:`swept_attainable_obstacle_edge_mask`.  An agent edge ``j -> i`` is
    retained whenever the current center separation is at most the sum of the
    two declared step lengths and body radii.  By the triangle inequality, a
    synchronous swept collision is impossible for every removed edge.
    """

    if swept_x.ndim != 2 or swept_x.size(1) != 7:
        raise ValueError("swept features must have shape [nodes, 7]")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if edge_index.numel() == 0:
        return torch.ones(
            edge_index.size(1),
            dtype=torch.bool,
            device=edge_index.device,
        )
    obstacle_mask = swept_x[:, 6] >= 0.5
    sources, targets = edge_index
    if bool(obstacle_mask[targets].any()):
        raise ValueError("only agents may receive swept-graph messages")

    selected = obstacle_mask[sources].clone()
    agent_edges = ~obstacle_mask[sources]
    if not bool(agent_edges.any()):
        return selected
    agent_sources = sources[agent_edges]
    receivers = targets[agent_edges]
    separation = torch.linalg.vector_norm(
        swept_x[agent_sources, :2] - swept_x[receivers, :2], dim=1
    )
    reach = (
        swept_x[agent_sources, 4]
        + swept_x[receivers, 4]
        + swept_x[agent_sources, 5]
        + swept_x[receivers, 5]
        + 1.0e-12
    )
    selected[agent_edges] = separation <= reach
    return selected


def swept_aabb_agent_edge_mask(
    swept_x: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Keep agent edges whose synchronous relative swept AABB meets zero.

    For ``j -> i``, the relative displacement moves linearly from
    ``p_j-p_i`` to ``q_j-q_i``.  The edge is retained exactly when its AABB
    intersects the closed box ``[-(r_i+r_j), r_i+r_j]^2``.  This is a
    lossless broad phase for synchronous swept-disc collision and retains
    tangency.  Obstacle edges are left untouched for mask composition.
    """

    if swept_x.ndim != 2 or swept_x.size(1) != 7:
        raise ValueError("swept features must have shape [nodes, 7]")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if edge_index.numel() == 0:
        return torch.ones(
            edge_index.size(1), dtype=torch.bool, device=edge_index.device
        )
    obstacle_mask = swept_x[:, 6] >= 0.5
    sources, targets = edge_index
    if bool(obstacle_mask[targets].any()):
        raise ValueError("only agents may receive swept-graph messages")

    selected = obstacle_mask[sources].clone()
    agent_edges = ~obstacle_mask[sources]
    if not bool(agent_edges.any()):
        return selected
    agent_sources = sources[agent_edges]
    receivers = targets[agent_edges]
    relative_current = (
        swept_x[agent_sources, :2] - swept_x[receivers, :2]
    )
    relative_declared = (
        swept_x[agent_sources, 2:4] - swept_x[receivers, 2:4]
    )
    relative_low = torch.minimum(relative_current, relative_declared)
    relative_high = torch.maximum(relative_current, relative_declared)
    radii = (
        swept_x[agent_sources, 5] + swept_x[receivers, 5]
    ).unsqueeze(1)
    slack = 8.0 * torch.finfo(swept_x.dtype).eps
    selected[agent_edges] = (
        (relative_low <= radii + slack)
        & (relative_high >= -radii - slack)
    ).all(dim=1)
    return selected


def swept_aabb_obstacle_edge_mask(
    swept_x: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Keep obstacle edges whose square meets the expanded mover sweep AABB."""

    if swept_x.ndim != 2 or swept_x.size(1) != 7:
        raise ValueError("swept features must have shape [nodes, 7]")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if edge_index.numel() == 0:
        return torch.ones(
            edge_index.size(1), dtype=torch.bool, device=edge_index.device
        )
    obstacle_mask = swept_x[:, 6] >= 0.5
    sources, targets = edge_index
    if bool(obstacle_mask[targets].any()):
        raise ValueError("only agents may receive swept-graph messages")

    selected = ~obstacle_mask[sources]
    obstacle_edges = obstacle_mask[sources]
    if not bool(obstacle_edges.any()):
        return selected
    obstacle_sources = sources[obstacle_edges]
    receivers = targets[obstacle_edges]
    radius = swept_x[receivers, 5:6]
    receiver_low = (
        torch.minimum(
            swept_x[receivers, :2], swept_x[receivers, 2:4]
        )
        - radius
    )
    receiver_high = (
        torch.maximum(
            swept_x[receivers, :2], swept_x[receivers, 2:4]
        )
        + radius
    )
    half_size = swept_x[obstacle_sources, 5:6]
    obstacle_low = swept_x[obstacle_sources, :2] - half_size
    obstacle_high = swept_x[obstacle_sources, :2] + half_size
    slack = 8.0 * torch.finfo(swept_x.dtype).eps
    selected[obstacle_edges] = (
        (receiver_low <= obstacle_high + slack)
        & (obstacle_low <= receiver_high + slack)
    ).all(dim=1)
    return selected


def _physical_edge_masks(
    swept_x: torch.Tensor,
    edge_index: torch.Tensor,
    broad_phase: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if broad_phase not in PHYSICAL_EDGE_BROAD_PHASES:
        raise ValueError(f"unsupported physical edge broad phase: {broad_phase}")
    if broad_phase == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE:
        return (
            swept_aabb_agent_edge_mask(swept_x, edge_index),
            swept_aabb_obstacle_edge_mask(swept_x, edge_index),
        )
    return (
        swept_attainable_agent_edge_mask(swept_x, edge_index),
        swept_attainable_obstacle_edge_mask(swept_x, edge_index),
    )


def _receivers_with_incoming_edges(
    edge_index: torch.Tensor,
    node_count: int,
) -> torch.Tensor:
    has_sender = torch.zeros(
        node_count,
        dtype=torch.bool,
        device=edge_index.device,
    )
    if edge_index.numel():
        has_sender[edge_index[1]] = True
    return has_sender


def analytical_empty_view_safe_logits(
    logits: torch.Tensor,
    edge_index: torch.Tensor,
    swept_x: torch.Tensor,
) -> torch.Tensor:
    """Force a receiver with no physical candidate sender to exact-safe.

    This is an analytical broad-phase conclusion, not a learned prediction:
    every true pairwise collision necessarily retains at least one incoming
    edge.  Obstacle-node logits are irrelevant and remain unchanged.
    """

    receiver_mask = swept_x[:, 6] < 0.5
    has_sender = _receivers_with_incoming_edges(edge_index, swept_x.size(0))
    return logits.masked_fill(receiver_mask & ~has_sender, -torch.inf)


class SweptFeatureAdapter(nn.Module):
    """Present the existing controller API to a swept raw-seven model."""

    def __init__(
        self,
        model: MultiHeadPairwiseAttentionGAT,
        *,
        local_agent_edges: bool = True,
        physical_edge_broad_phase: str = LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    ) -> None:
        super().__init__()
        self.model = model
        self.local_agent_edges = bool(local_agent_edges)
        if physical_edge_broad_phase not in PHYSICAL_EDGE_BROAD_PHASES:
            raise ValueError("unsupported physical edge broad phase")
        self.physical_edge_broad_phase = str(physical_edge_broad_phase)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        swept_x = to_declared_position_features(x)
        agent_physical_mask, obstacle_edge_mask = _physical_edge_masks(
            swept_x,
            edge_index,
            self.physical_edge_broad_phase,
        )
        physical_edge_mask = obstacle_edge_mask & agent_physical_mask
        edge_mask = obstacle_edge_mask
        if (
            self.local_agent_edges
            or self.physical_edge_broad_phase
            == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
        ):
            edge_mask = physical_edge_mask
        selected_edges = edge_index[:, edge_mask]
        physical_edges = edge_index[:, physical_edge_mask]
        if not return_attention:
            logits = self.model(
                swept_x, selected_edges, return_attention=False
            )
            return analytical_empty_view_safe_logits(
                logits, physical_edges, swept_x
            )

        logits, selected_attention = self.model(
            swept_x,
            selected_edges,
            return_attention=True,
        )
        logits = analytical_empty_view_safe_logits(
            logits, physical_edges, swept_x
        )
        attention = torch.zeros(
            (edge_index.size(1), selected_attention.size(1)),
            dtype=selected_attention.dtype,
            device=selected_attention.device,
        )
        attention[edge_mask] = selected_attention
        return logits, attention


def _threshold_logit(threshold: float) -> float:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("typed-view thresholds must lie in [0, 1]")
    if threshold == 0.0:
        return -math.inf
    if threshold == 1.0:
        return math.inf
    return math.log(threshold / (1.0 - threshold))


class SweptTypedFeatureAdapter(nn.Module):
    """Fuse agent-only and obstacle-only swept views with logical OR.

    The frozen model is evaluated twice with shared weights.  Agent-source
    edges form one view; per-receiver attainable obstacle-source edges form the
    other.  For each receiver, subtracting each view's calibrated threshold in
    logit space makes zero the decision boundary.  The maximum of those two
    margins is therefore positive exactly when either typed view is positive.
    The existing runtime applies a sigmoid and threshold ``0.5`` to that fused
    margin, preserving strict logical-OR semantics.
    """

    def __init__(
        self,
        model: MultiHeadPairwiseAttentionGAT,
        *,
        agent_threshold: float,
        obstacle_threshold: float,
        local_agent_edges: bool = True,
        physical_edge_broad_phase: str = LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    ) -> None:
        super().__init__()
        self.model = model
        self.agent_threshold = float(agent_threshold)
        self.obstacle_threshold = float(obstacle_threshold)
        self.local_agent_edges = bool(local_agent_edges)
        if physical_edge_broad_phase not in PHYSICAL_EDGE_BROAD_PHASES:
            raise ValueError("unsupported physical edge broad phase")
        self.physical_edge_broad_phase = str(physical_edge_broad_phase)
        self.register_buffer(
            "agent_threshold_logit",
            torch.tensor(_threshold_logit(self.agent_threshold)),
        )
        self.register_buffer(
            "obstacle_threshold_logit",
            torch.tensor(_threshold_logit(self.obstacle_threshold)),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        swept_x = to_declared_position_features(x)
        agent_physical, obstacle_physical = _physical_edge_masks(
            swept_x,
            edge_index,
            self.physical_edge_broad_phase,
        )
        obstacle_sources = swept_x[edge_index[0], 6] >= 0.5
        physical_agent_edge_mask = (
            ~obstacle_sources & agent_physical
        )
        agent_edge_mask = (
            physical_agent_edge_mask
            if (
                self.local_agent_edges
                or self.physical_edge_broad_phase
                == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
            )
            else ~obstacle_sources
        )
        obstacle_edge_mask = obstacle_sources & obstacle_physical
        agent_edges = edge_index[:, agent_edge_mask]
        physical_agent_edges = edge_index[:, physical_agent_edge_mask]
        obstacle_edges = edge_index[:, obstacle_edge_mask]

        if return_attention:
            agent_logits, agent_attention = self.model(
                swept_x,
                agent_edges,
                return_attention=True,
            )
            obstacle_logits, obstacle_attention = self.model(
                swept_x,
                obstacle_edges,
                return_attention=True,
            )
        else:
            agent_logits = self.model(
                swept_x,
                agent_edges,
                return_attention=False,
            )
            obstacle_logits = self.model(
                swept_x,
                obstacle_edges,
                return_attention=False,
            )

        agent_logits = analytical_empty_view_safe_logits(
            agent_logits, physical_agent_edges, swept_x
        )
        obstacle_logits = analytical_empty_view_safe_logits(
            obstacle_logits, obstacle_edges, swept_x
        )
        agent_margin = agent_logits - self.agent_threshold_logit.to(
            dtype=agent_logits.dtype
        )
        obstacle_margin = obstacle_logits - self.obstacle_threshold_logit.to(
            dtype=obstacle_logits.dtype
        )
        fused_logits = torch.maximum(agent_margin, obstacle_margin)
        if not return_attention:
            return fused_logits

        if agent_attention.ndim != 2 or obstacle_attention.ndim != 2:
            raise ValueError("typed-view attention must have shape [edges, heads]")
        if agent_attention.size(1) != obstacle_attention.size(1):
            raise ValueError("typed views returned different attention head counts")
        attention = torch.zeros(
            (edge_index.size(1), agent_attention.size(1)),
            dtype=agent_attention.dtype,
            device=agent_attention.device,
        )
        attention[agent_edge_mask] = agent_attention
        attention[obstacle_edge_mask] = obstacle_attention
        return fused_logits, attention


def _clean_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Translate the standalone swept model's module names to the clean model."""

    translated: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        clean_key = key
        if key.startswith("message_mlps."):
            clean_key = "pair_message_mlps." + key.removeprefix("message_mlps.")
        elif key.startswith("attention_mlps."):
            clean_key = "pair_attention_mlps." + key.removeprefix(
                "attention_mlps."
            )
        translated[clean_key] = value
    return translated


def load_swept_runtime_bundle(
    checkpoint: Path | str,
    *,
    threshold: float | None = None,
    device: torch.device | None = None,
    physical_edge_broad_phase: str = LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
):
    """Load a strict swept checkpoint for :func:`run_episode`.

    When no override is supplied, the checkpoint's calibrated full-view
    threshold is used.  Controller experiments should record any override
    explicitly because changing it changes the precision/liveness trade-off.
    """

    resolved_device = device or torch.device("cpu")
    path = Path(checkpoint).expanduser().resolve(strict=True)
    payload = torch.load(path, map_location=resolved_device, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("swept checkpoint payload must be a mapping")
    if payload.get("model_contract_id") != SWEPT_MODEL_CONTRACT_ID:
        raise ValueError("checkpoint does not satisfy the swept model contract")
    checkpoint_graph_contract = payload.get("graph_contract_id")
    if checkpoint_graph_contract not in SOURCE_GRAPH_CONTRACT_IDS:
        raise ValueError("checkpoint does not satisfy a swept graph contract")
    if tuple(payload.get("feature_names", ())) != SWEPT_FEATURE_NAMES:
        raise ValueError("checkpoint swept feature contract is incompatible")

    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("swept checkpoint architecture metadata is missing")
    model = MultiHeadPairwiseAttentionGAT(
        input_dim=int(architecture["input_dim"]),
        hidden_dim=int(architecture["hidden_dim"]),
        num_heads=int(architecture["num_heads"]),
        dropout=float(architecture["dropout"]),
    ).to(resolved_device)
    raw_state = payload.get("state_dict")
    if not isinstance(raw_state, Mapping):
        raise ValueError("swept checkpoint state_dict is missing")
    model.load_state_dict(_clean_state_dict(raw_state), strict=True)
    model.eval()
    local_agent_edges = checkpoint_graph_contract == SWEPT_GRAPH_CONTRACT_ID
    adapter = SweptFeatureAdapter(
        model,
        local_agent_edges=local_agent_edges,
        physical_edge_broad_phase=physical_edge_broad_phase,
    ).to(resolved_device)
    adapter.eval()

    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, Mapping) or "all" not in thresholds:
        raise ValueError("swept checkpoint full-view threshold is missing")
    decision_threshold = float(
        thresholds["all"] if threshold is None else threshold
    )
    if not 0.0 <= decision_threshold <= 1.0:
        raise ValueError("decision threshold must lie in [0, 1]")

    runtime_payload = dict(payload)
    runtime_payload.update(
        {
            "model_type": SWEPT_MODEL_CONTRACT_ID,
            "decision_threshold": decision_threshold,
            "runtime_feature_adapter": (
                "direction_speed_to_declared_position__"
                + (
                    "relative_swept_aabb_edges_v1"
                    if physical_edge_broad_phase
                    == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                    else (
                        "per_receiver_one_step_reachable_sender_edges_v3"
                        if local_agent_edges
                        else "per_receiver_obstacle_edges_v2"
                    )
                )
                + "__analytical_empty_view_safe_override"
            ),
            "runtime_agent_edge_scope": (
                "relative_swept_aabb"
                if physical_edge_broad_phase
                == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                else (
                    "per_receiver_one_step_reachable"
                    if local_agent_edges
                    else "checkpoint_complete_agent_edges"
                )
            ),
            "runtime_obstacle_edge_scope": (
                "expanded_receiver_swept_aabb"
                if physical_edge_broad_phase
                == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                else "one_step_reachable_ball"
            ),
            "runtime_empty_view_policy": (
                "analytical_safe_when_no_physical_candidate_sender"
            ),
            "runtime_physical_edge_broad_phase": physical_edge_broad_phase,
        }
    )
    return adapter, runtime_payload, resolved_device, decision_threshold


def load_swept_typed_runtime_bundle(
    checkpoint: Path | str,
    *,
    threshold_artifact: Path | str | None = None,
    device: torch.device | None = None,
    physical_edge_broad_phase: str = LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
):
    """Load strict agent/obstacle typed views with locked thresholds.

    By default, both views use the thresholds stored in the frozen checkpoint.
    ``threshold_artifact`` may select one provenance-locked calibration-only
    agent threshold; the artifact must name this exact checkpoint and must
    retain its zero-false-negative obstacle threshold.  The returned scalar
    decision threshold is ``0.5`` because the adapter exposes the logical-OR
    margin as a fused logit.
    """

    full_adapter, runtime_payload, resolved_device, _ = (
        load_swept_runtime_bundle(
            checkpoint,
            device=device,
            physical_edge_broad_phase=physical_edge_broad_phase,
        )
    )
    thresholds = runtime_payload.get("thresholds")
    if not isinstance(thresholds, Mapping):
        raise ValueError("swept checkpoint typed thresholds are missing")
    if "agent" not in thresholds or "obstacle" not in thresholds:
        raise ValueError(
            "swept checkpoint requires agent and obstacle thresholds"
        )
    checkpoint_agent_threshold = float(thresholds["agent"])
    checkpoint_obstacle_threshold = float(thresholds["obstacle"])
    artifact_lock: dict[str, object] | None = None
    if threshold_artifact is None:
        agent_threshold = checkpoint_agent_threshold
        obstacle_threshold = checkpoint_obstacle_threshold
        threshold_source = "checkpoint_zero_false_negative_calibration"
    else:
        checkpoint_path = Path(checkpoint).expanduser().resolve(strict=True)
        checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        artifact = load_typed_threshold_artifact(
            threshold_artifact,
            expected_checkpoint_sha256=checkpoint_digest,
        )
        if not math.isclose(
            artifact.obstacle_threshold,
            checkpoint_obstacle_threshold,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "typed threshold artifact does not retain the checkpoint "
                "obstacle threshold"
            )
        agent_threshold = artifact.agent_threshold
        obstacle_threshold = artifact.obstacle_threshold
        artifact_lock = artifact.manifest_lock()
        threshold_source = "calibration_only_bounded_agent_fn_artifact"
    adapter = SweptTypedFeatureAdapter(
        full_adapter.model,
        agent_threshold=agent_threshold,
        obstacle_threshold=obstacle_threshold,
        local_agent_edges=full_adapter.local_agent_edges,
        physical_edge_broad_phase=physical_edge_broad_phase,
    ).to(resolved_device)
    adapter.eval()
    fused_threshold = 0.5
    typed_payload = dict(runtime_payload)
    typed_payload.update(
        {
            "decision_threshold": fused_threshold,
            "runtime_inference_mode": (
                "agent_only_or_per_receiver_obstacle_only_v1"
            ),
            "typed_view_thresholds": {
                "agent": agent_threshold,
                "obstacle": obstacle_threshold,
            },
            "typed_threshold_source": threshold_source,
            "typed_threshold_artifact": artifact_lock,
            "typed_fusion": (
                "max_threshold_centered_logit_margin__logical_or"
            ),
            "runtime_feature_adapter": (
                "direction_speed_to_declared_position__"
                + (
                    "typed_relative_swept_aabb_edges_v1__"
                    if physical_edge_broad_phase
                    == SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                    else "typed_per_receiver_one_step_candidate_edges_v2__"
                )
                + "analytical_empty_view_safe_override"
            ),
        }
    )
    return adapter, typed_payload, resolved_device, fused_threshold


__all__ = [
    "LEGACY_PHYSICAL_EDGE_BROAD_PHASE",
    "PHYSICAL_EDGE_BROAD_PHASES",
    "SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE",
    "SWEPT_FEATURE_NAMES",
    "SWEPT_GRAPH_CONTRACT_ID",
    "SWEPT_MODEL_CONTRACT_ID",
    "analytical_empty_view_safe_logits",
    "SweptFeatureAdapter",
    "SweptTypedFeatureAdapter",
    "load_swept_runtime_bundle",
    "load_swept_typed_runtime_bundle",
    "swept_attainable_agent_edge_mask",
    "swept_attainable_obstacle_edge_mask",
    "swept_aabb_agent_edge_mask",
    "swept_aabb_obstacle_edge_mask",
    "to_declared_position_features",
]
