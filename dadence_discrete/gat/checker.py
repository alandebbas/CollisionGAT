"""Optimized inference adapter for the promoted raw-five collision GAT.

The caller supplies the timestamp-local obstacle subset. Every supplied
obstacle remains a sender to every active mover. Exact geometry is deliberately
absent from this module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import torch
from torch_geometric.utils import softmax

from ..entities import DiscreteAgent
from ..grid import Cell

from .checkpoint import (
    load_scaled_checkpoint,
    validate_scaled_checkpoint_payload,
)
from ..config import (
    MESSAGE_MODES,
    RUNTIME_CAUSE_THRESHOLDS,
    RUNTIME_THRESHOLD_POLICY,
    SAFETY_GATE_POLICY,
)
from .graph import build_scaled_raw5_graph
from .model import DENSE_MODEL_TYPE
from .runtime import (
    CollisionAssessment,
    ModePrediction,
    resolve_cause_thresholds,
    validate_promoted_runtime_payload,
)


SUPPORTED_MODEL_TYPES = frozenset({DENSE_MODEL_TYPE})


def _logit_margin_probability(
    full_probability: float,
    full_threshold: float,
    obstacle_probability: float,
    obstacle_threshold: float,
) -> float:
    """Encode the OR gate as one legacy-runner-compatible probability.

    The unchanged compact runner expects its ``full`` prediction field to
    equal ``unsafe_agents``.  We therefore expose the deployed composite
    safety decision there, using threshold-relative logit margin as its
    confidence.  This is only a deterministic fusion of two GAT scores; it
    never consults exact geometry.
    """

    def logit(value: float) -> float:
        clipped = min(max(float(value), 1e-12), 1.0 - 1e-12)
        return math.log(clipped) - math.log1p(-clipped)

    margin = max(
        logit(full_probability) - logit(full_threshold),
        logit(obstacle_probability) - logit(obstacle_threshold),
    )
    if margin >= 0.0:
        return 1.0 / (1.0 + math.exp(-margin))
    exponential = math.exp(margin)
    return exponential / (1.0 + exponential)


def validate_benchmark_checkpoint_payload(
    payload: Mapping[str, object],
) -> None:
    """Apply the exact promoted runtime/release contract used in deployment."""

    validate_scaled_checkpoint_payload(payload, require_promoted=True)
    validate_promoted_runtime_payload(payload)
    calibration = payload.get("threshold_calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("Checkpoint threshold calibration is missing")
    by_mode = calibration.get("by_mode")
    if not isinstance(by_mode, Mapping):
        raise ValueError("Checkpoint mode calibration is missing")
    for mode, expected in RUNTIME_CAUSE_THRESHOLDS.items():
        record = by_mode.get(mode)
        if not isinstance(record, Mapping):
            raise ValueError(f"Checkpoint has no {mode} calibration record")
        observed = float(record.get("anchor_threshold", -1.0))
        if not math.isclose(
            observed,
            expected,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Configured {mode} threshold differs from checkpoint anchor"
            )


class LargeWorldBenchmarkChecker:
    """Efficient three-view inference for one frozen scaled checkpoint."""

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        device: torch.device | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = device or torch.device("cpu")
        self.model, self.payload = load_scaled_checkpoint(
            self.checkpoint,
            self.device,
            require_promoted=True,
        )
        validate_benchmark_checkpoint_payload(self.payload)
        self.checkpoint_thresholds = resolve_cause_thresholds(self.payload)
        self.thresholds = resolve_cause_thresholds(
            self.payload,
            RUNTIME_CAUSE_THRESHOLDS,
        )
        self.threshold_policy = RUNTIME_THRESHOLD_POLICY
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        """Start counters for one independent benchmark episode."""

        self.assessment_count = 0
        self.total_obstacle_senders = 0
        self.minimum_obstacle_senders: int | None = None
        self.maximum_obstacle_senders = 0
        self.all_obstacle_senders_preserved = True
        self.last_graph_stats: Dict[str, object] = {}

    def _aggregate(
        self,
        messages: torch.Tensor,
        scores: torch.Tensor,
        targets: torch.Tensor,
        edge_mask: torch.Tensor | None,
        *,
        num_movers: int,
    ) -> torch.Tensor:
        if edge_mask is None:
            selected_messages = messages
            selected_scores = scores
            selected_targets = targets
        else:
            selected_messages = messages[edge_mask]
            selected_scores = scores[edge_mask]
            selected_targets = targets[edge_mask]
        result = torch.zeros(
            (num_movers, messages.size(1)),
            dtype=messages.dtype,
            device=messages.device,
        )
        if selected_scores.numel() == 0:
            return result
        attention = softmax(
            selected_scores,
            selected_targets,
            num_nodes=num_movers,
        )
        result.index_add_(
            0,
            selected_targets,
            selected_messages * attention.unsqueeze(-1),
        )
        return result

    def _record_sender_contract(
        self,
        *,
        graph: object,
        obstacle_count: int,
        num_movers: int,
        agent_edge_mask: torch.Tensor,
        obstacle_edge_mask: torch.Tensor,
    ) -> None:
        graph_obstacles = int(getattr(graph, "num_obstacles"))
        obstacle_edges = int(obstacle_edge_mask.sum().item())
        expected_obstacle_edges = obstacle_count * num_movers
        preserved = (
            graph_obstacles == obstacle_count
            and obstacle_edges == expected_obstacle_edges
        )
        if not preserved:
            self.all_obstacle_senders_preserved = False
            raise RuntimeError(
                "Scaled benchmark graph dropped one or more obstacle senders"
            )
        self.assessment_count += 1
        self.total_obstacle_senders += obstacle_count
        self.minimum_obstacle_senders = (
            obstacle_count
            if self.minimum_obstacle_senders is None
            else min(self.minimum_obstacle_senders, obstacle_count)
        )
        self.maximum_obstacle_senders = max(
            self.maximum_obstacle_senders,
            obstacle_count,
        )
        self.last_graph_stats = {
            "movers": num_movers,
            "agent_sender_edges": int(agent_edge_mask.sum().item()),
            "obstacle_sender_nodes": obstacle_count,
            "obstacle_sender_edges": obstacle_edges,
            "expected_obstacle_sender_edges": expected_obstacle_edges,
            "all_obstacle_senders_preserved": preserved,
        }

    @torch.no_grad()
    def assess(
        self,
        agents: Sequence[DiscreteAgent],
        proposals: Mapping[int, Cell],
        obstacle_cells: Iterable[Cell],
        size: int,
    ) -> CollisionAssessment:
        active_agents = [agent for agent in agents if agent.active]
        if not active_agents:
            return CollisionAssessment({}, [], {})
        obstacles = tuple(sorted(set(obstacle_cells)))
        graph, mover_ids, _node_metadata = build_scaled_raw5_graph(
            active_agents,
            proposals,
            obstacles,
            size,
            message_mode="full",
        )
        graph = graph.to(self.device)
        num_movers = len(mover_ids)
        source, target = graph.edge_index
        num_agent_nodes = int(graph.num_agent_nodes)
        agent_edge_mask = source < num_agent_nodes
        obstacle_edge_mask = ~agent_edge_mask
        self._record_sender_contract(
            graph=graph,
            obstacle_count=len(obstacles),
            num_movers=num_movers,
            agent_edge_mask=agent_edge_mask,
            obstacle_edge_mask=obstacle_edge_mask,
        )
        edge_masks = {
            "full": None,
            "agents_only": agent_edge_mask,
            "obstacles_only": obstacle_edge_mask,
        }

        self.model.eval()
        pair_input = torch.cat(
            (graph.x[source], graph.x[target]),
            dim=1,
        )
        aggregated_heads: Dict[str, list[torch.Tensor]] = {
            mode: [] for mode in MESSAGE_MODES
        }
        for message_mlp, attention_mlp in zip(
            self.model.pair_message_mlps,
            self.model.pair_attention_mlps,
        ):
            # Every edge is transformed before dense normalization. No
            # obstacle sender is spatially prefiltered.
            messages = message_mlp(pair_input)
            scores = attention_mlp(pair_input).view(-1)
            for mode in MESSAGE_MODES:
                aggregated_heads[mode].append(
                    self._aggregate(
                        messages,
                        scores,
                        target,
                        edge_masks[mode],
                        num_movers=num_movers,
                    )
                )

        self_embedding = self.model.node_encoder(graph.x[:num_movers])
        passes: Dict[str, ModePrediction] = {}
        for mode in MESSAGE_MODES:
            mixed = torch.cat(aggregated_heads[mode], dim=1)
            updated = self.model.update_mlp(
                torch.cat((self_embedding, mixed), dim=1)
            )
            hidden = self.model.norm(updated + self_embedding)
            logits = self.model.classifier(hidden).view(-1)
            values = torch.sigmoid(logits).detach().cpu()
            probabilities = {
                agent_id: float(values[index])
                for index, agent_id in enumerate(mover_ids)
            }
            threshold = self.thresholds[mode]
            passes[mode] = ModePrediction(
                mode=mode,  # type: ignore[arg-type]
                threshold=threshold,
                probabilities=probabilities,
                predictions={
                    agent_id: int(value >= threshold)
                    for agent_id, value in probabilities.items()
                },
                node_count=int(graph.num_nodes),
                edge_count=(
                    int(graph.edge_index.size(1))
                    if mode == "full"
                    else int(edge_masks[mode].sum().item())  # type: ignore[union-attr]
                ),
                obstacle_sender_count=len(obstacles),
                obstacle_message_edges=(
                    int(obstacle_edge_mask.sum().item())
                    if mode != "agents_only"
                    else 0
                ),
                attention_edges=[],
            )

        # The imported compact controller predates the obstacle-veto policy
        # and validates that its ``full`` pass is exactly the deployed unsafe
        # gate.  Adapt that field to the calibrated OR decision while keeping
        # the obstacle-only pass intact for attribution and audit.
        raw_full = passes["full"]
        obstacle_pass = passes["obstacles_only"]
        combined_probabilities = {
            agent_id: _logit_margin_probability(
                raw_full.probabilities[agent_id],
                raw_full.threshold,
                obstacle_pass.probabilities[agent_id],
                obstacle_pass.threshold,
            )
            for agent_id in mover_ids
        }
        passes["full"] = ModePrediction(
            mode="full",
            threshold=0.5,
            probabilities=combined_probabilities,
            predictions={
                agent_id: int(
                    bool(raw_full.predictions[agent_id])
                    or bool(obstacle_pass.predictions[agent_id])
                )
                for agent_id in mover_ids
            },
            node_count=raw_full.node_count,
            edge_count=raw_full.edge_count,
            obstacle_sender_count=raw_full.obstacle_sender_count,
            obstacle_message_edges=raw_full.obstacle_message_edges,
            attention_edges=[],
        )

        unsafe: list[int] = []
        causes: Dict[int, str] = {}
        for agent_id in sorted(mover_ids):
            full_hit = bool(passes["full"].predictions[agent_id])
            agent_hit = bool(
                passes["agents_only"].predictions[agent_id]
            )
            obstacle_hit = bool(
                passes["obstacles_only"].predictions[agent_id]
            )
            if not full_hit:
                causes[agent_id] = "safe"
                continue
            unsafe.append(agent_id)
            if agent_hit and obstacle_hit:
                causes[agent_id] = "mixed"
            elif obstacle_hit:
                causes[agent_id] = "obstacle"
            elif agent_hit:
                causes[agent_id] = "agent"
            else:
                causes[agent_id] = "ambiguous"
        return CollisionAssessment(passes, unsafe, causes)

    def provenance_payload(self) -> Dict[str, object]:
        return {
            "adapter": type(self).__name__,
            "checkpoint": str(self.checkpoint),
            "model_type": self.payload["model_type"],
            "graph_contract": self.payload["graph_contract"],
            "coordinate_frame": self.payload["coordinate_frame"],
            "coordinate_scale": self.payload["coordinate_scale"],
            "thresholds": dict(self.thresholds),
            "checkpoint_thresholds": dict(self.checkpoint_thresholds),
            "threshold_policy": self.threshold_policy,
            "safety_gate_policy": SAFETY_GATE_POLICY,
            "compact_full_field_semantics": (
                "threshold-relative logit fusion of raw full and "
                "obstacles_only GAT scores; threshold=0.5"
            ),
            "assessment_count": self.assessment_count,
            "minimum_obstacle_senders": self.minimum_obstacle_senders,
            "maximum_obstacle_senders": self.maximum_obstacle_senders,
            "total_obstacle_senders_across_assessments": (
                self.total_obstacle_senders
            ),
            "all_obstacle_senders_preserved": (
                self.all_obstacle_senders_preserved
            ),
            "exact_geometry_used_by_adapter": False,
            "last_graph_stats": dict(self.last_graph_stats),
        }


__all__ = [
    "LargeWorldBenchmarkChecker",
    "SUPPORTED_MODEL_TYPES",
    "validate_benchmark_checkpoint_payload",
]
