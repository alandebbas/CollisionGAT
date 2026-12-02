"""Strict three-view inference for promoted scaled dense raw-five checkpoints.

The full graph is built once and contains every obstacle cell.  Sender masks
derive the full, agent-only, and obstacle-only edge views without truncation
or top-k selection.  The full view is the general unsafe gate and the
obstacle-only view is a safety veto; the agent-only view attributes rejected
actions but cannot veto by itself.  Exact collision geometry is never queried.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch

from discrete_dstar_gat_raw5.entities import DiscreteAgent
from discrete_dstar_gat_raw5.graph import MessageMode
from discrete_dstar_gat_raw5.grid import Cell

from .checkpoint import (
    load_scaled_checkpoint,
    resolve_decision_threshold,
    validate_scaled_payload,
)
from .config import GRAPH_CONTRACT, MESSAGE_MODES, SAFETY_GATE_POLICY
from .dataset import DATASET_SCHEMA_VERSION
from .graph import build_scaled_raw5_graph


def _threshold(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number within [0, 1]") from error
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return result


def resolve_cause_thresholds(
    payload: Mapping[str, object],
    overrides: Mapping[str, float] | None = None,
) -> Dict[str, float]:
    """Resolve the three stored thresholds plus explicit diagnostics."""

    stored = payload.get("cause_thresholds", {})
    if not isinstance(stored, Mapping):
        raise ValueError("checkpoint cause_thresholds must be a mapping")
    default = resolve_decision_threshold(payload)
    result = {
        mode: _threshold(
            stored.get(mode, default),
            f"{mode} threshold",
        )
        for mode in MESSAGE_MODES
    }
    for mode, value in (overrides or {}).items():
        if mode not in MESSAGE_MODES:
            raise ValueError(f"Unknown threshold mode: {mode}")
        result[mode] = _threshold(
            value,
            f"{mode} threshold override",
        )
    return result


def validate_promoted_runtime_payload(
    payload: Mapping[str, object],
) -> None:
    """Require scaled provenance and a passed promotion gate by default."""

    validate_scaled_payload(payload)
    gate = payload.get("promotion_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ValueError(
            "Runtime inference requires a scaled checkpoint that passed its "
            "promotion gate; set require_promoted=False only for an explicit "
            "diagnostic ablation"
        )
    stored = payload.get("cause_thresholds")
    if not isinstance(stored, Mapping) or set(stored) != set(MESSAGE_MODES):
        raise ValueError(
            "A promoted checkpoint must store exactly the full, agents_only, "
            "and obstacles_only thresholds"
        )
    for mode in MESSAGE_MODES:
        _threshold(stored[mode], f"stored {mode} threshold")
    if payload.get("graph_contract") != GRAPH_CONTRACT:
        raise ValueError("Promoted checkpoint graph contract mismatch")
    if payload.get("message_modes") != list(MESSAGE_MODES):
        raise ValueError("Promoted checkpoint message-mode contract mismatch")
    if payload.get("safety_gate_policy") != SAFETY_GATE_POLICY:
        raise ValueError("Promoted checkpoint safety-gate policy mismatch")
    dataset_contract = payload.get("dataset_contract")
    if (
        not isinstance(dataset_contract, Mapping)
        or dataset_contract.get("schema_version") != DATASET_SCHEMA_VERSION
    ):
        raise ValueError("Promoted checkpoint dataset schema mismatch")


@dataclass(frozen=True)
class ModePrediction:
    """One sender-filtered prediction pass and its graph accounting."""

    mode: MessageMode
    threshold: float
    probabilities: Dict[int, float]
    predictions: Dict[int, int]
    node_count: int
    edge_count: int
    obstacle_sender_count: int
    obstacle_message_edges: int
    attention_edges: List[Dict[str, object]]

    def payload(self, *, include_attention: bool = False) -> Dict[str, object]:
        result: Dict[str, object] = {
            "threshold": self.threshold,
            "probabilities": {
                str(key): value
                for key, value in sorted(self.probabilities.items())
            },
            "predictions": {
                str(key): value
                for key, value in sorted(self.predictions.items())
            },
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "obstacle_sender_count": self.obstacle_sender_count,
            "obstacle_message_edges": self.obstacle_message_edges,
        }
        if include_attention:
            result["attention_edges"] = self.attention_edges
        return result


@dataclass(frozen=True)
class CollisionAssessment:
    """Three views plus the combined safety decision and attribution."""

    passes: Dict[str, ModePrediction]
    unsafe_agents: List[int]
    causes: Dict[int, str]

    def probability(self, agent_id: int, mode: str = "full") -> float:
        return self.passes[mode].probabilities[agent_id]

    def payload(self, *, include_attention: bool = False) -> Dict[str, object]:
        return {
            "unsafe_agents": [int(value) for value in self.unsafe_agents],
            "causes": {
                str(key): value for key, value in sorted(self.causes.items())
            },
            "passes": {
                mode: self.passes[mode].payload(
                    include_attention=include_attention,
                )
                for mode in MESSAGE_MODES
            },
            "attribution": (
                "unsafe = full-view hit OR obstacle-only veto; agent-only "
                "messages attribute an unsafe decision but cannot veto alone"
            ),
            "safety_gate_policy": SAFETY_GATE_POLICY,
        }


class ScaledRaw5CollisionGAT:
    """Load one promoted scaled checkpoint and evaluate all three views."""

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        threshold_overrides: Mapping[str, float] | None = None,
        device: torch.device | None = None,
        require_promoted: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = device or torch.device("cpu")
        self.model, self.payload = load_scaled_checkpoint(
            self.checkpoint,
            self.device,
            require_promoted=require_promoted,
        )
        if require_promoted:
            validate_promoted_runtime_payload(self.payload)
        self.thresholds = resolve_cause_thresholds(
            self.payload,
            threshold_overrides,
        )
        self.require_promoted = bool(require_promoted)

    @staticmethod
    def _edge_views(
        graph,
        *,
        num_movers: int,
    ) -> tuple[Mapping[str, torch.Tensor], Mapping[str, int]]:
        source = graph.edge_index[0]
        num_agent_nodes = int(graph.num_agent_nodes)
        obstacle_mask = source >= num_agent_nodes
        obstacle_edges = int(obstacle_mask.sum())
        expected_obstacle_edges = int(graph.num_obstacles) * num_movers
        if obstacle_edges != expected_obstacle_edges:
            raise RuntimeError(
                "Scaled graph dropped obstacle messages: expected "
                f"{expected_obstacle_edges}, got {obstacle_edges}"
            )
        views = {
            "full": graph.edge_index,
            "agents_only": graph.edge_index[:, ~obstacle_mask],
            "obstacles_only": graph.edge_index[:, obstacle_mask],
        }
        obstacle_counts = {
            "full": obstacle_edges,
            "agents_only": 0,
            "obstacles_only": obstacle_edges,
        }
        return views, obstacle_counts

    @torch.no_grad()
    def assess(
        self,
        agents: Sequence[DiscreteAgent],
        proposals: Mapping[int, Cell],
        obstacle_cells: Iterable[Cell],
        size: int,
        *,
        include_attention: bool = False,
    ) -> CollisionAssessment:
        """Evaluate a joint proposal without consulting exact geometry."""

        if not any(bool(getattr(agent, "active", True)) for agent in agents):
            return CollisionAssessment({}, [], {})
        obstacles = tuple(obstacle_cells)
        graph, mover_ids, node_metadata = build_scaled_raw5_graph(
            agents,
            proposals,
            obstacles,
            size,
            message_mode="full",
        )
        graph = graph.to(self.device)
        num_movers = len(mover_ids)
        edge_views, obstacle_edge_counts = self._edge_views(
            graph,
            num_movers=num_movers,
        )
        self.model.eval()
        passes: Dict[str, ModePrediction] = {}
        for mode in MESSAGE_MODES:
            edges = edge_views[mode]
            if include_attention:
                logits, attention = self.model(
                    graph.x,
                    edges,
                    return_attention=True,
                )
            else:
                logits = self.model(
                    graph.x,
                    edges,
                    return_attention=False,
                )
                attention = None
            values = torch.sigmoid(logits[:num_movers]).detach().cpu()
            probabilities = {
                agent_id: float(values[index])
                for index, agent_id in enumerate(mover_ids)
            }
            threshold = self.thresholds[mode]

            attention_edges: List[Dict[str, object]] = []
            if attention is not None:
                cpu_edges = edges.detach().cpu()
                cpu_attention = attention.detach().cpu()
                for offset in range(cpu_edges.size(1)):
                    source_index = int(cpu_edges[0, offset])
                    target_index = int(cpu_edges[1, offset])
                    heads = [
                        float(value)
                        for value in cpu_attention[offset].tolist()
                    ]
                    source_metadata = node_metadata[source_index]
                    attention_edges.append(
                        {
                            "source_kind": source_metadata["kind"],
                            "source_id": int(source_metadata["id"]),
                            "source_cell": source_metadata["cell"],
                            "target_agent": int(mover_ids[target_index]),
                            "heads": heads,
                            "mean": float(sum(heads) / len(heads)),
                        }
                    )

            passes[mode] = ModePrediction(
                mode=mode,  # type: ignore[arg-type]
                threshold=threshold,
                probabilities=probabilities,
                predictions={
                    agent_id: int(probability >= threshold)
                    for agent_id, probability in probabilities.items()
                },
                node_count=int(graph.num_nodes),
                edge_count=int(edges.size(1)),
                obstacle_sender_count=int(graph.num_obstacles),
                obstacle_message_edges=obstacle_edge_counts[mode],
                attention_edges=attention_edges,
            )

        unsafe: List[int] = []
        causes: Dict[int, str] = {}
        for agent_id in mover_ids:
            full_hit = bool(passes["full"].predictions[agent_id])
            agent_hit = bool(
                passes["agents_only"].predictions[agent_id]
            )
            obstacle_hit = bool(
                passes["obstacles_only"].predictions[agent_id]
            )
            unsafe_hit = full_hit or obstacle_hit
            if not unsafe_hit:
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


ScaledRaw5Runtime = ScaledRaw5CollisionGAT


__all__ = [
    "CollisionAssessment",
    "ModePrediction",
    "ScaledRaw5CollisionGAT",
    "ScaledRaw5Runtime",
    "resolve_cause_thresholds",
    "validate_promoted_runtime_payload",
]
