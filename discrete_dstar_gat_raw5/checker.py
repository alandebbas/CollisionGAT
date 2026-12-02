"""Three-view inference adapter for the binary raw-five collision GAT.

The full graph view is the sole collision gate.  The two sender-filtered
views are counterfactual explanations that are consulted only after the full
view rejects an action; they cannot reject an action by themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch

from .checkpoint import load_raw5_checkpoint, resolve_decision_threshold
from .config import GRAPH_CONTRACT
from .dataset import DATASET_SCHEMA_VERSION
from .entities import DiscreteAgent
from .graph import MESSAGE_MODES, MessageMode, build_raw5_graph
from .grid import Cell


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
    stored = payload.get("cause_thresholds", {})
    if not isinstance(stored, Mapping):
        raise ValueError("checkpoint cause_thresholds must be a mapping")
    full_default = resolve_decision_threshold(payload)
    result = {
        "full": _threshold(
            stored.get("full", full_default),
            "full threshold",
        ),
        "agents_only": _threshold(
            stored.get("agents_only", full_default),
            "agents_only threshold",
        ),
        "obstacles_only": _threshold(
            stored.get("obstacles_only", full_default),
            "obstacles_only threshold",
        ),
    }
    for mode, value in (overrides or {}).items():
        if mode not in MESSAGE_MODES:
            raise ValueError(f"Unknown threshold mode: {mode}")
        result[mode] = _threshold(value, f"{mode} threshold override")
    return result


def validate_promoted_runtime_payload(
    payload: Mapping[str, object],
) -> None:
    """Require the provenance needed for controller-facing inference."""

    gate = payload.get("promotion_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ValueError(
            "Controller inference requires a checkpoint that passed the "
            "training promotion gate; use require_promoted=False only for "
            "an explicit diagnostic ablation"
        )
    stored = payload.get("cause_thresholds")
    if not isinstance(stored, Mapping) or set(stored) != set(MESSAGE_MODES):
        raise ValueError(
            "A promoted runtime checkpoint must store exactly the full, "
            "agents_only, and obstacles_only thresholds"
        )
    for mode in MESSAGE_MODES:
        _threshold(stored[mode], f"stored {mode} threshold")
    if payload.get("graph_contract") != GRAPH_CONTRACT:
        raise ValueError(
            "Promoted checkpoint graph contract does not match this runtime"
        )
    if payload.get("message_modes") != list(MESSAGE_MODES):
        raise ValueError(
            "Promoted checkpoint message-mode contract does not match runtime"
        )
    dataset_contract = payload.get("dataset_contract")
    if (
        not isinstance(dataset_contract, Mapping)
        or dataset_contract.get("schema_version") != DATASET_SCHEMA_VERSION
    ):
        raise ValueError(
            "Promoted checkpoint dataset schema does not match this runtime"
        )


@dataclass(frozen=True)
class ModePrediction:
    mode: MessageMode
    threshold: float
    probabilities: Dict[int, float]
    predictions: Dict[int, int]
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
        }
        if include_attention:
            result["attention_edges"] = self.attention_edges
        return result


@dataclass(frozen=True)
class CollisionAssessment:
    passes: Dict[str, ModePrediction]
    unsafe_agents: List[int]
    causes: Dict[int, str]

    def probability(self, agent_id: int, mode: str = "full") -> float:
        return self.passes[mode].probabilities[agent_id]

    def payload(self) -> Dict[str, object]:
        return {
            "unsafe_agents": self.unsafe_agents,
            "causes": {
                str(key): value for key, value in sorted(self.causes.items())
            },
            "full": self.passes["full"].payload(include_attention=True),
            "agents_only": self.passes["agents_only"].payload(),
            "obstacles_only": self.passes["obstacles_only"].payload(),
            "attribution": (
                "full view is the sole unsafe gate; sender-type "
                "counterfactuals attribute full-view rejections"
            ),
        }


class Raw5CollisionGAT:
    """Load one checkpoint and evaluate full/agent/obstacle message views."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        threshold_overrides: Mapping[str, float] | None = None,
        device: torch.device | None = None,
        require_promoted: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = device or torch.device("cpu")
        self.model, self.payload = load_raw5_checkpoint(
            self.checkpoint,
            self.device,
        )
        if require_promoted:
            validate_promoted_runtime_payload(self.payload)
        self.thresholds = resolve_cause_thresholds(
            self.payload,
            threshold_overrides,
        )

    @torch.no_grad()
    def _predict_mode(
        self,
        agents: Sequence[DiscreteAgent],
        proposals: Mapping[int, Cell],
        obstacle_cells: Iterable[Cell],
        size: int,
        mode: MessageMode,
    ) -> ModePrediction:
        graph, mover_ids, node_meta = build_raw5_graph(
            agents,
            proposals,
            obstacle_cells,
            size,
            message_mode=mode,
        )
        graph = graph.to(self.device)
        self.model.eval()
        logits, head_attention = self.model(
            graph.x,
            graph.edge_index,
            return_attention=True,
        )
        values = torch.sigmoid(logits[: len(mover_ids)]).detach().cpu()
        probabilities = {
            agent_id: float(values[index])
            for index, agent_id in enumerate(mover_ids)
        }
        threshold = self.thresholds[mode]
        predictions = {
            agent_id: int(probability >= threshold)
            for agent_id, probability in probabilities.items()
        }

        attention_edges: List[Dict[str, object]] = []
        edge_index = graph.edge_index.detach().cpu()
        attention = head_attention.detach().cpu()
        for offset in range(edge_index.size(1)):
            source_index = int(edge_index[0, offset])
            target_index = int(edge_index[1, offset])
            heads = [float(value) for value in attention[offset].tolist()]
            source = node_meta[source_index]
            attention_edges.append(
                {
                    "source_kind": source["kind"],
                    "source_id": int(source["id"]),
                    "source_cell": source["cell"],
                    "target_agent": int(mover_ids[target_index]),
                    "heads": heads,
                    "mean": float(sum(heads) / len(heads)),
                }
            )
        return ModePrediction(
            mode=mode,
            threshold=threshold,
            probabilities=probabilities,
            predictions=predictions,
            attention_edges=attention_edges,
        )

    @torch.no_grad()
    def assess(
        self,
        agents: Sequence[DiscreteAgent],
        proposals: Mapping[int, Cell],
        obstacle_cells: Iterable[Cell],
        size: int,
    ) -> CollisionAssessment:
        """Gate on the full view, then attribute its hits counterfactually.

        Exact collision labels are never consulted.  A cause-view hit while
        the full view is safe is diagnostic information only and therefore
        cannot place the agent in ``unsafe_agents``.
        """

        active_agents = [agent for agent in agents if agent.active]
        if not active_agents:
            return CollisionAssessment({}, [], {})
        passes = {
            mode: self._predict_mode(
                active_agents,
                proposals,
                obstacle_cells,
                size,
                mode,
            )
            for mode in MESSAGE_MODES
        }
        causes: Dict[int, str] = {}
        unsafe: List[int] = []
        mover_ids = sorted(passes["full"].probabilities)
        for agent_id in mover_ids:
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


__all__ = [
    "CollisionAssessment",
    "ModePrediction",
    "Raw5CollisionGAT",
    "resolve_cause_thresholds",
    "validate_promoted_runtime_payload",
]
