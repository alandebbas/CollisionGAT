"""Dense normalized-coordinate inference adapter.

The constructor starts from the promoted raw-coordinate checkpoint and applies
the function-preserving first-layer reparameterization. Before fine-tuning,
this is intentionally a parity adapter rather than a claimed repair: changing
coordinate units cannot change predictions if weights are compensated.

After training, callers may inject a ``ScaledDenseRaw5GAT`` through ``model``
while retaining the same three-view threshold and attribution policy. Exact
collision geometry is never consulted by this runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch

from discrete_dstar_gat_raw5.checker import ModePrediction, Raw5CollisionGAT
from discrete_dstar_gat_raw5.entities import DiscreteAgent
from discrete_dstar_gat_raw5.graph import MessageMode
from discrete_dstar_gat_raw5.grid import Cell

from .graph import build_scaled_raw5_graph
from .model import ScaledDenseRaw5GAT, reparameterize_for_scaled_inputs


class ScaledRaw5CollisionGAT(Raw5CollisionGAT):
    """Same dense four-head GAT and policy with normalized raw-five inputs."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        threshold_overrides: Mapping[str, float] | None = None,
        device: torch.device | None = None,
        require_promoted: bool = True,
        model: ScaledDenseRaw5GAT | None = None,
    ) -> None:
        super().__init__(
            checkpoint,
            threshold_overrides=threshold_overrides,
            device=device,
            require_promoted=require_promoted,
        )
        if model is None:
            self.model = reparameterize_for_scaled_inputs(self.model).to(
                self.device
            )
            self.initialization = "function_preserving_promoted_raw5"
        else:
            self.model = model.to(self.device)
            self.initialization = "injected_scaled_dense_model"
        self.model.eval()

    @torch.no_grad()
    def _predict_mode(
        self,
        agents: Sequence[DiscreteAgent],
        proposals: Mapping[int, Cell],
        obstacle_cells: Iterable[Cell],
        size: int,
        mode: MessageMode,
    ) -> ModePrediction:
        graph, mover_ids, node_meta = build_scaled_raw5_graph(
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


__all__ = ["ScaledRaw5CollisionGAT"]
