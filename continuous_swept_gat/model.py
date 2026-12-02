"""Pure-PyTorch four-head pairwise-attention node classifier."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .contracts import FEATURE_NAMES, MODEL_CONTRACT_ID


def _message_mlp(pair_dim: int, hidden_dim: int, head_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(pair_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, head_dim),
        nn.ReLU(),
    )


def _attention_mlp(pair_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(pair_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def destination_softmax(
    scores: torch.Tensor,
    destinations: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Stable softmax over incoming edges for each destination node."""

    if scores.ndim != 1 or destinations.ndim != 1 or scores.shape != destinations.shape:
        raise ValueError("scores and destinations must be matching vectors")
    if scores.numel() == 0:
        return scores
    maxima = torch.full(
        (num_nodes,),
        -torch.inf,
        dtype=scores.dtype,
        device=scores.device,
    )
    maxima.scatter_reduce_(0, destinations, scores, reduce="amax", include_self=True)
    exponentials = torch.exp(scores - maxima[destinations])
    denominators = torch.zeros(
        num_nodes, dtype=scores.dtype, device=scores.device
    )
    denominators.index_add_(0, destinations, exponentials)
    return exponentials / denominators[destinations].clamp_min(1.0e-12)


class SweptCollisionGAT(nn.Module):
    """Raw-seven, four-head pairwise-attention GAT with concatenated heads."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if input_dim != len(FEATURE_NAMES):
            raise ValueError("This model contract requires exactly seven features")
        if num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by a positive num_heads")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        pair_dim = 2 * input_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.message_mlps = nn.ModuleList(
            _message_mlp(pair_dim, hidden_dim, self.head_dim, dropout)
            for _ in range(num_heads)
        )
        self.attention_mlps = nn.ModuleList(
            _attention_mlp(pair_dim, hidden_dim, dropout)
            for _ in range(num_heads)
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 2 or x.size(1) != self.input_dim:
            raise ValueError(f"Expected x [nodes,{self.input_dim}]")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2,edges]")
        num_nodes = x.size(0)
        source, destination = edge_index
        pair = torch.cat((x[source], x[destination]), dim=1)
        aggregates = []
        attentions = []
        for message_mlp, attention_mlp in zip(self.message_mlps, self.attention_mlps):
            messages = message_mlp(pair)
            scores = attention_mlp(pair).reshape(-1)
            attention = destination_softmax(scores, destination, num_nodes)
            aggregate = torch.zeros(
                (num_nodes, self.head_dim), dtype=x.dtype, device=x.device
            )
            aggregate.index_add_(
                0, destination, messages * attention.unsqueeze(-1)
            )
            aggregates.append(aggregate)
            attentions.append(attention)

        mixed_messages = torch.cat(aggregates, dim=1)
        self_embedding = self.node_encoder(x)
        update = self.update_mlp(torch.cat((self_embedding, mixed_messages), dim=1))
        hidden = self.norm(update + self_embedding)
        logits = self.classifier(hidden).reshape(-1)
        if return_attention:
            return logits, torch.stack(attentions, dim=1)
        return logits

    def metadata(self) -> Dict[str, object]:
        return {
            "model_contract_id": MODEL_CONTRACT_ID,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "dropout": self.dropout,
            "feature_names": list(FEATURE_NAMES),
            "head_aggregation": "concatenation",
            "engineered_relative_features": False,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

