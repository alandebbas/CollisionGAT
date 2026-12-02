"""Raw-five version of the project's four-head pairwise-attention GAT.

The message-passing architecture is unchanged from the promoted raw-seven
model.  Only the node input width changes from seven to five:

    [current_x, current_y, future_x, future_y, is_obstacle]

Coordinates are expressed in a fixed grid-centered world frame by the graph
builder.  The origin depends only on grid size, never on which entities are
present.  The network constructs no relative displacement, distance,
collision-margin, or other pair feature; each pair MLP receives only the
concatenated raw source and target rows.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import Dropout, LayerNorm, Linear, ReLU, Sequential
from torch_geometric.utils import softmax


INPUT_DIM = 5
HIDDEN_DIM = 64
NUM_HEADS = 4
HEAD_DIM = HIDDEN_DIM // NUM_HEADS
DROPOUT = 0.10

MODEL_TYPE = "multihead_pairwise_attention_raw5_discrete_v1"
NODE_FEATURES = (
    "current_x",
    "current_y",
    "future_x",
    "future_y",
    "is_obstacle",
)
COORDINATE_FRAME = "fixed_grid_center_origin_v1"
COORDINATE_SCALING = "none"


def make_message_mlp(
    pair_dim: int,
    hidden_dim: int,
    dropout: float,
    output_dim: int,
) -> Sequential:
    return Sequential(
        Linear(pair_dim, hidden_dim),
        ReLU(),
        Dropout(dropout),
        Linear(hidden_dim, output_dim),
        ReLU(),
    )


def make_attention_mlp(
    pair_dim: int,
    hidden_dim: int,
    dropout: float,
) -> Sequential:
    return Sequential(
        Linear(pair_dim, hidden_dim),
        ReLU(),
        Dropout(dropout),
        Linear(hidden_dim, 1),
    )


class MultiHeadPairwiseAttentionGAT(nn.Module):
    """Width-preserving four-head collision GAT over raw-five node rows."""

    MODEL_TYPE = MODEL_TYPE

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_heads: int = NUM_HEADS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if input_dim != INPUT_DIM:
            raise ValueError(
                f"Raw-five GAT requires input_dim={INPUT_DIM}, got {input_dim}"
            )
        if hidden_dim != HIDDEN_DIM:
            raise ValueError(
                f"Raw-five MH4 contract requires hidden_dim={HIDDEN_DIM}, "
                f"got {hidden_dim}"
            )
        if num_heads != NUM_HEADS:
            raise ValueError(
                f"Raw-five MH4 contract requires num_heads={NUM_HEADS}, "
                f"got {num_heads}"
            )
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be within [0, 1)")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.dropout = float(dropout)

        pair_dim = 2 * self.input_dim
        self.node_encoder = Sequential(
            Linear(self.input_dim, self.hidden_dim),
            ReLU(),
            Linear(self.hidden_dim, self.hidden_dim),
            ReLU(),
        )
        self.pair_message_mlps = nn.ModuleList(
            make_message_mlp(
                pair_dim,
                self.hidden_dim,
                self.dropout,
                self.head_dim,
            )
            for _ in range(self.num_heads)
        )
        self.pair_attention_mlps = nn.ModuleList(
            make_attention_mlp(pair_dim, self.hidden_dim, self.dropout)
            for _ in range(self.num_heads)
        )
        self.update_mlp = Sequential(
            Linear(2 * self.hidden_dim, self.hidden_dim),
            ReLU(),
            Dropout(self.dropout),
            Linear(self.hidden_dim, self.hidden_dim),
            ReLU(),
        )
        self.norm = LayerNorm(self.hidden_dim)
        self.classifier = Linear(self.hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        if x.ndim != 2 or x.size(1) != self.input_dim:
            raise ValueError(
                f"Expected x with shape [nodes, {self.input_dim}], "
                f"got {tuple(x.shape)}"
            )
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(
                "edge_index must have shape [2, edges], "
                f"got {tuple(edge_index.shape)}"
            )

        num_nodes = x.size(0)
        source, target = edge_index
        pair_input = torch.cat((x[source], x[target]), dim=1)

        aggregated_heads = []
        attention_heads = []
        for message_mlp, attention_mlp in zip(
            self.pair_message_mlps,
            self.pair_attention_mlps,
        ):
            messages = message_mlp(pair_input)
            scores = attention_mlp(pair_input).view(-1)
            attention = softmax(scores, target, num_nodes=num_nodes)

            aggregated = torch.zeros(
                num_nodes,
                self.head_dim,
                dtype=x.dtype,
                device=x.device,
            )
            aggregated.index_add_(
                0,
                target,
                messages * attention.unsqueeze(-1),
            )
            aggregated_heads.append(aggregated)
            attention_heads.append(attention)

        mixed_messages = torch.cat(aggregated_heads, dim=1)
        self_embedding = self.node_encoder(x)
        updated = self.update_mlp(
            torch.cat((self_embedding, mixed_messages), dim=1)
        )
        hidden = self.norm(updated + self_embedding)
        logits = self.classifier(hidden).view(-1)

        if return_attention:
            return logits, torch.stack(attention_heads, dim=1)
        return logits

    def architecture_metadata(self) -> Dict[str, object]:
        return {
            "model_type": self.MODEL_TYPE,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "dropout": self.dropout,
            "uses_engineered_pair_features": False,
            "node_features": list(NODE_FEATURES),
            "coordinate_frame": COORDINATE_FRAME,
            "coordinate_scaling": COORDINATE_SCALING,
            "obstacle_type_encoding": "binary_is_obstacle",
        }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


__all__ = [
    "COORDINATE_FRAME",
    "COORDINATE_SCALING",
    "DROPOUT",
    "HEAD_DIM",
    "HIDDEN_DIM",
    "INPUT_DIM",
    "MODEL_TYPE",
    "MultiHeadPairwiseAttentionGAT",
    "NODE_FEATURES",
    "NUM_HEADS",
    "count_trainable_parameters",
]
