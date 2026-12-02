"""Dense and count-robust raw-five GAT prototypes.

``ScaledDenseRaw5GAT`` is the lowest-risk candidate: the original topology is
unchanged and only coordinate units differ.  ``CountRobustTopKRaw5GAT`` is a
predeclared challenger for the sender-count ablation.  It scores every edge
with the same pair MLP but normalizes only the strongest ``k`` incoming edges
per target/head.  This matches the sparse, existential structure of one-step
collision detection while preventing thousands of dominated senders from
diluting a relevant message.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict

import torch
from torch import nn
from torch_geometric.utils import softmax

from discrete_dstar_gat_raw5.model import (
    INPUT_DIM,
    MultiHeadPairwiseAttentionGAT,
)

from .config import COORDINATE_SCALING
from .graph import COORDINATE_SCALE, SCALED_COORDINATE_FRAME


DENSE_MODEL_TYPE = "multihead_pairwise_attention_raw5_scaled50_dense_v1"
TOPK_MODEL_TYPE = "multihead_pairwise_attention_raw5_scaled50_topk_v1"
DEFAULT_TOP_K = 16
_PAIR_COORDINATE_COLUMNS = (0, 1, 2, 3, 5, 6, 7, 8)


def topk_target_softmax(
    scores: torch.Tensor,
    target: torch.Tensor,
    *,
    num_nodes: int,
    top_k: int,
) -> torch.Tensor:
    """Target-wise softmax with at most ``top_k`` nonzero incoming weights."""

    if scores.ndim != 1 or target.ndim != 1 or scores.numel() != target.numel():
        raise ValueError("scores and target must be one-dimensional and aligned")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if scores.numel() == 0:
        return torch.zeros_like(scores)
    if target.dtype != torch.long:
        raise ValueError("target indices must use torch.long")
    if bool(((target < 0) | (target >= num_nodes)).any()):
        raise ValueError("target index lies outside num_nodes")

    selected_parts: list[torch.Tensor] = []
    for target_id in torch.unique(target, sorted=True):
        indices = torch.nonzero(target == target_id, as_tuple=False).view(-1)
        keep = min(top_k, indices.numel())
        local = torch.topk(
            scores[indices],
            k=keep,
            largest=True,
            sorted=False,
        ).indices
        selected_parts.append(indices[local])
    selected = torch.cat(selected_parts)
    selected_attention = softmax(
        scores[selected],
        target[selected],
        num_nodes=num_nodes,
    )
    return torch.zeros_like(scores).index_copy(
        0,
        selected,
        selected_attention,
    )


class ScaledDenseRaw5GAT(MultiHeadPairwiseAttentionGAT):
    """The original dense-softmax topology in fixed scaled coordinate units."""

    MODEL_TYPE = DENSE_MODEL_TYPE

    def architecture_metadata(self) -> Dict[str, object]:
        metadata = super().architecture_metadata()
        metadata.update(
            {
                "model_type": self.MODEL_TYPE,
                "coordinate_frame": SCALED_COORDINATE_FRAME,
                "coordinate_scaling": COORDINATE_SCALING,
                "coordinate_scale": COORDINATE_SCALE,
                "attention_support": "dense",
            }
        )
        return metadata


class CountRobustTopKRaw5GAT(ScaledDenseRaw5GAT):
    """Raw-five pairwise-attention GAT with bounded incoming support."""

    MODEL_TYPE = TOPK_MODEL_TYPE

    def __init__(self, *args: object, top_k: int = DEFAULT_TOP_K, **kwargs: object):
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.top_k = int(top_k)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        if x.ndim != 2 or x.size(1) != INPUT_DIM:
            raise ValueError(
                f"Expected x with shape [nodes, {INPUT_DIM}], got {tuple(x.shape)}"
            )
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, edges]")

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
            attention = topk_target_softmax(
                scores,
                target,
                num_nodes=num_nodes,
                top_k=self.top_k,
            )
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
        metadata = super().architecture_metadata()
        metadata.update(
            {
                "model_type": self.MODEL_TYPE,
                "attention_support": "top_k_per_target_per_head",
                "attention_top_k": self.top_k,
                "all_edges_scored_before_selection": True,
            }
        )
        return metadata


def _scale_linear_coordinate_columns(
    layer: nn.Module,
    columns: tuple[int, ...],
    scale: float,
) -> None:
    if not isinstance(layer, nn.Linear):
        raise TypeError("expected the first MLP module to be nn.Linear")
    with torch.no_grad():
        indices = torch.tensor(
            columns,
            dtype=torch.long,
            device=layer.weight.device,
        )
        scaled = layer.weight.index_select(1, indices) * scale
        layer.weight.index_copy_(1, indices, scaled)


def reparameterize_for_scaled_inputs(
    source: MultiHeadPairwiseAttentionGAT,
) -> ScaledDenseRaw5GAT:
    """Create a scaled-input model with the source model's exact function.

    If coordinate inputs are divided by 50, multiplying the corresponding
    first-layer columns by 50 preserves every preactivation.  This gives
    large-world fine-tuning a safe initialization instead of discarding the
    promoted small-world solution.
    """

    result = ScaledDenseRaw5GAT(
        input_dim=source.input_dim,
        hidden_dim=source.hidden_dim,
        num_heads=source.num_heads,
        dropout=source.dropout,
    )
    result.load_state_dict(deepcopy(source.state_dict()))
    _scale_linear_coordinate_columns(
        result.node_encoder[0],
        (0, 1, 2, 3),
        COORDINATE_SCALE,
    )
    for module in result.pair_message_mlps:
        _scale_linear_coordinate_columns(
            module[0],
            _PAIR_COORDINATE_COLUMNS,
            COORDINATE_SCALE,
        )
    for module in result.pair_attention_mlps:
        _scale_linear_coordinate_columns(
            module[0],
            _PAIR_COORDINATE_COLUMNS,
            COORDINATE_SCALE,
        )
    result.train(source.training)
    return result


__all__ = [
    "DEFAULT_TOP_K",
    "DENSE_MODEL_TYPE",
    "TOPK_MODEL_TYPE",
    "CountRobustTopKRaw5GAT",
    "ScaledDenseRaw5GAT",
    "reparameterize_for_scaled_inputs",
    "topk_target_softmax",
]
