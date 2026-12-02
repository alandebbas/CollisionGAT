from copy import deepcopy
from typing import Dict

import torch
from torch import nn
from torch.nn import Dropout, LayerNorm, Linear, ReLU, Sequential
from torch_geometric.utils import softmax


def make_message_mlp(
    pair_dim: int,
    hidden_dim: int,
    dropout: float,
    output_dim: int | None = None,
) -> Sequential:
    if output_dim is None:
        output_dim = hidden_dim
    return Sequential(
        Linear(pair_dim, hidden_dim),
        ReLU(),
        Dropout(dropout),
        Linear(hidden_dim, output_dim),
        ReLU(),
    )


def make_attention_mlp(pair_dim: int, hidden_dim: int, dropout: float) -> Sequential:
    return Sequential(
        Linear(pair_dim, hidden_dim),
        ReLU(),
        Dropout(dropout),
        Linear(hidden_dim, 1),
    )


class LegacySingleHeadPairwiseGAT(nn.Module):
    """Exact local representation of the legacy seven-feature checkpoint."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 64,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        pair_dim = 2 * input_dim
        self.node_encoder = Sequential(
            Linear(input_dim, hidden_dim),
            ReLU(),
            Linear(hidden_dim, hidden_dim),
            ReLU(),
        )
        self.pair_message_mlp = make_message_mlp(pair_dim, hidden_dim, dropout)
        self.pair_attention_mlp = make_attention_mlp(pair_dim, hidden_dim, dropout)
        self.update_mlp = Sequential(
            Linear(2 * hidden_dim, hidden_dim),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_dim, hidden_dim),
            ReLU(),
        )
        self.norm = LayerNorm(hidden_dim)
        self.classifier = Linear(hidden_dim, 1)

    def forward(self, x, edge_index, return_attention: bool = False):
        num_nodes = x.size(0)
        src, dst = edge_index
        pair_input = torch.cat((x[src], x[dst]), dim=1)

        messages = self.pair_message_mlp(pair_input)
        scores = self.pair_attention_mlp(pair_input).view(-1)
        attention = softmax(scores, dst)

        aggregated = torch.zeros(
            num_nodes,
            self.hidden_dim,
            dtype=x.dtype,
            device=x.device,
        )
        aggregated.index_add_(0, dst, messages * attention.unsqueeze(-1))

        self_embedding = self.node_encoder(x)
        updated = self.update_mlp(torch.cat((self_embedding, aggregated), dim=1))
        hidden = self.norm(updated + self_embedding)
        logits = self.classifier(hidden).view(-1)

        if return_attention:
            return logits, attention
        return logits


class MultiHeadPairwiseAttentionGAT(nn.Module):
    """
    True multi-head pairwise-attention GNN using only raw node features.

    Every head has its own message MLP and attention MLP operating on
    [x_source, x_target]. No relative, future, distance, or margin features
    are constructed or passed to the network.

    Each head emits hidden_dim / num_heads message channels. Concatenating
    all head aggregates recreates the legacy hidden width. Legacy message
    channels are divided across heads, making conversion function-preserving.
    """

    MODEL_TYPE = "multihead_pairwise_attention_raw7_v1"

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.10,
    ):
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be positive")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        pair_dim = 2 * input_dim
        self.node_encoder = Sequential(
            Linear(input_dim, hidden_dim),
            ReLU(),
            Linear(hidden_dim, hidden_dim),
            ReLU(),
        )
        self.pair_message_mlps = nn.ModuleList(
            make_message_mlp(
                pair_dim,
                hidden_dim,
                dropout,
                output_dim=self.head_dim,
            )
            for _ in range(num_heads)
        )
        self.pair_attention_mlps = nn.ModuleList(
            make_attention_mlp(pair_dim, hidden_dim, dropout)
            for _ in range(num_heads)
        )
        self.update_mlp = Sequential(
            Linear(2 * hidden_dim, hidden_dim),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_dim, hidden_dim),
            ReLU(),
        )
        self.norm = LayerNorm(hidden_dim)
        self.classifier = Linear(hidden_dim, 1)

    @torch.no_grad()
    def initialize_from_legacy_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        head_noise_std: float = 0.0,
        noise_seed: int = 0,
    ) -> None:
        legacy = LegacySingleHeadPairwiseGAT(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        legacy.load_state_dict(state_dict)

        self.node_encoder.load_state_dict(legacy.node_encoder.state_dict())
        self.update_mlp.load_state_dict(legacy.update_mlp.state_dict())
        self.norm.load_state_dict(legacy.norm.state_dict())
        self.classifier.load_state_dict(legacy.classifier.state_dict())

        generator = torch.Generator(device="cpu")
        generator.manual_seed(noise_seed)

        for head_idx, (message_mlp, attention_mlp) in enumerate(
            zip(self.pair_message_mlps, self.pair_attention_mlps)
        ):
            message_mlp[0].load_state_dict(
                deepcopy(legacy.pair_message_mlp[0].state_dict())
            )
            channel_start = head_idx * self.head_dim
            channel_stop = channel_start + self.head_dim
            message_mlp[3].weight.copy_(
                legacy.pair_message_mlp[3].weight[channel_start:channel_stop]
            )
            message_mlp[3].bias.copy_(
                legacy.pair_message_mlp[3].bias[channel_start:channel_stop]
            )
            attention_mlp.load_state_dict(deepcopy(legacy.pair_attention_mlp.state_dict()))

            if head_noise_std > 0.0 and head_idx > 0:
                for parameter in list(message_mlp.parameters()) + list(attention_mlp.parameters()):
                    noise = torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=parameter.dtype,
                        device="cpu",
                    ).to(parameter.device)
                    parameter.add_(head_noise_std * noise)

    def forward(self, x, edge_index, return_attention: bool = False):
        num_nodes = x.size(0)
        src, dst = edge_index
        pair_input = torch.cat((x[src], x[dst]), dim=1)

        aggregated_heads = []
        attention_heads = []

        for message_mlp, attention_mlp in zip(
            self.pair_message_mlps,
            self.pair_attention_mlps,
        ):
            messages = message_mlp(pair_input)
            scores = attention_mlp(pair_input).view(-1)
            attention = softmax(scores, dst)

            aggregated = torch.zeros(
                num_nodes,
                self.head_dim,
                dtype=x.dtype,
                device=x.device,
            )
            aggregated.index_add_(0, dst, messages * attention.unsqueeze(-1))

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
            "node_features": [
                "centered_x",
                "centered_y",
                "dx",
                "dy",
                "speed",
                "radius_or_half_size",
                "is_obstacle",
            ],
        }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
