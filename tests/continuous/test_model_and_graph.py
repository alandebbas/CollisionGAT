from __future__ import annotations

import hashlib
import unittest

import numpy as np
import torch

from dadence_collision_gat.collision_gnn.checkpoint import load_multihead_checkpoint
from dadence_collision_gat.collision_gnn.config import BEST_CHECKPOINT, LEGACY_CHECKPOINT
from dadence_collision_gat.collision_gnn.graph import (
    MovingState,
    ObstacleState,
    build_graph,
    endpoint_labels,
    validate_raw7_graph,
)
from dadence_collision_gat.collision_gnn.model import (
    LegacySingleHeadPairwiseGAT,
    MultiHeadPairwiseAttentionGAT,
    count_trainable_parameters,
)


def canonical_graph() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor(
        [
            [-1.40, -0.80, 1.0, 0.0, 0.70, 0.25, 0.0],
            [-0.10, -0.75, -1.0, 0.0, 0.65, 0.22, 0.0],
            [0.70, 0.90, 0.0, -1.0, 0.50, 0.30, 0.0],
            [0.80, 0.65, 0.0, 0.0, 0.00, 0.75, 1.0],
        ],
        dtype=torch.float32,
    )
    sources = []
    targets = []
    for source in range(4):
        for target in range(3):
            if source != target:
                sources.append(source)
                targets.append(target)
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    return x, edge_index

class ModelAndGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.x, cls.edge_index = canonical_graph()
        cls.legacy_payload = torch.load(
            LEGACY_CHECKPOINT, map_location="cpu", weights_only=False
        )
        cls.best_model, cls.best_payload = load_multihead_checkpoint(
            BEST_CHECKPOINT, torch.device("cpu")
        )

    def test_checkpoint_identity_and_metadata(self) -> None:
        self.assertEqual(
            hashlib.sha256(BEST_CHECKPOINT.read_bytes()).hexdigest(),
            "7076b4070cb72594a876992c805627bc6c89d1c833ca0c8c94e9421c34c1ab17",
        )
        self.assertEqual(int(self.best_payload["input_dim"]), 7)
        self.assertEqual(int(self.best_payload["num_heads"]), 4)
        self.assertFalse(bool(self.best_payload["uses_engineered_pair_features"]))
        self.assertEqual(float(self.best_payload["decision_threshold"]), 0.325)

    def test_function_preserving_legacy_to_four_head_conversion(self) -> None:
        legacy = LegacySingleHeadPairwiseGAT().eval()
        legacy.load_state_dict(self.legacy_payload["model_state_dict"])
        converted = MultiHeadPairwiseAttentionGAT(num_heads=4).eval()
        converted.initialize_from_legacy_state_dict(
            self.legacy_payload["model_state_dict"]
        )
        with torch.no_grad():
            legacy_logits = legacy(self.x, self.edge_index)
            converted_logits = converted(self.x, self.edge_index)
        self.assertTrue(
            torch.allclose(legacy_logits, converted_logits, atol=3e-6, rtol=1e-6)
        )

    def test_attention_normalizes_per_destination_and_head(self) -> None:
        with torch.no_grad():
            _, attention = self.best_model(
                self.x, self.edge_index, return_attention=True
            )
        destinations = self.edge_index[1]
        for destination in torch.unique(destinations):
            sums = attention[destinations == destination].sum(dim=0)
            self.assertTrue(torch.allclose(sums, torch.ones(4), atol=1e-6))

    def test_raw7_graph_contract_and_endpoint_label(self) -> None:
        movers = [
            MovingState(0, np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.0, 0.2),
            MovingState(1, np.array([2.0, 0.0]), np.array([-1.0, 0.0]), 1.0, 0.2),
        ]
        obstacles = [ObstacleState(1000, np.array([10.0, 10.0]), 0.75)]
        labels, events = endpoint_labels(movers, obstacles, world_size=25.0)
        graph = build_graph(movers, obstacles, labels)
        validate_raw7_graph(graph)
        self.assertEqual(tuple(graph.x.shape), (3, 7))
        self.assertEqual(labels.tolist(), [1.0, 1.0])
        self.assertEqual(events[0]["type"], "agent_agent")
        self.assertFalse(bool(graph.obstacle_mask[graph.edge_index[1]].any()))

    def test_paper_model_parameter_count(self) -> None:
        self.assertEqual(count_trainable_parameters(self.best_model), 29_381)


if __name__ == "__main__":
    unittest.main()
