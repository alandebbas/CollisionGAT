import tempfile
import unittest
from pathlib import Path

import torch

from continuous_swept_gat.checkpoint import load_checkpoint, save_checkpoint
from continuous_swept_gat.contracts import MODEL_CONTRACT_ID
from continuous_swept_gat.entities import AgentState, Scene, SquareObstacle
from continuous_swept_gat.graph import build_graph, collate_graphs
from continuous_swept_gat.model import SweptCollisionGAT, count_parameters


def example_graph():
    return build_graph(
        Scene(
            group_id="example",
            agents=(
                AgentState(0, (0.0, 0.0), (1.0, 0.0), 0.2),
                AgentState(1, (2.0, 0.0), (2.0, 0.0), 0.2),
            ),
            obstacles=(
                SquareObstacle(1000, (0.8, 0.3), 0.1),
                SquareObstacle(1001, (20.0, 20.0), 0.5),
            ),
            stage="test",
            case_name="graph_contract",
        )
    )


class GraphAndModelTests(unittest.TestCase):
    def test_raw7_and_lossless_obstacle_selection(self):
        graph = example_graph()
        self.assertEqual(tuple(graph.x.shape), (3, 7))
        self.assertEqual(graph.selected_obstacle_ids, (1000,))
        self.assertLess(
            graph.x[graph.receiver_mask, :2].sum(dim=0).abs().max().item(),
            1.0e-6,
        )
        self.assertTrue(torch.equal(graph.x[2, :2], graph.x[2, 2:4]))
        self.assertEqual(float(graph.x[2, 4]), 0.0)
        self.assertEqual(float(graph.x[2, 6]), 1.0)
        self.assertEqual(float(graph.x[0, 6]), 0.0)
        self.assertEqual(graph.edges["all"].shape[1], 4)
        self.assertEqual(graph.edges["agent"].shape[1], 2)
        self.assertEqual(graph.edges["obstacle"].shape[1], 2)
        self.assertTrue(torch.equal(graph.y_all.bool(), graph.y_agent.bool() | graph.y_obstacle.bool()))

    def test_obstacle_mask_cannot_shift_agent_features_or_agent_view_logits(self):
        agents = (
            AgentState(0, (0.0, 0.0), (1.0, 0.0), 0.2),
            AgentState(1, (2.0, 0.0), (2.0, 0.0), 0.2),
        )
        without = build_graph(Scene(group_id="without", agents=agents))
        with_obstacle = build_graph(
            Scene(
                group_id="with",
                agents=agents,
                obstacles=(SquareObstacle(1000, (0.8, 0.5), 0.1),),
            )
        )
        self.assertEqual(with_obstacle.selected_obstacle_ids, (1000,))
        self.assertTrue(
            torch.equal(
                without.x[without.receiver_mask],
                with_obstacle.x[with_obstacle.receiver_mask],
            )
        )
        model = SweptCollisionGAT(dropout=0.0).eval()
        with torch.no_grad():
            logits_without = model(without.x, without.edges["agent"])[without.receiver_mask]
            logits_with = model(with_obstacle.x, with_obstacle.edges["agent"])[with_obstacle.receiver_mask]
        self.assertTrue(torch.allclose(logits_without, logits_with, atol=1e-6))

    def test_model_parameter_count_outputs_and_attention_normalization(self):
        graph = example_graph()
        model = SweptCollisionGAT(dropout=0.0)
        self.assertEqual(count_parameters(model), 29_381)
        model.eval()
        logits, attention = model(graph.x, graph.edges["all"], return_attention=True)
        self.assertEqual(tuple(logits.shape), (3,))
        self.assertEqual(tuple(attention.shape), (4, 4))
        destinations = graph.edges["all"][1]
        for destination in (0, 1):
            sums = attention[destinations == destination].sum(dim=0)
            self.assertTrue(torch.allclose(sums, torch.ones(4), atol=1.0e-6))

    def test_batch_offsets_do_not_cross_graphs(self):
        first = example_graph()
        second = example_graph()
        batch = collate_graphs((first, second))
        first_nodes = first.x.size(0)
        source, target = batch.edges["all"]
        self.assertFalse(bool(((source < first_nodes) & (target >= first_nodes)).any()))
        self.assertFalse(bool(((source >= first_nodes) & (target < first_nodes)).any()))

    def test_checkpoint_contract_round_trip_and_legacy_rejection(self):
        model = SweptCollisionGAT()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "valid.pt"
            save_checkpoint(path, model, {"all": 0.4, "agent": 0.5, "obstacle": 0.6}, {})
            loaded, payload = load_checkpoint(path)
            self.assertEqual(payload["model_contract_id"], MODEL_CONTRACT_ID)
            self.assertEqual(count_parameters(loaded), 29_381)

            legacy = Path(temporary) / "legacy.pt"
            torch.save({"state_dict": model.state_dict(), "model_contract_id": "endpoint_raw7"}, legacy)
            with self.assertRaisesRegex(ValueError, "intentionally incompatible"):
                load_checkpoint(legacy)

            with self.assertRaisesRegex(ValueError, "canonical MH4"):
                save_checkpoint(
                    Path(temporary) / "two_head.pt",
                    SweptCollisionGAT(num_heads=2),
                    {"all": 0.4, "agent": 0.5, "obstacle": 0.6},
                    {},
                )
            with self.assertRaisesRegex(ValueError, "exactly the keys"):
                save_checkpoint(
                    Path(temporary) / "missing_threshold.pt",
                    model,
                    {"all": 0.4},
                    {},
                )
            with self.assertRaisesRegex(ValueError, "finite and in"):
                save_checkpoint(
                    Path(temporary) / "invalid_threshold.pt",
                    model,
                    {"all": 2.0, "agent": 0.5, "obstacle": 0.6},
                    {},
                )


if __name__ == "__main__":
    unittest.main()
