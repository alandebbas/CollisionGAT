from __future__ import annotations

import unittest

import torch

from discrete_dstar_gat_raw5.checkpoint import load_raw5_checkpoint
from discrete_dstar_gat_raw5.config import PRETRAINED_CHECKPOINT as BEST_CHECKPOINT
from discrete_dstar_gat_raw5.entities import DiscreteAgent
from discrete_dstar_gat_raw5.graph import MESSAGE_MODES, build_raw5_graph
from discrete_dstar_gat_raw5_largeworld_fix.diagnostics import (
    obstacle_translation_sweep,
)
from discrete_dstar_gat_raw5_largeworld_fix.graph import (
    COORDINATE_SCALE,
    build_scaled_raw5_graph,
)
from discrete_dstar_gat_raw5_largeworld_fix.model import (
    CountRobustTopKRaw5GAT,
    reparameterize_for_scaled_inputs,
    topk_target_softmax,
)
from discrete_dstar_gat_raw5.checker import Raw5CollisionGAT
from discrete_dstar_gat_raw5_largeworld_fix.checker import (
    ScaledRaw5CollisionGAT,
)


class ScaledRawFiveGraphTests(unittest.TestCase):
    def test_exactly_five_features_and_sender_only_obstacles(self) -> None:
        agents = [
            DiscreteAgent(0, (97, 1), (99, 99)),
            DiscreteAgent(1, (40, 40), (99, 99)),
        ]
        proposals = {0: (98, 1), 1: (40, 41)}
        graph, mover_ids, _metadata = build_scaled_raw5_graph(
            agents,
            proposals,
            {(98, 1), (10, 10), (70, 80)},
            100,
        )
        self.assertEqual(mover_ids, [0, 1])
        self.assertEqual(tuple(graph.x.shape), (5, 5))
        self.assertIsNone(graph.edge_attr)
        self.assertTrue(bool(graph.sender_only_mask[graph.obstacle_mask].all()))
        self.assertFalse(bool(graph.moving_mask[graph.obstacle_mask].any()))
        self.assertEqual(
            set(graph.edge_index[1].tolist()),
            {0, 1},
        )
        self.assertLess(float(graph.x[:, :4].abs().max()), 1.0)
        # One discrete step has one fixed magnitude at every world size.
        self.assertAlmostEqual(
            float(graph.x[0, 2] - graph.x[0, 0]),
            1.0 / COORDINATE_SCALE,
            places=7,
        )

    def test_scaled_reparameterization_preserves_dense_checkpoint_function(self) -> None:
        source, _payload = load_raw5_checkpoint(
            BEST_CHECKPOINT,
            torch.device("cpu"),
        )
        source.eval()
        scaled = reparameterize_for_scaled_inputs(source)
        scaled.eval()
        agents = [
            DiscreteAgent(0, (1, 97), (99, 99)),
            DiscreteAgent(1, (48, 50), (99, 99)),
            DiscreteAgent(2, (97, 1), (99, 99)),
        ]
        proposals = {0: (2, 97), 1: (49, 50), 2: (98, 1)}
        obstacles = {
            (2, 97),
            (49, 50),
            (98, 1),
            *((index % 100, (index * 37) % 100) for index in range(200)),
        }
        for mode in MESSAGE_MODES:
            raw_graph, _, _ = build_raw5_graph(
                agents,
                proposals,
                obstacles,
                100,
                message_mode=mode,
            )
            scaled_graph, _, _ = build_scaled_raw5_graph(
                agents,
                proposals,
                obstacles,
                100,
                message_mode=mode,
            )
            with torch.no_grad():
                raw_logits = source(raw_graph.x, raw_graph.edge_index)
                scaled_logits = scaled(
                    scaled_graph.x,
                    scaled_graph.edge_index,
                )
            self.assertLessEqual(
                float((raw_logits - scaled_logits).abs().max()),
                5e-5,
            )

    def test_odd_intermediate_size_boundary_reconstructs_with_float_tolerance(
        self,
    ) -> None:
        graph, _, _ = build_scaled_raw5_graph(
            [DiscreteAgent(0, (0, 0), (54, 54))],
            {0: (1, 0)},
            {(54, 54), (0, 54), (54, 0)},
            55,
        )
        self.assertEqual(int(graph.grid_size), 55)


class CountRobustAttentionTests(unittest.TestCase):
    def test_topk_weights_are_normalized_and_ignore_dominated_distractors(self) -> None:
        base_scores = torch.tensor([8.0, 4.0, -2.0])
        base_targets = torch.zeros(3, dtype=torch.long)
        base = topk_target_softmax(
            base_scores,
            base_targets,
            num_nodes=1,
            top_k=2,
        )
        extended_scores = torch.tensor([8.0, 4.0, -2.0, -5.0, -8.0, -20.0])
        extended_targets = torch.zeros(6, dtype=torch.long)
        extended = topk_target_softmax(
            extended_scores,
            extended_targets,
            num_nodes=1,
            top_k=2,
        )
        self.assertTrue(torch.equal(base[:2], extended[:2]))
        self.assertEqual(float(base[2]), 0.0)
        self.assertTrue(bool((extended[2:] == 0).all()))
        self.assertAlmostEqual(float(extended.sum()), 1.0, places=7)

    def test_topk_model_scores_all_edges_but_keeps_bounded_support(self) -> None:
        model = CountRobustTopKRaw5GAT(top_k=3)
        model.eval()
        agents = [DiscreteAgent(0, (10, 10), (20, 20))]
        proposals = {0: (11, 10)}
        obstacles = {(x, 12) for x in range(20)}
        graph, _, _ = build_scaled_raw5_graph(
            agents,
            proposals,
            obstacles,
            25,
            message_mode="obstacles_only",
        )
        with torch.no_grad():
            logits, attention = model(
                graph.x,
                graph.edge_index,
                return_attention=True,
            )
        self.assertEqual(logits.numel(), graph.num_nodes)
        self.assertEqual(attention.size(0), graph.edge_index.size(1))
        for head in range(model.num_heads):
            self.assertLessEqual(
                int((attention[:, head] > 0).sum()),
                model.top_k,
            )
            self.assertAlmostEqual(
                float(attention[:, head].sum()),
                1.0,
                places=6,
            )


class ExistingCheckpointDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.checker = Raw5CollisionGAT(BEST_CHECKPOINT)
        cls.scaled_checker = ScaledRaw5CollisionGAT(BEST_CHECKPOINT)

    def test_translation_probe_reproduces_large_coordinate_failure(self) -> None:
        points = obstacle_translation_sweep(
            self.checker,
            obstacle_count=160,
        )
        by_current = {point.current: point for point in points}
        center = by_current[(49, 49)]
        lower_right = by_current[(97, 1)]
        self.assertEqual(center.prediction, 1)
        self.assertEqual(lower_right.prediction, 0)
        self.assertGreater(center.probability, 0.999)
        self.assertLess(lower_right.probability, 0.5)

    def test_normalized_checker_is_a_safe_parity_initialization_not_a_fake_fix(
        self,
    ) -> None:
        agents = [DiscreteAgent(0, (97, 1), (99, 99))]
        proposals = {0: (98, 1)}
        obstacles = {(98, 1)}
        obstacles.update(
            (index % 100, (index * 37) % 100)
            for index in range(160)
            if (index % 100, (index * 37) % 100) != (97, 1)
        )
        reference = self.checker.assess(
            agents,
            proposals,
            obstacles,
            100,
        )
        scaled = self.scaled_checker.assess(
            agents,
            proposals,
            obstacles,
            100,
        )
        for mode in MESSAGE_MODES:
            self.assertLessEqual(
                abs(
                    reference.passes[mode].probabilities[0]
                    - scaled.passes[mode].probabilities[0]
                ),
                5e-6,
            )
            self.assertEqual(
                reference.passes[mode].predictions,
                scaled.passes[mode].predictions,
            )
        # This known coordinate-OOD obstacle entry remains missed before
        # fine-tuning. Unit conversion alone is not presented as a repair.
        self.assertNotIn(0, reference.unsafe_agents)
        self.assertEqual(reference.unsafe_agents, scaled.unsafe_agents)
        self.assertEqual(reference.causes, scaled.causes)


if __name__ == "__main__":
    unittest.main()
