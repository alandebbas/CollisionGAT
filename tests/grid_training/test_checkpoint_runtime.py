"""Focused contract and inference tests for the scaled runtime boundary."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from discrete_dstar_gat_raw5.config import PRETRAINED_CHECKPOINT as RAW_CHECKPOINT
from discrete_dstar_gat_raw5.entities import DiscreteAgent

from discrete_dstar_gat_raw5_largeworld_fix.checkpoint import (
    load_scaled_checkpoint,
    save_scaled_checkpoint,
    serialize_scaled_checkpoint,
)
from discrete_dstar_gat_raw5_largeworld_fix.config import (
    COORDINATE_FRAME,
    COORDINATE_SCALE,
    COORDINATE_SCALING,
    GRAPH_CONTRACT,
    MESSAGE_MODES,
    SAFETY_GATE_POLICY,
)
from discrete_dstar_gat_raw5_largeworld_fix.dataset import (
    DATASET_SCHEMA_VERSION,
)
from discrete_dstar_gat_raw5_largeworld_fix.graph import (
    build_scaled_raw5_graph,
)
from discrete_dstar_gat_raw5_largeworld_fix.model import (
    CountRobustTopKRaw5GAT,
    DENSE_MODEL_TYPE,
    ScaledDenseRaw5GAT,
)
from discrete_dstar_gat_raw5_largeworld_fix.runtime import (
    ScaledRaw5CollisionGAT,
)


def _promoted_metadata() -> dict[str, object]:
    return {
        "decision_threshold": 0.51,
        "cause_thresholds": {
            "full": 0.52,
            "agents_only": 0.53,
            "obstacles_only": 0.54,
        },
        "promotion_gate": {
            "passed": True,
            "sealed_test_used_for_decision": False,
        },
        "safety_gate_policy": SAFETY_GATE_POLICY,
        "training_seed": 20260725,
    }


class ScaledCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(712)
        self.model = ScaledDenseRaw5GAT()

    def test_round_trip_stamps_and_loads_exact_scaled_dense_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scaled.pt"
            payload = save_scaled_checkpoint(
                path,
                self.model,
                _promoted_metadata(),
            )
            loaded, stored = load_scaled_checkpoint(path)
            self.assertEqual(payload["model_type"], DENSE_MODEL_TYPE)
            self.assertEqual(payload["node_features"], [
                "current_x",
                "current_y",
                "future_x",
                "future_y",
                "is_obstacle",
            ])
            self.assertEqual(payload["coordinate_frame"], COORDINATE_FRAME)
            self.assertEqual(payload["coordinate_scaling"], COORDINATE_SCALING)
            self.assertEqual(payload["coordinate_scale"], COORDINATE_SCALE)
            self.assertEqual(payload["attention_support"], "dense")
            self.assertEqual(payload["graph_contract"], GRAPH_CONTRACT)
            self.assertEqual(payload["message_modes"], list(MESSAGE_MODES))
            self.assertEqual(
                payload["dataset_contract"]["schema_version"],
                DATASET_SCHEMA_VERSION,
            )
            self.assertIs(type(loaded), ScaledDenseRaw5GAT)
            self.assertFalse(loaded.training)
            self.assertEqual(stored["cause_thresholds"], payload["cause_thresholds"])
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[key]))

    def test_rejects_wrong_units_old_checkpoint_and_topk_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "coordinate_scale"):
            serialize_scaled_checkpoint(
                self.model,
                {"coordinate_scale": 100.0},
            )
        with self.assertRaisesRegex(TypeError, "exactly ScaledDenseRaw5GAT"):
            serialize_scaled_checkpoint(CountRobustTopKRaw5GAT())
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            load_scaled_checkpoint(RAW_CHECKPOINT)

    def test_runtime_requires_promotion_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostic.pt"
            save_scaled_checkpoint(path, self.model)
            with self.assertRaisesRegex(ValueError, "promotion gate"):
                ScaledRaw5CollisionGAT(path)
            diagnostic = ScaledRaw5CollisionGAT(
                path,
                require_promoted=False,
            )
            self.assertFalse(diagnostic.require_promoted)


class ScaledRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(991)
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "promoted.pt"
        save_scaled_checkpoint(
            cls.path,
            ScaledDenseRaw5GAT(),
            _promoted_metadata(),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    @staticmethod
    def _scene(obstacle_count: int = 321):
        agents = [
            DiscreteAgent(0, (97, 1), (99, 99)),
            DiscreteAgent(1, (40, 40), (99, 99)),
        ]
        proposals = {0: (98, 1), 1: (40, 41)}
        excluded = {
            *(agent.cell for agent in agents),
            *proposals.values(),
        }
        obstacles = {(98, 1)}
        for x in range(100):
            for y in range(100):
                cell = (x, y)
                if cell in excluded or cell in obstacles:
                    continue
                obstacles.add(cell)
                if len(obstacles) >= obstacle_count:
                    return agents, proposals, obstacles
        raise AssertionError("unable to build test obstacle set")

    def test_three_views_match_manual_dense_inference_without_obstacle_cap(
        self,
    ) -> None:
        agents, proposals, obstacles = self._scene()
        runtime = ScaledRaw5CollisionGAT(self.path)
        assessment = runtime.assess(
            agents,
            proposals,
            obstacles,
            100,
        )
        self.assertEqual(set(assessment.passes), set(MESSAGE_MODES))
        self.assertGreater(len(obstacles), 160)
        expected_obstacle_edges = len(obstacles) * len(agents)
        self.assertEqual(
            assessment.passes["full"].obstacle_message_edges,
            expected_obstacle_edges,
        )
        self.assertEqual(
            assessment.passes["obstacles_only"].edge_count,
            expected_obstacle_edges,
        )
        self.assertEqual(
            assessment.passes["agents_only"].obstacle_message_edges,
            0,
        )
        self.assertEqual(
            assessment.passes["full"].edge_count,
            expected_obstacle_edges + 2,
        )

        for mode in MESSAGE_MODES:
            graph, mover_ids, _ = build_scaled_raw5_graph(
                agents,
                proposals,
                obstacles,
                100,
                message_mode=mode,
            )
            with torch.no_grad():
                expected = torch.sigmoid(
                    runtime.model(graph.x, graph.edge_index)[: len(mover_ids)]
                )
            observed = torch.tensor(
                [
                    assessment.passes[mode].probabilities[agent_id]
                    for agent_id in mover_ids
                ]
            )
            self.assertTrue(
                torch.allclose(expected, observed, rtol=0.0, atol=1e-7)
            )

    def test_attention_payload_contains_every_obstacle_to_mover_edge(self) -> None:
        agents, proposals, obstacles = self._scene(obstacle_count=7)
        runtime = ScaledRaw5CollisionGAT(self.path)
        assessment = runtime.assess(
            agents,
            proposals,
            obstacles,
            100,
            include_attention=True,
        )
        obstacle_pass = assessment.passes["obstacles_only"]
        self.assertEqual(
            len(obstacle_pass.attention_edges),
            len(obstacles) * len(agents),
        )
        self.assertTrue(
            all(
                edge["source_kind"] == "obstacle"
                for edge in obstacle_pass.attention_edges
            )
        )
        pairs = {
            (tuple(edge["source_cell"]), edge["target_agent"])
            for edge in obstacle_pass.attention_edges
        }
        self.assertEqual(
            pairs,
            {
                (cell, agent.agent_id)
                for cell in obstacles
                for agent in agents
            },
        )

    def test_obstacle_view_can_veto_but_agent_view_cannot(self) -> None:
        agents, proposals, obstacles = self._scene(obstacle_count=5)
        obstacle_veto = ScaledRaw5CollisionGAT(
            self.path,
            threshold_overrides={
                "full": 1.0,
                "agents_only": 0.0,
                "obstacles_only": 0.0,
            },
        ).assess(agents, proposals, obstacles, 100)
        self.assertEqual(obstacle_veto.unsafe_agents, [0, 1])
        self.assertEqual(set(obstacle_veto.causes.values()), {"mixed"})
        self.assertTrue(
            all(
                prediction == 1
                for prediction in obstacle_veto.passes[
                    "obstacles_only"
                ].predictions.values()
            )
        )

        agent_only_hit = ScaledRaw5CollisionGAT(
            self.path,
            threshold_overrides={
                "full": 1.0,
                "agents_only": 0.0,
                "obstacles_only": 1.0,
            },
        ).assess(agents, proposals, obstacles, 100)
        self.assertEqual(agent_only_hit.unsafe_agents, [])
        self.assertEqual(set(agent_only_hit.causes.values()), {"safe"})


if __name__ == "__main__":
    unittest.main()
