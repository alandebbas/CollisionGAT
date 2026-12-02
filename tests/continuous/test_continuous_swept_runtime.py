from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dadence_collision_gat.collision_gnn.model import (
    MultiHeadPairwiseAttentionGAT,
)
from dadence_collision_gat.continuous_benchmark.swept_runtime import (
    LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    SWEPT_FEATURE_NAMES,
    SWEPT_GRAPH_CONTRACT_ID,
    SWEPT_MODEL_CONTRACT_ID,
    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    SweptFeatureAdapter,
    SweptTypedFeatureAdapter,
    analytical_empty_view_safe_logits,
    load_swept_typed_runtime_bundle,
    swept_attainable_agent_edge_mask,
    swept_attainable_obstacle_edge_mask,
    swept_aabb_agent_edge_mask,
    swept_aabb_obstacle_edge_mask,
    to_declared_position_features,
)
from dadence_collision_gat.world.continuous_square_waypoints import (
    minimum_segment_square_distance,
)


class _RecordingAttentionModel(torch.nn.Module):
    def __init__(self, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.last_edge_index: torch.Tensor | None = None

    def forward(self, x, edge_index, return_attention=False):
        self.last_edge_index = edge_index.detach().clone()
        logits = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        if not return_attention:
            return logits
        attention = torch.arange(
            1,
            edge_index.size(1) * self.heads + 1,
            dtype=x.dtype,
            device=x.device,
        ).reshape(edge_index.size(1), self.heads)
        return logits, attention


class _TypedRecordingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[torch.Tensor] = []
        self.view_probabilities = (
            torch.tensor([0.70, 0.20, 0.20, 0.10]),
            torch.tensor([0.10, 0.90, 0.20, 0.10]),
        )

    def forward(self, x, edge_index, return_attention=False):
        call_index = len(self.calls)
        self.calls.append(edge_index.detach().clone())
        logits = torch.logit(self.view_probabilities[call_index]).to(
            dtype=x.dtype,
            device=x.device,
        )
        if not return_attention:
            return logits
        start = 1 if call_index == 0 else 101
        attention = torch.arange(
            start,
            start + edge_index.size(1) * 2,
            dtype=x.dtype,
            device=x.device,
        ).reshape(edge_index.size(1), 2)
        return logits, attention


class _AlwaysPositiveModel(torch.nn.Module):
    def forward(self, x, edge_index, return_attention=False):
        logits = torch.full(
            (x.size(0),), 10.0, dtype=x.dtype, device=x.device
        )
        if not return_attention:
            return logits
        return logits, torch.ones(
            (edge_index.size(1), 2), dtype=x.dtype, device=x.device
        )


class ContinuousSweptRuntimeTests(unittest.TestCase):
    @staticmethod
    def _write_threshold_artifact(
        path: Path,
        checkpoint_sha256: str,
        *,
        agent_threshold: float = 0.30,
        obstacle_threshold: float = 0.80,
    ) -> None:
        payload = {
            "schema_version": "deployment_controller_threshold_candidates_v1",
            "status": "complete",
            "source_checkpoint": {"sha256": checkpoint_sha256},
            "dataset": {
                "contract_id": "test-dataset-v5",
                "graph_contract_id": SWEPT_GRAPH_CONTRACT_ID,
                "generator_version": "test-generator-v5",
                "manifest_sha256": "1" * 64,
                "generated_splits": ["calibration"],
                "non_calibration_groups_generated": False,
            },
            "checkpoint_zero_false_negative_calibration": {
                "thresholds": {
                    "all": 0.40,
                    "agent": 0.20,
                    "obstacle": obstacle_threshold,
                }
            },
            "controller_development_candidate": {
                "runtime_inference_mode": "agent_only_or_obstacle_only",
                "agent": {
                    "threshold": agent_threshold,
                    "calibration": {
                        "threshold": agent_threshold,
                        "fn": 1,
                        "max_false_negatives": 1,
                    },
                },
                "obstacle": {
                    "threshold": obstacle_threshold,
                    "calibration": {
                        "threshold": obstacle_threshold,
                        "fn": 0,
                    },
                    "policy": "retain_checkpoint_zero_false_negative_threshold",
                },
            },
            "data_usage": {
                "training_split_used": False,
                "validation_split_used": False,
                "calibration_split_used": True,
                "sealed_test_split_used": False,
                "controller_benchmark_used": False,
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_direction_speed_is_converted_to_declared_position(self) -> None:
        # Runtime positions are deliberately centered around all three nodes,
        # not around the two receivers.  The adapter must correct the origin.
        runtime = torch.tensor(
            [
                [-2.0, 0.0, 1.0, 0.0, 0.5, 0.2, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.25, 0.3, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )

        converted = to_declared_position_features(runtime)

        torch.testing.assert_close(converted[0, :2], torch.tensor([-1.0, 0.0]))
        torch.testing.assert_close(converted[0, 2:4], torch.tensor([-0.5, 0.0]))
        torch.testing.assert_close(converted[1, :2], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(converted[1, 2:4], torch.tensor([1.0, 0.25]))
        torch.testing.assert_close(converted[2, :2], torch.tensor([3.0, 0.0]))
        torch.testing.assert_close(converted[2, 2:4], torch.tensor([3.0, 0.0]))
        torch.testing.assert_close(converted[:, 4], torch.tensor([0.5, 0.25, 0.0]))
        torch.testing.assert_close(converted[:, 5:], runtime[:, 5:])

    def test_requires_a_receiving_agent(self) -> None:
        obstacle = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0]],
            dtype=torch.float32,
        )
        with self.assertRaisesRegex(ValueError, "receiving agent"):
            to_declared_position_features(obstacle)

    def test_obstacle_near_one_receiver_does_not_message_distant_receiver(self) -> None:
        swept = torch.tensor(
            [
                [0.0, 0.0, 0.9, 0.0, 0.9, 0.2, 0.0],
                [10.0, 0.0, 10.0, 0.0, 0.0, 0.2, 0.0],
                [1.5, 0.0, 1.5, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        edges = torch.tensor(
            [[1, 0, 2, 2], [0, 1, 0, 1]],
            dtype=torch.long,
        )
        self.assertEqual(
            swept_attainable_obstacle_edge_mask(swept, edges).tolist(),
            [True, True, True, False],
        )

    def test_true_swept_obstacle_collision_retains_edge(self) -> None:
        swept = torch.tensor(
            [
                [0.0, 0.0, 0.9, 0.0, 0.9, 0.2, 0.0],
                [1.5, 0.0, 1.5, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        edge = torch.tensor([[1], [0]], dtype=torch.long)
        self.assertEqual(
            swept_attainable_obstacle_edge_mask(swept, edge).tolist(),
            [True],
        )

    def test_agent_broad_phase_retains_tangency_and_removes_distant_pair(self) -> None:
        swept = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.2, 0.0],
                [2.4, 0.0, 1.4, 0.0, 1.0, 0.2, 0.0],
                [10.0, 0.0, 9.0, 0.0, 1.0, 0.2, 0.0],
            ],
            dtype=torch.float32,
        )
        edges = torch.tensor([[1, 2], [0, 0]], dtype=torch.long)

        self.assertEqual(
            swept_attainable_agent_edge_mask(swept, edges).tolist(),
            [True, False],
        )

    def test_swept_aabb_removes_side_and_behind_edges_and_keeps_tangency(self) -> None:
        swept = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.2, 0.0],
                [0.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0],
                [-2.0, 0.0, -1.0, 0.0, 1.0, 0.2, 0.0],
                [0.0, 0.4, 1.0, 0.4, 1.0, 0.2, 0.0],
                [0.5, 1.0, 0.5, 1.0, 0.0, 0.3, 1.0],
                [-1.0, 0.0, -1.0, 0.0, 0.0, 0.3, 1.0],
                [1.5, 0.0, 1.5, 0.0, 0.0, 0.3, 1.0],
            ],
            dtype=torch.float64,
        )
        agent_edges = torch.tensor([[1, 2, 3], [0, 0, 0]])
        obstacle_edges = torch.tensor([[4, 5, 6], [0, 0, 0]])

        self.assertEqual(
            swept_aabb_agent_edge_mask(swept, agent_edges).tolist(),
            [False, False, True],
        )
        self.assertEqual(
            swept_aabb_obstacle_edge_mask(swept, obstacle_edges).tolist(),
            [False, False, True],
        )

    def test_swept_aabb_never_prunes_random_exact_positive_pairs(self) -> None:
        rng = np.random.default_rng(20260805)
        agent_positive_count = 0
        obstacle_positive_count = 0
        for _ in range(1000):
            p_i = rng.uniform(-2.0, 2.0, size=2)
            q_i = p_i + rng.uniform(-1.0, 1.0, size=2)
            p_j = rng.uniform(-2.0, 2.0, size=2)
            q_j = p_j + rng.uniform(-1.0, 1.0, size=2)
            r_i, r_j = rng.uniform(0.1, 0.5, size=2)
            d0 = p_j - p_i
            dv = (q_j - p_j) - (q_i - p_i)
            denominator = float(np.dot(dv, dv))
            closest_t = (
                0.0
                if denominator <= 1.0e-12
                else float(np.clip(-np.dot(d0, dv) / denominator, 0.0, 1.0))
            )
            if np.linalg.norm(d0 + closest_t * dv) <= r_i + r_j:
                agent_positive_count += 1
                swept = torch.tensor(
                    [
                        [*p_i, *q_i, np.linalg.norm(q_i - p_i), r_i, 0.0],
                        [*p_j, *q_j, np.linalg.norm(q_j - p_j), r_j, 0.0],
                    ],
                    dtype=torch.float64,
                )
                self.assertTrue(
                    bool(
                        swept_aabb_agent_edge_mask(
                            swept, torch.tensor([[1], [0]])
                        )[0]
                    )
                )

            center = rng.uniform(-2.0, 2.0, size=2)
            half_size = float(rng.uniform(0.1, 0.7))
            if minimum_segment_square_distance(
                p_i,
                q_i,
                {"center": center.tolist(), "half_size": half_size},
            ) <= r_i:
                obstacle_positive_count += 1
                swept = torch.tensor(
                    [
                        [*p_i, *q_i, np.linalg.norm(q_i - p_i), r_i, 0.0],
                        [*center, *center, 0.0, half_size, 1.0],
                    ],
                    dtype=torch.float64,
                )
                self.assertTrue(
                    bool(
                        swept_aabb_obstacle_edge_mask(
                            swept, torch.tensor([[1], [0]])
                        )[0]
                    )
                )
        self.assertGreater(agent_positive_count, 0)
        self.assertGreater(obstacle_positive_count, 0)

    def test_swept_aabb_is_opt_in_and_legacy_default_is_unchanged(self) -> None:
        runtime = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.2, 0.0],
                [0.0, 1.0, 1.0, 0.0, 1.0, 0.2, 0.0],
            ]
        )
        edge = torch.tensor([[1], [0]])
        legacy_model = _RecordingAttentionModel()
        legacy = SweptFeatureAdapter(legacy_model)  # type: ignore[arg-type]
        aabb_model = _RecordingAttentionModel()
        aabb = SweptFeatureAdapter(  # type: ignore[arg-type]
            aabb_model,
            physical_edge_broad_phase=SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
        )

        legacy(runtime, edge)
        aabb_logits = aabb(runtime, edge)

        self.assertEqual(
            legacy.physical_edge_broad_phase,
            LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
        )
        self.assertEqual(legacy_model.last_edge_index.size(1), 1)
        self.assertEqual(aabb_model.last_edge_index.size(1), 0)
        self.assertTrue(torch.isneginf(aabb_logits[0]))

    def test_empty_physical_view_is_analytically_safe(self) -> None:
        swept = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
                [10.0, 0.0, 10.0, 0.0, 0.0, 0.2, 0.0],
                [20.0, 0.0, 20.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        logits = torch.tensor([10.0, 10.0, 10.0])
        no_edges = torch.empty((2, 0), dtype=torch.long)

        resolved = analytical_empty_view_safe_logits(
            logits, no_edges, swept
        )

        self.assertTrue(torch.isneginf(resolved[0]))
        self.assertTrue(torch.isneginf(resolved[1]))
        self.assertEqual(float(resolved[2]), 10.0)

    def test_legacy_dense_agent_view_uses_physical_edges_for_safe_override(self) -> None:
        runtime = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0],
                [10.0, 0.0, -1.0, 0.0, 0.0, 0.2, 0.0],
                [20.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        # A v2 checkpoint still receives its historical dense agent edges.
        # The analytical override must nevertheless use the physical
        # candidate graph, which is empty for both receivers here.
        edges = torch.tensor(
            [[1, 0, 2, 2], [0, 1, 0, 1]], dtype=torch.long
        )
        adapter = SweptTypedFeatureAdapter(
            _AlwaysPositiveModel(),  # type: ignore[arg-type]
            agent_threshold=0.5,
            obstacle_threshold=0.5,
            local_agent_edges=False,
        )

        logits = adapter(runtime, edges)

        self.assertTrue(torch.isneginf(logits[0]))
        self.assertTrue(torch.isneginf(logits[1]))

    def test_adapter_pads_removed_edge_attention_with_zero(self) -> None:
        runtime = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 0.9, 0.2, 0.0],
                [10.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
                [1.5, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        edges = torch.tensor(
            [[1, 0, 2, 2], [0, 1, 0, 1]],
            dtype=torch.long,
        )
        recording_model = _RecordingAttentionModel(heads=2)
        adapter = SweptFeatureAdapter(recording_model)  # type: ignore[arg-type]

        logits, attention = adapter(runtime, edges, return_attention=True)

        self.assertEqual(logits.shape, (3,))
        torch.testing.assert_close(recording_model.last_edge_index, edges[:, 2:3])
        torch.testing.assert_close(attention[0], torch.zeros(2))
        torch.testing.assert_close(attention[1], torch.zeros(2))
        torch.testing.assert_close(attention[2], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(attention[3], torch.zeros(2))

    def test_typed_adapter_applies_view_thresholds_or_and_aligns_attention(self) -> None:
        runtime = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 0.9, 0.2, 0.0],
                [2.0, 0.0, -1.0, 0.0, 0.7, 0.2, 0.0],
                [10.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
                [1.5, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
        )
        edges = torch.tensor(
            [
                [1, 2, 0, 2, 0, 1, 3, 3, 3],
                [0, 0, 1, 1, 2, 2, 0, 1, 2],
            ],
            dtype=torch.long,
        )
        model = _TypedRecordingModel()
        adapter = SweptTypedFeatureAdapter(
            model,  # type: ignore[arg-type]
            agent_threshold=0.60,
            obstacle_threshold=0.80,
        )

        fused_logits, attention = adapter(
            runtime,
            edges,
            return_attention=True,
        )
        fused_predictions = torch.sigmoid(fused_logits) >= 0.5

        self.assertEqual(fused_predictions.tolist(), [True, True, False, False])
        torch.testing.assert_close(model.calls[0], edges[:, [0, 2]])
        torch.testing.assert_close(model.calls[1], edges[:, 6:8])
        torch.testing.assert_close(attention[0], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(attention[1], torch.zeros(2))
        torch.testing.assert_close(attention[2], torch.tensor([3.0, 4.0]))
        torch.testing.assert_close(attention[3:6], torch.zeros((3, 2)))
        torch.testing.assert_close(
            attention[6:8],
            torch.arange(101, 105, dtype=torch.float32).reshape(2, 2),
        )
        torch.testing.assert_close(attention[8], torch.zeros(2))

    def test_typed_loader_records_checkpoint_thresholds_and_fusion_mode(self) -> None:
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7,
            hidden_dim=64,
            num_heads=4,
            dropout=0.10,
        )
        payload = {
            "model_contract_id": SWEPT_MODEL_CONTRACT_ID,
            "graph_contract_id": SWEPT_GRAPH_CONTRACT_ID,
            "feature_names": list(SWEPT_FEATURE_NAMES),
            "architecture": {
                "input_dim": 7,
                "hidden_dim": 64,
                "num_heads": 4,
                "dropout": 0.10,
            },
            "state_dict": model.state_dict(),
            "thresholds": {"all": 0.4, "agent": 0.2, "obstacle": 0.8},
        }
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "typed.pt"
            torch.save(payload, checkpoint)
            adapter, loaded, device, threshold = (
                load_swept_typed_runtime_bundle(checkpoint)
            )
            aabb_adapter, aabb_loaded, _, _ = (
                load_swept_typed_runtime_bundle(
                    checkpoint,
                    physical_edge_broad_phase=(
                        SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                    ),
                )
            )

        self.assertIsInstance(adapter, SweptTypedFeatureAdapter)
        self.assertEqual(device, torch.device("cpu"))
        self.assertEqual(threshold, 0.5)
        self.assertEqual(loaded["decision_threshold"], 0.5)
        self.assertEqual(
            loaded["typed_view_thresholds"],
            {"agent": 0.2, "obstacle": 0.8},
        )
        self.assertEqual(
            loaded["runtime_inference_mode"],
            "agent_only_or_per_receiver_obstacle_only_v1",
        )
        self.assertEqual(
            loaded["typed_threshold_source"],
            "checkpoint_zero_false_negative_calibration",
        )
        self.assertIsNone(loaded["typed_threshold_artifact"])
        self.assertEqual(
            loaded["runtime_physical_edge_broad_phase"],
            LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
        )
        self.assertEqual(
            aabb_loaded["runtime_physical_edge_broad_phase"],
            SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
        )
        self.assertEqual(
            aabb_adapter.physical_edge_broad_phase,
            SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
        )

    def test_typed_loader_accepts_only_artifact_for_exact_checkpoint(self) -> None:
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7,
            hidden_dim=64,
            num_heads=4,
            dropout=0.10,
        )
        payload = {
            "model_contract_id": SWEPT_MODEL_CONTRACT_ID,
            "graph_contract_id": SWEPT_GRAPH_CONTRACT_ID,
            "feature_names": list(SWEPT_FEATURE_NAMES),
            "architecture": {
                "input_dim": 7,
                "hidden_dim": 64,
                "num_heads": 4,
                "dropout": 0.10,
            },
            "state_dict": model.state_dict(),
            "thresholds": {"all": 0.4, "agent": 0.2, "obstacle": 0.8},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "typed.pt"
            artifact = root / "thresholds.json"
            torch.save(payload, checkpoint)
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self._write_threshold_artifact(artifact, checkpoint_sha)

            _, loaded, _, threshold = load_swept_typed_runtime_bundle(
                checkpoint,
                threshold_artifact=artifact,
            )
            self.assertEqual(threshold, 0.5)
            self.assertEqual(
                loaded["typed_view_thresholds"],
                {"agent": 0.3, "obstacle": 0.8},
            )
            self.assertEqual(
                loaded["typed_threshold_source"],
                "calibration_only_bounded_agent_fn_artifact",
            )
            self.assertEqual(
                loaded["typed_threshold_artifact"]["source_checkpoint_sha256"],
                checkpoint_sha,
            )

            self._write_threshold_artifact(
                artifact,
                "0" * 64,
            )
            with self.assertRaisesRegex(ValueError, "another checkpoint"):
                load_swept_typed_runtime_bundle(
                    checkpoint,
                    threshold_artifact=artifact,
                )


if __name__ == "__main__":
    unittest.main()
