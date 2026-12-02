from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from dadence_collision_gat.deployment_swept_finetune.graph import (
    Mover,
    ProposalScene,
    build_graph,
)
from scripts.evaluate_frozen_continuous_swept import (
    _cluster_bootstrap_ci,
    _json_finite_or_none,
    _metrics_from_counts,
    _prepare_runtime_graph,
    _scene_hash_overlap_report,
)


class FrozenContinuousSweptEvaluatorTests(unittest.TestCase):
    def test_nonfinite_analytical_margin_is_serialized_as_null(self) -> None:
        self.assertIsNone(_json_finite_or_none(-math.inf))
        self.assertIsNone(_json_finite_or_none(math.inf))
        self.assertAlmostEqual(_json_finite_or_none(0.25), 0.25)

    def test_relative_swept_aabb_removes_parallel_noncollision_edges(self) -> None:
        scene = ProposalScene(
            group_id="parallel-world",
            variant="parallel_convoy",
            world_size=25.0,
            movers=(
                Mover(0, (5.0, 5.0), (6.0, 5.0), 0.2),
                Mover(1, (5.0, 6.0), (6.0, 6.0), 0.2),
            ),
            obstacles=(),
            goal_count=1,
        )
        graph = build_graph(scene)
        self.assertEqual(int(graph.edges["agent"].size(1)), 2)
        prepared = _prepare_runtime_graph(graph)
        self.assertEqual(int(prepared.edges["agent"].size(1)), 0)
        self.assertEqual(prepared.labels["agent"][:2].tolist(), [0.0, 0.0])

    def test_metrics_use_the_deployed_or_confusion_counts(self) -> None:
        metrics = _metrics_from_counts({"tp": 8, "fp": 2, "tn": 9, "fn": 1})
        self.assertEqual(metrics["nodes"], 20)
        self.assertAlmostEqual(metrics["precision"], 0.8)
        self.assertAlmostEqual(metrics["recall"], 8.0 / 9.0)
        self.assertAlmostEqual(metrics["f1"], 16.0 / 19.0)

    def test_world_cluster_bootstrap_is_deterministic(self) -> None:
        records = []
        for group, world_size, pairs in (
            ("a", 25, ((1, 1), (1, 0), (0, 0))),
            ("b", 50, ((1, 1), (0, 1), (0, 0))),
            ("c", 25, ((1, 1), (1, 1), (0, 0))),
            ("d", 50, ((0, 0), (0, 0), (1, 0))),
        ):
            records.extend(
                {
                    "group_uid": group,
                    "world_size": world_size,
                    "prediction": bool(prediction),
                    "label": bool(label),
                }
                for prediction, label in pairs
            )
        first = _cluster_bootstrap_ci(
            records,
            prediction_key="prediction",
            label_key="label",
            replicates=200,
            seed=17,
            stratify_key="world_size",
        )
        second = _cluster_bootstrap_ci(
            records,
            prediction_key="prediction",
            label_key="label",
            replicates=200,
            seed=17,
            stratify_key="world_size",
        )
        self.assertEqual(first, second)
        self.assertEqual(first["world_groups"], 4)
        self.assertEqual(first["world_groups_by_stratum"], {"25": 2, "50": 2})

        unstratified = _cluster_bootstrap_ci(
            records,
            prediction_key="prediction",
            label_key="label",
            replicates=20,
            seed=17,
        )
        self.assertEqual(unstratified["world_groups_by_stratum"], {"all": 4})

    def test_scene_overlap_audit_detects_an_injected_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "dataset_contract_id": "test-v5",
                        "generator_version": "test",
                        "groups": [
                            {"scene_sha256": ["seen", "other"]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            report = _scene_hash_overlap_report(["fresh", "seen"], [path])
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["overlap_count"], 1)
        self.assertEqual(report["overlap_sha256"], ["seen"])


if __name__ == "__main__":
    unittest.main()
