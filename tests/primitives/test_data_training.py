import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from continuous_swept_gat.data import (
    _controller_group,
    build_two_stage_datasets,
    validate_controller_scene,
)
from continuous_swept_gat.pipeline import ExperimentConfig, run_experiment
from continuous_swept_gat.training import TrainingConfig


class DataAndTrainingTests(unittest.TestCase):
    def test_grouped_splits_are_deterministic_and_disjoint(self):
        first = build_two_stage_datasets(20, 20, 2, data_seed=31, split_seed=47)
        second = build_two_stage_datasets(20, 20, 2, data_seed=31, split_seed=47)
        self.assertEqual(first.manifest, second.manifest)
        first.assert_disjoint()
        for stage in (first.controller,):
            ownership = {}
            for split, graphs in stage.items():
                for graph in graphs:
                    ownership.setdefault(graph.group_id, set()).add(split)
            self.assertTrue(all(len(splits) == 1 for splits in ownership.values()))

    def test_controller_worlds_are_physically_valid_and_cover_contract_range(self):
        maximum_agents = 0
        maximum_world = 0.0
        for index in range(64):
            scenes = _controller_group(index, 123456, 3)
            for scene in scenes:
                self.assertEqual(validate_controller_scene(scene), [])
                maximum_agents = max(maximum_agents, len(scene.agents))
                maximum_world = max(maximum_world, float(scene.metadata["world_size"]))
                self.assertLessEqual(len(scene.agents), 10)
                self.assertLessEqual(float(scene.metadata["world_size"]), 25.0)
        self.assertGreaterEqual(maximum_agents, 9)
        self.assertGreater(maximum_world, 23.0)

    def test_one_epoch_two_stage_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary = run_experiment(
                Path(temporary),
                ExperimentConfig(
                    primitive_groups=40,
                    controller_groups=32,
                    proposals_per_controller_group=2,
                    num_threads=2,
                    run_kind="test",
                    allow_failed_recall_guard=True,
                ),
                TrainingConfig(
                    stage1_epochs=1,
                    stage2_epochs=1,
                    batch_size=16,
                    training_seed=19,
                ),
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["run_kind"], "test")
            self.assertFalse(summary["research_result"])
            self.assertEqual(summary["parameter_count"], 29_381)
            self.assertTrue(Path(summary["checkpoint"]).exists())
            self.assertTrue((Path(temporary) / "sealed_test_metrics.json").exists())
            history = json.loads(
                (Path(temporary) / "training_history.json").read_text()
            )
            for row in history["stage2"]:
                for view in ("all", "agent", "obstacle"):
                    if int(row["primary_validation"][view]["positives"]) > 0:
                        self.assertEqual(row["primary_validation"][view]["fn"], 0)
                        self.assertEqual(
                            row["primary_validation"][view]["recall"], 1.0
                        )
            self.assertEqual(
                set(history["stage2_selection"]["validation_thresholds"]),
                {"all", "agent", "obstacle"},
            )

    def test_checkpoint_not_promoted_without_positive_calibration_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch(
                "continuous_swept_gat.pipeline.highest_zero_false_negative_threshold",
                return_value=(
                    1.0,
                    {
                        "status": "no_positive_calibration_examples",
                        "positives": 0,
                    },
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "Refusing checkpoint promotion"):
                    run_experiment(
                        output,
                        ExperimentConfig(
                            primitive_groups=8,
                            controller_groups=8,
                            proposals_per_controller_group=1,
                            num_threads=2,
                            run_kind="test",
                            allow_failed_recall_guard=True,
                        ),
                        TrainingConfig(
                            stage1_epochs=1,
                            stage2_epochs=1,
                            batch_size=8,
                            training_seed=23,
                        ),
                    )
            self.assertFalse(
                (output / "swept_collision_gat_raw7_mh4.pt").exists()
            )


if __name__ == "__main__":
    unittest.main()
