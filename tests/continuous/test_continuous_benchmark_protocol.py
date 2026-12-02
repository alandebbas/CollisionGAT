from __future__ import annotations

import json
import hashlib
import math
import tempfile
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
from PIL import Image

from dadence_collision_gat.continuous_benchmark.protocol import (
    DIRECT_GOAL_PROTOCOL_VERSION,
    LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSIONS,
    MOVING_ONLY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
    ScenarioRecord,
    build_manifest,
    write_manifest,
)
from dadence_collision_gat.continuous_benchmark.direct_goal_protocol import (
    DETOUR_ANGLES_DEGREES,
    DETOUR_WARNING_RESOLUTION,
    _as_direct_goal_record,
)
from dadence_collision_gat.world.continuous_square_waypoints import (
    segment_has_square_clearance,
)


class ContinuousBenchmarkProtocolTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path]:
        data_root = root / "worlds"
        division = data_root / "divided_world_1" / "00000-00999"
        division.mkdir(parents=True)
        for index in range(60):
            pixels = np.full((50, 50), 255, dtype=np.uint8)
            pixels[0, :] = 0
            pixels[-1, :] = 0
            pixels[:, 0] = 0
            pixels[:, -1] = 0
            pixels[10 + index // 20, 10 + index % 20] = 0
            Image.fromarray(pixels, mode="L").save(division / f"dungeon_{index}.png")
        checkpoint = root / "checkpoint.pt"
        checkpoint.write_bytes(b"locked-checkpoint-fixture")
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        threshold_artifact = root / "typed_thresholds.json"
        threshold_artifact.write_text(
            json.dumps(
                {
                    "schema_version": (
                        "deployment_controller_threshold_candidates_v1"
                    ),
                    "status": "complete",
                    "source_checkpoint": {"sha256": checkpoint_sha},
                    "dataset": {
                        "contract_id": "test-dataset-v5",
                        "graph_contract_id": "test-graph-v2",
                        "generator_version": "test-generator-v5",
                        "manifest_sha256": "1" * 64,
                        "generated_splits": ["calibration"],
                        "non_calibration_groups_generated": False,
                    },
                    "checkpoint_zero_false_negative_calibration": {
                        "thresholds": {
                            "all": 0.4,
                            "agent": 0.2,
                            "obstacle": 0.8,
                        }
                    },
                    "controller_development_candidate": {
                        "runtime_inference_mode": (
                            "agent_only_or_obstacle_only"
                        ),
                        "agent": {
                            "threshold": 0.3,
                            "calibration": {
                                "threshold": 0.3,
                                "fn": 1,
                                "max_false_negatives": 1,
                            },
                        },
                        "obstacle": {
                            "threshold": 0.8,
                            "calibration": {"threshold": 0.8, "fn": 0},
                            "policy": (
                                "retain_checkpoint_zero_false_negative_threshold"
                            ),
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
            ),
            encoding="utf-8",
        )
        return data_root, checkpoint, threshold_artifact

    def test_scenario_record_is_frozen_and_hash_locked(self) -> None:
        record = ScenarioRecord.from_payload({"episode_id": "example", "seed": 7})

        with self.assertRaises(FrozenInstanceError):
            record.canonical_json = "{}"  # type: ignore[misc]
        self.assertEqual(record.sha256, record.as_dict()["scenario_sha256"])
        self.assertEqual(record.as_dict(), record.as_dict())

    def test_manifest_is_deterministic_balanced_and_json_serializable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root, checkpoint, threshold_artifact = self._fixture(root)
            first = build_manifest(
                data_root,
                checkpoint,
                checkpoint_contract="swept_typed_raw7",
                typed_threshold_artifact=threshold_artifact,
            )
            second = build_manifest(
                data_root,
                checkpoint,
                checkpoint_contract="swept_typed_raw7",
                typed_threshold_artifact=threshold_artifact,
            )

            self.assertEqual(first, second)
            json.dumps(first, allow_nan=False)
            self.assertEqual(
                first["schema_version"],
                "continuous_collision_gat_benchmark_manifest_v2",
            )
            self.assertEqual(
                first["checkpoint"]["runtime_contract"],
                "swept_typed_raw7",
            )
            artifact_lock = first["checkpoint"]["typed_threshold_artifact"]
            self.assertEqual(artifact_lock["agent_threshold"], 0.3)
            self.assertEqual(artifact_lock["obstacle_threshold"], 0.8)
            self.assertEqual(
                artifact_lock["source_checkpoint_sha256"],
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                first["protocol_version"],
                "continuous_guard_50_synthetic_50_div1_waypoints_v4",
            )
            self.assertEqual(first["protocol_version"], PROTOCOL_VERSION)
            self.assertIn(
                "continuous_guard_50_synthetic_50_div1_waypoints_v2",
                LEGACY_PROTOCOL_VERSIONS,
            )
            self.assertEqual(
                SUPPORTED_PROTOCOL_VERSIONS,
                LEGACY_PROTOCOL_VERSIONS
                | {
                    MOVING_ONLY_PROTOCOL_VERSION,
                    PROTOCOL_VERSION,
                    DIRECT_GOAL_PROTOCOL_VERSION,
                    LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
                    STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
                },
            )
            self.assertEqual(
                MOVING_ONLY_PROTOCOL_VERSION,
                "continuous_guard_50_synthetic_50_div1_waypoints_v3",
            )
            self.assertEqual(
                first["selection"]["selection_seed_namespace"],
                "continuous_guard_50_synthetic_50_div1_v1",
            )
            self.assertEqual(len(first["episodes"]), 100)
            by_suite = {
                suite: [
                    scenario
                    for scenario in first["episodes"]
                    if scenario["suite"] == suite
                ]
                for suite in ("synthetic_squares", "divided_world_1")
            }
            self.assertEqual(len(by_suite["synthetic_squares"]), 50)
            self.assertEqual(len(by_suite["divided_world_1"]), 50)

            for scenarios in by_suite.values():
                agent_histogram = Counter(record["agent_count"] for record in scenarios)
                goal_histogram = Counter(record["goal_count"] for record in scenarios)
                self.assertEqual(set(agent_histogram), set(range(7, 14)))
                self.assertLessEqual(max(agent_histogram.values()) - min(agent_histogram.values()), 1)
                self.assertEqual(set(goal_histogram), {1, 2, 3})
                self.assertLessEqual(max(goal_histogram.values()) - min(goal_histogram.values()), 1)

                for scenario in scenarios:
                    count = scenario["agent_count"]
                    self.assertEqual(scenario["proposal_mode"], "map_waypoints")
                    self.assertEqual(
                        scenario["obstacle_sender_scope"],
                        "one_step_reachable_closed_ball",
                    )
                    self.assertEqual(len(scenario["starts"]), count)
                    self.assertEqual(scenario["runtime_seed"], scenario["seed"])
                    self.assertEqual(scenario["max_repair_attempts"], 5)
                    self.assertEqual(scenario["stall_limit"], 32)
                    self.assertEqual(scenario["maximum_step"], 1.2)
                    self.assertEqual(len(scenario["assigned_goal_indices"]), count)
                    self.assertEqual(len(set(map(tuple, scenario["goals"]))), scenario["goal_count"])
                    side_counts = Counter(scenario["start_sides"])
                    self.assertEqual(set(side_counts), {"left", "right", "top", "bottom"})
                    self.assertLessEqual(max(side_counts.values()) - min(side_counts.values()), 1)
                    assignment_counts = Counter(scenario["assigned_goal_indices"])
                    self.assertLessEqual(
                        max(assignment_counts.values()) - min(assignment_counts.values()),
                        1,
                    )
                    for left in range(count):
                        for right in range(left + 1, count):
                            separation = math.dist(
                                scenario["starts"][left],
                                scenario["starts"][right],
                            )
                            required = (
                                scenario["agent_radii"][left]
                                + scenario["agent_radii"][right]
                            )
                            self.assertGreater(separation, required)

            for scenario in first["episodes"]:
                routes = scenario["planned_waypoints"]
                self.assertEqual(len(routes), scenario["agent_count"])
                self.assertTrue(
                    scenario["route_validation"]["all_assigned_routes_validated"]
                )
                for agent_id in range(scenario["agent_count"]):
                    route = routes[str(agent_id)]
                    self.assertEqual(route[0], scenario["starts"][agent_id])
                    self.assertEqual(
                        route[-1],
                        scenario["assigned_goals"][agent_id],
                    )

            synthetic = by_suite["synthetic_squares"]
            for scenario in synthetic:
                validation = scenario["route_validation"]
                self.assertEqual(
                    validation["planner_version"],
                    "continuous_square_astar_smooth_v1",
                )
                maximum_route_length = max(
                    sum(
                        math.dist(start, end)
                        for start, end in zip(route, route[1:])
                    )
                    for route in scenario["planned_waypoints"].values()
                )
                expected_budget = (
                    math.ceil(
                        validation["route_time_factor"]
                        * maximum_route_length
                        / scenario["agent_base_speeds"][0]
                    )
                    + validation["route_time_buffer"]
                )
                self.assertEqual(scenario["max_timesteps"], expected_budget)
                for route in scenario["planned_waypoints"].values():
                    for start, end in zip(route, route[1:]):
                        self.assertTrue(
                            segment_has_square_clearance(
                                start,
                                end,
                                scenario["obstacles"],
                                scenario["agent_radii"][0],
                                scenario["world_size"],
                            )
                        )

            divided = by_suite["divided_world_1"]
            self.assertEqual(len({record["source_relative_path"] for record in divided}), 50)

            output = root / "nested" / "manifest.json"
            write_manifest(output, first)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), first)

    def test_direct_goal_transform_locks_next_timestamp_detours(self) -> None:
        source = ScenarioRecord.from_payload(
            {
                "protocol_version": PROTOCOL_VERSION,
                "episode_id": "synthetic_50_unit",
                "proposal_mode": "map_waypoints",
                "max_timesteps": 100,
                "max_repair_attempts": 5,
                "planned_waypoints": {"0": [[0.0, 0.0], [1.0, 1.0]]},
                "route_validation": {
                    "all_assigned_routes_validated": True,
                },
            }
        )

        detour = _as_direct_goal_record(source).as_dict()

        self.assertEqual(
            detour["protocol_version"], DIRECT_GOAL_PROTOCOL_VERSION
        )
        self.assertEqual(detour["proposal_mode"], "direct_goal")
        self.assertEqual(detour["max_repair_attempts"], 0)
        self.assertEqual(
            detour["warning_resolution"], DETOUR_WARNING_RESOLUTION
        )
        self.assertFalse(detour["candidate_repair_enabled"])
        self.assertFalse(detour["same_timestamp_readmission"])
        self.assertTrue(detour["next_timestamp_detour_enabled"])
        self.assertEqual(
            detour["detour_angles_degrees"], list(DETOUR_ANGLES_DEGREES)
        )
        self.assertNotIn("planned_waypoints", detour)
        self.assertNotIn("route_validation", detour)


if __name__ == "__main__":
    unittest.main()
