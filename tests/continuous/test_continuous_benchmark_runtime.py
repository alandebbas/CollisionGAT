from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dadence_collision_gat.continuous_benchmark.benchmark import (
    selective_warning_policy_for_protocol,
    aggregate_results,
    run_manifest,
    sha256_payload,
)
from dadence_collision_gat.continuous_benchmark.protocol import (
    DIRECT_GOAL_PROTOCOL_VERSION,
    LEGACY_DIRECT_GOAL_PROTOCOL_VERSION,
    STRICT_DIRECT_GOAL_PROTOCOL_VERSION,
    _build_synthetic_scenario,
)
from dadence_collision_gat.continuous_benchmark.direct_goal_protocol import (
    _as_direct_goal_record,
)
from dadence_collision_gat.continuous_benchmark.simulation import (
    _exact_swept_proposal_labels,
    _propose_actions,
    _repairable_warning_ids,
    _repair_search_options,
    _reserve_common_target_arrivals,
    _uses_per_receiver_obstacle_edges,
    count_attainable_obstacle_message_edges,
    minimum_point_square_distance,
    run_episode,
    select_local_obstacle_senders,
)
from dadence_collision_gat.collision_gnn.runtime import (
    SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
    SELECTIVE_WARNING_POLICY_MOVING_ONLY,
    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
    repair_action_by_global_improvement,
)
from dadence_collision_gat.collision_gnn.graph import build_runtime_graph
from dadence_collision_gat.continuous_benchmark.swept_runtime import (
    LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    swept_attainable_obstacle_edge_mask,
    to_declared_position_features,
)
from dadence_collision_gat.world.agents import Agent
from dadence_collision_gat.world.swept_geometry import (
    get_swept_collision_events,
)


def _agent(
    agent_id: int,
    position: tuple[float, float],
    *,
    radius: float,
    obstacle: bool,
) -> Agent:
    return Agent(
        agent_id=agent_id,
        position=np.asarray(position, dtype=float),
        radius=radius,
        base_speed=0.0 if obstacle else 0.75,
        current_speed=0.0 if obstacle else 0.75,
        is_obstacle=obstacle,
        active=True,
    )


class ContinuousBenchmarkRuntimeTests(unittest.TestCase):
    def test_next_timestamp_detour_rotates_fresh_goal_proposal(self) -> None:
        agent = _agent(0, (1.0, 1.0), radius=0.2, obstacle=False)

        directions = _propose_actions(
            [agent],
            {0: np.asarray((2.0, 1.0), dtype=float)},
            np.random.default_rng(7),
            angle_offsets_degrees={0: 90.0},
        )

        np.testing.assert_allclose(
            directions[0], np.asarray((0.0, 1.0)), atol=1.0e-12
        )
        self.assertGreater(agent.current_speed, 0.0)

    def test_strict_direct_goal_episode_holds_every_warned_move(self) -> None:
        scenario = _as_direct_goal_record(
            _build_synthetic_scenario(50)
        ).as_dict()
        scenario["max_timesteps"] = 3
        scenario["stall_limit"] = 2

        def checker(_model, entities, directions, _device, _threshold):
            predictions = {}
            for entity in entities:
                if entity.is_obstacle or not entity.active:
                    continue
                agent_id = int(entity.agent_id)
                moving = (
                    float(entity.current_speed) > 1.0e-12
                    and float(np.linalg.norm(directions[agent_id]))
                    > 1.0e-12
                )
                predictions[agent_id] = int(moving)
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in predictions.items()
            }
            return probabilities, predictions, {}, {}

        runtime_bundle = (
            object(),
            {
                "runtime_physical_edge_broad_phase": (
                    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                )
            },
            object(),
            0.5,
        )
        with patch(
            "dadence_collision_gat.continuous_benchmark.simulation."
            "run_collision_check",
            side_effect=checker,
        ), patch(
            "dadence_collision_gat.collision_gnn.runtime."
            "run_collision_check",
            side_effect=checker,
        ):
            result = run_episode(
                scenario,
                runtime_bundle,
                retain_trace=True,
                selective_warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
            )

        summary = result["summary"]
        self.assertEqual(summary["repair_invocations"], 0)
        self.assertEqual(summary["repair_candidate_checks"], 0)
        self.assertEqual(summary["repair_steps"], 0)
        self.assertEqual(summary["readmitted_agent_actions"], 0)
        self.assertGreater(summary["next_timestamp_detour_proposals"], 0)
        self.assertEqual(
            summary["committed_gat_positive_moving_actions"], 0
        )
        self.assertTrue(
            result["controller"]["next_timestamp_detour_enabled"]
        )
        for frame in result["frames"]:
            warned = set(frame["pre_repair_warned_ids"])
            self.assertTrue(warned.issubset(frame["held_ids"]))
            self.assertTrue(warned.isdisjoint(frame["moved_ids"]))
            self.assertEqual(frame["repair_targets"], [])
            self.assertEqual(frame["readmitted_ids"], [])

    def test_exact_proposal_labels_swept_crossing_without_mutation(self) -> None:
        first = _agent(0, (0.5, 1.0), radius=0.2, obstacle=False)
        second = _agent(1, (2.5, 1.0), radius=0.2, obstacle=False)
        first.current_speed = 2.0
        second.current_speed = 2.0
        before = [first.position.copy(), second.position.copy()]

        labels, events = _exact_swept_proposal_labels(
            [first, second],
            [],
            {
                0: np.asarray((1.0, 0.0)),
                1: np.asarray((-1.0, 0.0)),
            },
            world_size=4.0,
        )

        self.assertEqual(labels, {0: 1, 1: 1})
        self.assertEqual([event["type"] for event in events], ["swept_agent_agent"])
        np.testing.assert_allclose(first.position, before[0])
        np.testing.assert_allclose(second.position, before[1])

    def test_exact_proposal_labels_square_marks_only_receiver(self) -> None:
        mover = _agent(0, (0.5, 1.0), radius=0.2, obstacle=False)
        obstacle = _agent(1000, (1.5, 1.0), radius=0.25, obstacle=True)
        mover.current_speed = 1.0

        labels, events = _exact_swept_proposal_labels(
            [mover],
            [obstacle],
            {0: np.asarray((1.0, 0.0))},
            world_size=4.0,
        )

        self.assertEqual(labels, {0: 1})
        self.assertEqual(
            [event["type"] for event in events],
            ["swept_agent_square_obstacle"],
        )

    def test_manifest_locks_runtime_aabb_mode(self) -> None:
        manifest = {
            "protocol_version": "unit-protocol",
            "checkpoint": {
                "runtime_options": {"swept_aabb_broad_phase": True}
            },
            "episodes": [],
        }
        manifest["manifest_sha256"] = sha256_payload(manifest)
        legacy_bundle = (
            object(),
            {
                "runtime_physical_edge_broad_phase": (
                    LEGACY_PHYSICAL_EDGE_BROAD_PHASE
                )
            },
            torch.device("cpu"),
            0.5,
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "broad-phase mismatch"):
                run_manifest(manifest, legacy_bundle, Path(temporary))

            aabb_bundle = (
                object(),
                {
                    "runtime_physical_edge_broad_phase": (
                        SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
                    )
                },
                torch.device("cpu"),
                0.5,
            )
            result = run_manifest(manifest, aabb_bundle, Path(temporary))
        self.assertEqual(
            result["model"]["runtime_physical_edge_broad_phase"],
            SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
        )

    def test_warning_policy_is_locked_by_protocol_version(self) -> None:
        self.assertEqual(
            selective_warning_policy_for_protocol(
                "continuous_guard_50_synthetic_50_div1_waypoints_v2"
            ),
            SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(
                "continuous_guard_50_synthetic_50_div1_waypoints_v3"
            ),
            SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(
                "continuous_guard_50_synthetic_50_div1_waypoints_v4"
            ),
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(
                DIRECT_GOAL_PROTOCOL_VERSION
            ),
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(
                LEGACY_DIRECT_GOAL_PROTOCOL_VERSION
            ),
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(
                STRICT_DIRECT_GOAL_PROTOCOL_VERSION
            ),
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )

    def test_results_record_typed_runtime_provenance(self) -> None:
        manifest = {"protocol_version": "unit-protocol", "episodes": []}
        manifest["manifest_sha256"] = sha256_payload(manifest)
        runtime_payload = {
            "graph_contract_id": "unit-per-receiver-v2",
            "runtime_inference_mode": "unit-typed-or",
            "typed_view_thresholds": {"agent": 0.2, "obstacle": 0.8},
            "typed_fusion": "unit-logical-or",
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = run_manifest(
                manifest,
                (object(), runtime_payload, torch.device("cpu"), 0.5),
                Path(temporary),
                resume=False,
            )
        self.assertEqual(result["schema_version"], "continuous_guard_benchmark_results_v2")
        self.assertEqual(result["model"]["decision_threshold"], 0.5)
        self.assertEqual(
            result["model"]["typed_view_thresholds"],
            {"agent": 0.2, "obstacle": 0.8},
        )
        self.assertEqual(result["model"]["typed_fusion"], "unit-logical-or")
        self.assertEqual(
            result["controller"]["selective_warning_policy"],
            SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
        )

    def test_waypoint_v3_and_v4_pass_their_locked_policy(self) -> None:
        cases = (
            (
                "continuous_guard_50_synthetic_50_div1_waypoints_v3",
                SELECTIVE_WARNING_POLICY_MOVING_ONLY,
                "disabled",
            ),
            (
                "continuous_guard_50_synthetic_50_div1_waypoints_v4",
                SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
                "all_one_step_reachable_moving_sources",
            ),
        )
        for protocol_version, expected_policy, propagation in cases:
            with self.subTest(protocol_version=protocol_version):
                episode = {
                    "episode_id": f"unit-{protocol_version[-2:]}",
                    "suite": "synthetic_squares",
                    "scenario_sha256": "locked-unit-scenario",
                    "agent_count": 1,
                    "goals": [[1.0, 1.0]],
                }
                manifest = {
                    "protocol_version": protocol_version,
                    "episodes": [episode],
                }
                manifest["manifest_sha256"] = sha256_payload(manifest)
                record = {
                    "episode_id": episode["episode_id"],
                    "suite": episode["suite"],
                    "scenario_sha256": episode["scenario_sha256"],
                    "summary": {
                        "status": "complete",
                        "completed": True,
                        "safe": True,
                        "completed_and_safe": True,
                        "agents_total": 1,
                        "agents_arrived": 1,
                        "timestamps": 1,
                        "swept_collision_events": 0,
                        "held_agent_actions": 0,
                        "wall_seconds": 0.0,
                    },
                }
                runtime_bundle = (object(), {}, torch.device("cpu"), 0.5)
                with tempfile.TemporaryDirectory() as temporary, patch(
                    "dadence_collision_gat.continuous_benchmark.benchmark."
                    "run_episode",
                    return_value=record,
                ) as mocked_episode:
                    result = run_manifest(
                        manifest,
                        runtime_bundle,
                        Path(temporary),
                        resume=False,
                    )

                self.assertEqual(
                    mocked_episode.call_args.kwargs[
                        "selective_warning_policy"
                    ],
                    expected_policy,
                )
                self.assertEqual(
                    result["controller"]["selective_warning_policy"],
                    expected_policy,
                )
                self.assertEqual(
                    result["controller"][
                        "held_receiver_warning_propagation"
                    ],
                    propagation,
                )

    def test_edge_metric_scope_follows_runtime_adapter_contract(self) -> None:
        self.assertTrue(
            _uses_per_receiver_obstacle_edges(
                {
                    "runtime_feature_adapter": (
                        "direction_speed_to_declared_position__"
                        "per_receiver_obstacle_edges_v2"
                    )
                }
            )
        )
        self.assertFalse(_uses_per_receiver_obstacle_edges({}))
        self.assertTrue(
            _uses_per_receiver_obstacle_edges(
                {
                    "runtime_feature_adapter": (
                        "direction_speed_to_declared_position__"
                        "relative_swept_aabb_edges_v1"
                    )
                }
            )
        )

    def test_common_target_reservation_uses_wait_age_and_only_arrivals(self) -> None:
        first = _agent(0, (0.0, 0.0), radius=0.2, obstacle=False)
        second = _agent(1, (1.5, 0.0), radius=0.2, obstacle=False)
        not_arriving = _agent(2, (0.0, 0.5), radius=0.2, obstacle=False)
        not_arriving.current_speed = 0.25
        target = np.asarray((0.75, 0.0), dtype=float)
        targets = {0: target.copy(), 1: target.copy(), 2: target.copy()}
        directions = {
            0: np.asarray((1.0, 0.0), dtype=float),
            1: np.asarray((-1.0, 0.0), dtype=float),
            2: np.asarray((1.0, 0.0), dtype=float),
        }

        winners, held = _reserve_common_target_arrivals(
            [first, second, not_arriving],
            targets,
            directions,
            {0: 2, 1: 4, 2: 100},
            priority_offset=0,
        )

        self.assertEqual(winners, [1])
        self.assertEqual(held, [0])
        self.assertEqual(first.current_speed, 0.0)
        np.testing.assert_array_equal(directions[0], np.zeros(2))
        self.assertEqual(second.current_speed, 0.75)
        self.assertEqual(not_arriving.current_speed, 0.25)

    def test_common_target_reservation_rotates_equal_age_ties(self) -> None:
        agents = [
            _agent(0, (0.0, 0.0), radius=0.2, obstacle=False),
            _agent(1, (1.5, 0.0), radius=0.2, obstacle=False),
            _agent(2, (0.75, -0.75), radius=0.2, obstacle=False),
        ]
        target = np.asarray((0.75, 0.0), dtype=float)
        targets = {agent.agent_id: target.copy() for agent in agents}
        directions = {
            0: np.asarray((1.0, 0.0), dtype=float),
            1: np.asarray((-1.0, 0.0), dtype=float),
            2: np.asarray((0.0, 1.0), dtype=float),
        }

        winners, held = _reserve_common_target_arrivals(
            agents,
            targets,
            directions,
            {},
            priority_offset=1,
        )

        self.assertEqual(winners, [1])
        self.assertEqual(held, [0, 2])

    def test_reservation_losers_are_not_repairable(self) -> None:
        self.assertEqual(
            _repairable_warning_ids({0: 1, 1: 1, 2: 0}, [0]),
            [1],
        )

    def test_waypoint_repair_policy_is_straight_and_speed_reducing(self) -> None:
        self.assertEqual(
            _repair_search_options("map_waypoints"),
            {
                "cap_speed_to_target": True,
                "require_target_progress": True,
                "candidate_angles": (0.0,),
                "speed_reductions_only": True,
            },
        )
        self.assertEqual(
            _repair_search_options("direct_goal"),
            {
                "cap_speed_to_target": True,
                "require_target_progress": True,
            },
        )

    def test_repair_caps_speed_and_rejects_target_away_candidate(self) -> None:
        mover = _agent(0, (0.0, 0.0), radius=0.2, obstacle=False)
        directions = {0: np.asarray((1.0, 0.0), dtype=float)}
        checked: list[tuple[float, np.ndarray]] = []

        def checker(*_args, **_kwargs):
            checked.append((mover.current_speed, directions[0].copy()))
            return {0: 0.1}, {0: 0}, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            safe, _, _, checks = repair_action_by_global_improvement(
                object(),
                [mover],
                np.asarray((0.2, 0.0), dtype=float),
                directions,
                0,
                object(),
                0.5,
                initial_probabilities={0: 0.9},
                initial_predictions={0: 1},
                candidate_angles=(180.0, 0.0),
                cap_speed_to_target=True,
                require_target_progress=True,
            )

        self.assertTrue(safe)
        self.assertEqual(checks, 1)
        self.assertEqual(len(checked), 1)
        self.assertAlmostEqual(checked[0][0], 0.2)
        np.testing.assert_allclose(checked[0][1], (1.0, 0.0), atol=1.0e-12)

    def test_waypoint_repair_never_increases_current_speed(self) -> None:
        mover = _agent(0, (0.0, 0.0), radius=0.2, obstacle=False)
        mover.current_speed = 0.6
        directions = {0: np.asarray((1.0, 0.0), dtype=float)}
        checked_speeds: list[float] = []

        def checker(*_args, **_kwargs):
            checked_speeds.append(float(mover.current_speed))
            return {0: 0.1}, {0: 0}, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            safe, _, _, checks = repair_action_by_global_improvement(
                object(),
                [mover],
                np.asarray((10.0, 0.0), dtype=float),
                directions,
                0,
                object(),
                0.5,
                initial_probabilities={0: 0.9},
                initial_predictions={0: 1},
                candidate_angles=(0.0,),
                cap_speed_to_target=True,
                require_target_progress=True,
                speed_reductions_only=True,
            )

        self.assertTrue(safe)
        self.assertEqual(checks, 1)
        self.assertEqual(len(checked_speeds), 1)
        self.assertLess(checked_speeds[0], 0.6)

    def test_point_square_distance(self) -> None:
        center = np.asarray((2.0, 2.0))
        self.assertEqual(
            minimum_point_square_distance(np.asarray((2.0, 2.0)), center, 0.5),
            0.0,
        )
        self.assertAlmostEqual(
            minimum_point_square_distance(np.asarray((4.0, 2.0)), center, 0.5),
            1.5,
        )

    def test_sender_selection_covers_reachable_square_only(self) -> None:
        mover = _agent(0, (1.0, 1.0), radius=0.2, obstacle=False)
        near = _agent(1000, (2.0, 1.0), radius=0.5, obstacle=True)
        far = _agent(1001, (8.0, 8.0), radius=0.5, obstacle=True)
        selected = select_local_obstacle_senders(
            [mover],
            [near, far],
            maximum_step=0.75,
        )
        self.assertEqual([obstacle.agent_id for obstacle in selected], [1000])

    def test_local_sender_scope_is_lossless_for_one_step_audit(self) -> None:
        before = _agent(0, (1.0, 1.0), radius=0.2, obstacle=False)
        after = _agent(0, (1.75, 1.0), radius=0.2, obstacle=False)
        near = _agent(1000, (2.4, 1.0), radius=0.5, obstacle=True)
        far = _agent(1001, (8.0, 8.0), radius=0.5, obstacle=True)
        selected = select_local_obstacle_senders(
            [before],
            [near, far],
            maximum_step=0.75,
        )

        full_events = get_swept_collision_events(
            [before, near, far],
            [after, near, far],
        )
        local_events = get_swept_collision_events(
            [before, *selected],
            [after, *selected],
        )

        self.assertEqual(local_events, full_events)

    def test_attainable_edge_count_is_receiver_specific(self) -> None:
        near_receiver = _agent(0, (0.0, 0.0), radius=0.2, obstacle=False)
        far_receiver = _agent(1, (10.0, 0.0), radius=0.2, obstacle=False)
        square = _agent(1000, (1.5, 0.0), radius=0.5, obstacle=True)
        near_receiver.current_speed = 0.8
        far_receiver.current_speed = 0.8
        directions = {
            0: np.asarray((1.0, 0.0), dtype=float),
            1: np.asarray((-1.0, 0.0), dtype=float),
        }

        self.assertEqual(
            count_attainable_obstacle_message_edges(
                [near_receiver, far_receiver],
                [square],
                directions,
            ),
            1,
        )
        selected = select_local_obstacle_senders(
            [near_receiver, far_receiver],
            [square],
            maximum_step=0.8,
        )
        self.assertEqual(len(selected) * 2, 2)  # legacy union-local count

        graph, _, _ = build_runtime_graph(
            [near_receiver, far_receiver, square],
            directions,
            torch.device("cpu"),
        )
        swept = to_declared_position_features(graph.x)
        retained = swept_attainable_obstacle_edge_mask(
            swept,
            graph.edge_index,
        )
        obstacle_sources = swept[graph.edge_index[0], 6] >= 0.5
        self.assertEqual(int((retained & obstacle_sources).sum()), 1)

    def test_aggregate_keeps_incomplete_episode_in_denominator(self) -> None:
        complete = {
            "summary": {
                "status": "complete",
                "completed": True,
                "safe": True,
                "completed_and_safe": True,
                "agents_total": 7,
                "agents_arrived": 7,
                "timestamps": 20,
                "active_agent_proposals": 100,
                "executed_agent_actions": 98,
                "held_agent_actions": 2,
                "reservation_conflict_steps": 1,
                "reservation_groups": 1,
                "reservation_held_agent_actions": 1,
                "obstacle_message_edges": 3,
                "union_local_obstacle_message_edges": 12,
                "all_obstacle_message_edge_baseline": 20,
                "endpoint_collision_events": 0,
                "swept_collision_events": 0,
                "initial_gat_assessments": 10,
                "initial_gat_agent_decisions": 50,
                "initial_exact_collision_joint_proposals": 3,
                "initial_exact_positive_agent_decisions": 4,
                "initial_predicted_positive_agent_decisions": 5,
                "initial_proposal_tp": 4,
                "initial_proposal_fp": 1,
                "initial_proposal_tn": 45,
                "initial_proposal_fn": 0,
                "wall_seconds": 1.0,
            }
        }
        failed = {
            "summary": {
                "status": "safety_violation",
                "completed": False,
                "safe": False,
                "completed_and_safe": False,
                "agents_total": 8,
                "agents_arrived": 2,
                "timestamps": 5,
                "active_agent_proposals": 40,
                "executed_agent_actions": 40,
                "held_agent_actions": 0,
                "obstacle_message_edges": 2,
                "union_local_obstacle_message_edges": 8,
                "all_obstacle_message_edge_baseline": 10,
                "endpoint_collision_events": 0,
                "swept_collision_events": 1,
                "swept_only_collision_episode": True,
                "initial_gat_assessments": 5,
                "initial_gat_agent_decisions": 20,
                "initial_exact_collision_joint_proposals": 2,
                "initial_exact_positive_agent_decisions": 3,
                "initial_predicted_positive_agent_decisions": 2,
                "initial_proposal_tp": 2,
                "initial_proposal_fp": 0,
                "initial_proposal_tn": 17,
                "initial_proposal_fn": 1,
                "wall_seconds": 0.5,
            }
        }

        aggregate = aggregate_results([complete, failed])

        self.assertEqual(aggregate["episodes"], 2)
        self.assertEqual(aggregate["completed_and_safe_episodes"], 1)
        self.assertEqual(aggregate["collision_episodes"], 1)
        self.assertEqual(aggregate["swept_only_collision_episodes"], 1)
        self.assertEqual(aggregate["agents_arrived"], 9)
        self.assertEqual(aggregate["reservation_conflict_steps"], 1)
        self.assertEqual(aggregate["reservation_groups"], 1)
        self.assertEqual(aggregate["reservation_held_agent_actions"], 1)
        self.assertEqual(aggregate["obstacle_message_edges"], 5)
        self.assertEqual(aggregate["union_local_obstacle_message_edges"], 20)
        self.assertEqual(aggregate["all_obstacle_message_edge_baseline"], 30)
        self.assertAlmostEqual(
            aggregate["obstacle_message_edge_reduction_from_union_local"],
            0.75,
        )
        self.assertAlmostEqual(aggregate["safe_completion_rate"], 0.5)
        classification = aggregate["initial_proposal_classification"]
        self.assertEqual(classification["agent_decisions"], 70)
        self.assertEqual(classification["positive_support"], 7)
        self.assertEqual(
            (classification["tp"], classification["fp"], classification["tn"], classification["fn"]),
            (6, 1, 62, 1),
        )
        self.assertAlmostEqual(classification["precision"], 6 / 7)
        self.assertAlmostEqual(classification["recall"], 6 / 7)
        self.assertAlmostEqual(classification["f1"], 6 / 7)


if __name__ == "__main__":
    unittest.main()
