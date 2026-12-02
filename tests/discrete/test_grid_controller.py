from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace

from dadence_discrete.config import (
    CHECKPOINT_PATH,
    CONTROLLER_CYCLE_POLICY,
    DSTAR_CONTROLLER_POLICY,
    EXPECTED_PAIRED_EPISODES_SHA256,
    GOAL_COUNTS_BY_DIVISION,
    MANIFEST_PATH,
    NONMOVING_VETO_POLICY,
    PAIRED_KNOWN_MAP_MANIFEST_SHA256,
    RUNTIME_CAUSE_THRESHOLDS,
    RUNTIME_THRESHOLD_POLICY,
    TOTAL_ANIMATIONS,
    TOTAL_WORLDS,
    WORLD_COUNTS_BY_DIVISION,
)
from dadence_discrete.controller import ObstacleBlindDStarController
from dadence_discrete.gat import LargeWorldBenchmarkChecker
from dadence_discrete.obstacle_senders import (
    action_space_obstacle_senders,
)
from dadence_discrete.protocol import _canonical_sha256, load_manifest
from dadence_discrete.simulation import (
    resolve_deterministic_priority,
    simulate_discrete_scenario,
)
from dadence_discrete.trace_validation import validate_trace


def _assessment(
    agent_ids: list[int],
    *,
    full: set[int] = set(),
    agent: set[int] = set(),
    obstacle: set[int] = set(),
) -> SimpleNamespace:
    passes = {}
    hit_sets = {
        "full": full | obstacle,
        "agents_only": agent,
        "obstacles_only": obstacle,
    }
    for mode, hits in hit_sets.items():
        passes[mode] = SimpleNamespace(
            threshold=0.5,
            probabilities={
                agent_id: (0.99 if agent_id in hits else 0.01)
                for agent_id in agent_ids
            },
            predictions={
                agent_id: int(agent_id in hits)
                for agent_id in agent_ids
            },
        )
    unsafe = sorted(full | obstacle)
    causes = {}
    for agent_id in agent_ids:
        if agent_id not in unsafe:
            causes[agent_id] = "safe"
        elif agent_id in agent and agent_id in obstacle:
            causes[agent_id] = "mixed"
        elif agent_id in obstacle:
            causes[agent_id] = "obstacle"
        elif agent_id in agent:
            causes[agent_id] = "agent"
        else:
            causes[agent_id] = "ambiguous"
    return SimpleNamespace(
        passes=passes,
        unsafe_agents=unsafe,
        causes=causes,
    )


class _AlwaysSafeChecker:
    def reset_telemetry(self) -> None:
        return None

    def assess(self, agents, proposals, obstacle_cells, size):
        del proposals, obstacle_cells, size
        return _assessment([agent.agent_id for agent in agents])

    def provenance_payload(self):
        return {"adapter": type(self).__name__, "exact_geometry_used": False}


class _FlagStationaryChecker:
    def reset_telemetry(self) -> None:
        return None

    def assess(self, agents, proposals, obstacle_cells, size):
        del obstacle_cells, size
        waiters = {
            agent.agent_id
            for agent in agents
            if proposals[agent.agent_id] == agent.cell
        }
        return _assessment(
            [agent.agent_id for agent in agents],
            full=waiters,
        )

    def provenance_payload(self):
        return {"adapter": type(self).__name__, "exact_geometry_used": False}


class ObstacleBlindFinalSmokeTests(unittest.TestCase):
    def test_frozen_manifest_is_blind_and_paired(self):
        manifest = load_manifest(
            MANIFEST_PATH,
            checkpoint=CHECKPOINT_PATH,
        )
        self.assertEqual(len(manifest["episodes"]), TOTAL_WORLDS)
        self.assertEqual(
            len(manifest["animation_episode_ids"]),
            TOTAL_ANIMATIONS,
        )
        self.assertEqual(
            manifest["selection"]["world_counts_by_division"],
            WORLD_COUNTS_BY_DIVISION,
        )
        self.assertEqual(
            manifest["selection"]["goal_counts_by_division"],
            GOAL_COUNTS_BY_DIVISION,
        )
        self.assertEqual(
            _canonical_sha256(manifest["episodes"]),
            EXPECTED_PAIRED_EPISODES_SHA256,
        )
        self.assertFalse(manifest["scope"]["known_map"])
        self.assertTrue(manifest["scope"]["planner_obstacle_blind"])
        self.assertFalse(manifest["scope"]["sensor_blind"])
        self.assertEqual(
            manifest["runtime"]["controller_policy"],
            DSTAR_CONTROLLER_POLICY,
        )
        self.assertEqual(
            manifest["runtime"]["initial_obstacle_cells_supplied_to_controller"],
            [],
        )
        self.assertEqual(
            manifest["runtime"]["threshold_policy"],
            RUNTIME_THRESHOLD_POLICY,
        )
        self.assertEqual(
            manifest["runtime"]["cause_thresholds"],
            RUNTIME_CAUSE_THRESHOLDS,
        )
        self.assertEqual(
            manifest["runtime"]["controller_cycle_policy"],
            CONTROLLER_CYCLE_POLICY,
        )
        self.assertFalse(
            manifest["runtime"]["avoid_immediate_backtracking"]
        )
        self.assertEqual(
            manifest["runtime"]["nonmoving_veto_policy"],
            NONMOVING_VETO_POLICY,
        )
        self.assertTrue(
            manifest["scope"][
                "liveness_policy_selected_after_v4_full_replay"
            ]
        )
        self.assertTrue(
            manifest["scope"][
                "cycle_break_policy_selected_after_v5_full_replay"
            ]
        )

        self.assertEqual(
            manifest["selection"]["paired_known_map_manifest_sha256"],
            PAIRED_KNOWN_MAP_MANIFEST_SHA256,
        )
        self.assertEqual(
            manifest["selection"]["paired_episode_records_sha256"],
            EXPECTED_PAIRED_EPISODES_SHA256,
        )

    def test_action_space_obstacle_filter(self):
        actions, senders = action_space_obstacle_senders(
            [(2, 2), (4, 4)],
            frozenset({(2, 3), (0, 0), (4, 3)}),
            size=6,
        )
        self.assertIn((2, 3), actions)
        self.assertEqual(senders, {(2, 3), (4, 3)})

    def test_promoted_checkpoint_loads(self):
        checker = LargeWorldBenchmarkChecker(CHECKPOINT_PATH)
        self.assertEqual(checker.payload["input_dim"], 5)
        self.assertEqual(checker.payload["num_heads"], 4)
        self.assertEqual(checker.thresholds, RUNTIME_CAUSE_THRESHOLDS)
        self.assertEqual(
            checker.threshold_policy,
            RUNTIME_THRESHOLD_POLICY,
        )

    def test_dstar_initially_proposes_through_an_unseen_wall(self):
        controller = ObstacleBlindDStarController(
            3,
            [(0, 1)],
            [(2, 1)],
        )
        proposals, no_path, _updates = controller.propose(
            {0: (0, 1)},
            [0],
            tick=0,
            repair_round=0,
        )
        self.assertEqual(no_path, [])
        self.assertEqual(proposals[0], (1, 1))
        self.assertEqual(controller.known_obstacle_cells, frozenset())

    def test_repeated_joint_state_gets_one_tick_private_escape(self):
        controller = ObstacleBlindDStarController(
            3,
            [(0, 1)],
            [(2, 1)],
            avoid_immediate_backtracking=False,
        )
        positions = {0: (0, 1)}
        first, _no_path, first_updates = controller.propose(
            positions,
            [0],
            tick=0,
            repair_round=0,
        )
        self.assertEqual(first[0], (1, 1))
        self.assertEqual(first_updates, [])
        controller.begin_tick(1)
        second, _no_path, second_updates = controller.propose(
            positions,
            [0],
            tick=1,
            repair_round=0,
        )
        self.assertNotEqual(second[0], (1, 1))
        self.assertEqual(len(second_updates), 1)
        self.assertEqual(
            second_updates[0]["cause"],
            "repeated_joint_state",
        )
        self.assertEqual(
            second_updates[0]["memory"]["lifetime"],
            "one_tick",
        )

    def test_obstacle_veto_is_shared_and_permanent(self):
        controller = ObstacleBlindDStarController(
            4,
            [(0, 0), (0, 2)],
            [(3, 0), (3, 2)],
        )
        updates, changed = controller.apply_gat_vetoes(
            {0: (0, 0)},
            {0: (1, 0)},
            _assessment([0], obstacle={0}),
            tick=0,
            repair_round=0,
        )
        self.assertTrue(changed)
        self.assertEqual(
            updates[0]["action"],
            "shared_permanent_block_replan",
        )
        self.assertIn((1, 0), controller.known_obstacle_cells)
        for planner in controller.memory.planners.values():
            self.assertTrue(math.isinf(planner.dstar.cost((0, 0), (1, 0))))
        controller.begin_tick(1)
        for planner in controller.memory.planners.values():
            self.assertTrue(math.isinf(planner.dstar.cost((0, 0), (1, 0))))

    def test_agent_veto_is_private_and_expires_next_tick(self):
        controller = ObstacleBlindDStarController(
            4,
            [(0, 0)],
            [(3, 0)],
        )
        _updates, changed = controller.apply_gat_vetoes(
            {0: (0, 0)},
            {0: (1, 0)},
            _assessment([0], full={0}, agent={0}),
            tick=0,
            repair_round=0,
        )
        self.assertTrue(changed)
        self.assertTrue(
            math.isinf(
                controller.memory.planners[0].dstar.cost(
                    (0, 0),
                    (1, 0),
                )
            )
        )
        controller.begin_tick(1)
        self.assertEqual(
            controller.memory.planners[0].dstar.cost((0, 0), (1, 0)),
            1.0,
        )

    def test_stationary_occupant_is_protected_before_wait_filter(self):
        resolution = resolve_deterministic_priority(
            {0: (1, 1), 1: (1, 2)},
            {0: (1, 1), 1: (1, 1)},
        )
        self.assertEqual(resolution.proposals[0], (1, 1))
        self.assertEqual(resolution.proposals[1], (1, 2))
        self.assertEqual(
            [value["type"] for value in resolution.interventions],
            ["same_target"],
        )
        self.assertEqual(
            resolution.interventions[0]["blocked_agent"],
            1,
        )

    def test_known_goal_is_never_shared_as_an_obstacle(self):
        controller = ObstacleBlindDStarController(
            4,
            [(2, 0)],
            [(3, 0)],
        )
        updates, changed = controller.apply_gat_vetoes(
            {0: (2, 0)},
            {0: (3, 0)},
            _assessment([0], obstacle={0}),
            tick=0,
            repair_round=0,
        )
        self.assertTrue(changed)
        self.assertEqual(
            updates[0]["action"],
            "private_edge_block_replan",
        )
        self.assertNotIn((3, 0), controller.known_obstacle_cells)

    def test_exact_audit_does_not_shield_a_wall_false_negative(self):
        size = 3
        wall = (1, 1)
        universe = {
            (x, y) for x in range(size) for y in range(size)
        }
        world = SimpleNamespace(
            size=size,
            world_id="synthetic.png",
            name="synthetic.png",
            sha256="synthetic",
            relative_path="synthetic.png",
            obstacle_cells=frozenset({wall}),
            free_cells=frozenset(universe - {wall}),
            validate=lambda: None,
        )
        scenario = SimpleNamespace(
            scenario_id="synthetic",
            episode_id="synthetic",
            starts=((0, 1),),
            target_cells=((2, 1),),
            route_lengths=(4,),
            max_shortest_path=4,
            validate=lambda supplied_world: None,
            goals_for_mode=lambda mode: ((2, 1),),
        )
        trace = simulate_discrete_scenario(
            world,
            scenario,
            _AlwaysSafeChecker(),
            goal_mode="common",
            max_steps=1,
            required_agent_count=1,
        )
        self.assertEqual(trace["summary"]["status"], "safety_violation")
        self.assertFalse(trace["summary"]["safe"])
        self.assertEqual(trace["summary"]["safety_violations"], 1)
        self.assertEqual(
            trace["frames"][0]["after_positions"]["0"],
            [1, 1],
        )
        validate_trace(trace)

    def test_conflict_free_wait_veto_is_audit_only(self):
        size = 3
        universe = {
            (x, y) for x in range(size) for y in range(size)
        }
        world = SimpleNamespace(
            size=size,
            world_id="wait-invariant.png",
            name="wait-invariant.png",
            sha256="wait-invariant",
            relative_path="wait-invariant.png",
            obstacle_cells=frozenset(),
            free_cells=frozenset(universe),
            validate=lambda: None,
        )
        scenario = SimpleNamespace(
            scenario_id="wait-invariant",
            episode_id="wait-invariant",
            starts=((0, 0), (0, 2)),
            target_cells=((0, 0), (1, 2)),
            route_lengths=(0, 1),
            max_shortest_path=1,
            validate=lambda supplied_world: None,
            goals_for_mode=lambda mode: ((0, 0), (1, 2)),
        )
        trace = simulate_discrete_scenario(
            world,
            scenario,
            _FlagStationaryChecker(),
            goal_mode="multiple",
            max_steps=1,
            required_agent_count=2,
        )
        self.assertTrue(trace["summary"]["completed_and_safe"])
        self.assertEqual(trace["summary"]["ignored_nonmoving_vetoes"], 1)
        self.assertEqual(trace["summary"]["control_gat_vetoes"], 0)
        final_round = trace["frames"][0]["assessment_rounds"][-1]
        self.assertEqual(final_round["control_unsafe_agents"], [])
        self.assertEqual(
            final_round["ignored_nonmoving_veto_agents"],
            [0],
        )
        self.assertEqual(
            final_round["control_decision"],
            "accepted_ignored_nonmoving_veto",
        )
        validate_trace(trace)


if __name__ == "__main__":
    unittest.main()
