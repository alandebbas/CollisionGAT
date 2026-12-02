from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dadence_collision_gat.collision_gnn.runtime import (
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    OBSTACLE_HALF_SIZE,
    OBSTACLE_POSITIONS,
    SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
    SELECTIVE_WARNING_POLICY_MOVING_ONLY,
    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
    WORLD_SIZE,
    _moving_source_can_reach_held_receiver,
    choose_repair_agent,
    commit_validated_mixed_action,
    commit_joint_action_if_safe,
    get_actual_collision_events,
    initialize_world_entities,
    resolve_selective_action,
)


def _moving_agent(
    agent_id: int,
    position,
    speed: float = 1.0,
    radius: float = 0.2,
):
    return SimpleNamespace(
        agent_id=agent_id,
        position=np.asarray(position, dtype=float),
        radius=float(radius),
        current_speed=float(speed),
        active=True,
        is_obstacle=False,
    )


class JointCommitSafetyTests(unittest.TestCase):
    def test_new_runtime_initialization_has_no_overlap(self):
        agents = initialize_world_entities(
            num_agents=10,
            world_size=WORLD_SIZE,
            start_mode="clustered",
            min_radius=AGENT_RADIUS_MIN,
            max_radius=AGENT_RADIUS_MAX,
            use_obstacles=True,
            obstacle_positions=list(OBSTACLE_POSITIONS),
            obstacle_radius=OBSTACLE_HALF_SIZE,
            seed=13,
            avoid_initial_overlaps=True,
        )
        self.assertEqual(get_actual_collision_events(agents), [])

    def test_one_warning_holds_the_entire_joint_action(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        starts = [agent.position.copy() for agent in agents]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        committed = commit_joint_action_if_safe(
            agents,
            directions,
            predictions={0: 1, 1: 0},
            world_size=25.0,
        )

        self.assertFalse(committed)
        for agent, start in zip(agents, starts):
            np.testing.assert_array_equal(agent.position, start)
            np.testing.assert_array_equal(directions[agent.agent_id], np.zeros(2))
            self.assertEqual(agent.current_speed, 0.0)

    def test_all_safe_predictions_commit_every_mover(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        committed = commit_joint_action_if_safe(
            agents,
            directions,
            predictions={0: 0, 1: 0},
            world_size=25.0,
        )

        self.assertTrue(committed)
        np.testing.assert_array_equal(agents[0].position, np.asarray([2.0, 1.0]))
        np.testing.assert_array_equal(agents[1].position, np.asarray([3.0, 4.0]))

    def test_mixed_commit_respects_larger_world_override(self):
        agents = [_moving_agent(0, [49.0, 1.0])]
        directions = {0: np.asarray([1.0, 0.0])}

        moved = commit_validated_mixed_action(
            agents,
            directions,
            predictions={0: 0},
            world_size=50.0,
        )

        self.assertEqual(moved, [0])
        np.testing.assert_array_equal(agents[0].position, [50.0, 1.0])

    def test_moving_only_commit_refuses_a_positive_moving_proposal(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        starts = [agent.position.copy() for agent in agents]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        moved = commit_validated_mixed_action(
            agents,
            directions,
            predictions={0: 0, 1: 1},
            warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        )

        self.assertEqual(moved, [])
        for agent, start in zip(agents, starts):
            np.testing.assert_array_equal(agent.position, start)

    def test_missing_prediction_fails_closed(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        committed = commit_joint_action_if_safe(
            agents,
            directions,
            predictions={0: 0},
            world_size=25.0,
        )

        self.assertFalse(committed)
        for agent in agents:
            self.assertEqual(agent.current_speed, 0.0)

    def test_selective_resolution_holds_only_warned_mover(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        def checker(*_args, **_kwargs):
            return {0: 0.8, 1: 0.1}, {0: 1, 1: 0}, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.8, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={},
            )

        self.assertEqual(decision.final_held_ids, [0])
        self.assertEqual(decision.final_moving_ids, [1])
        moved = commit_validated_mixed_action(
            agents,
            directions,
            decision.final_predictions,
            attention=decision.final_attention,
        )
        self.assertEqual(moved, [1])
        np.testing.assert_array_equal(agents[0].position, [1.0, 1.0])
        np.testing.assert_array_equal(agents[1].position, [3.0, 4.0])

    def test_warned_stationary_receiver_holds_implicated_source(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        def checker(*_args, **_kwargs):
            return (
                {0: 0.8, 1: 0.1},
                {0: 1, 1: 0},
                {(1, 0): 0.9},
                {},
            )

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.8, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={(1, 0): 0.9},
            )

        self.assertEqual(decision.final_held_ids, [0, 1])
        self.assertTrue(decision.full_joint_hold)
        self.assertEqual(
            decision.warning_policy,
            SELECTIVE_WARNING_POLICY_ATTENTION_CASCADE,
        )

    def test_moving_only_policy_does_not_cascade_a_held_receiver_warning(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }
        checked_movers = []

        def checker(*_args, **_kwargs):
            checked_movers.append(
                tuple(
                    agent.agent_id
                    for agent in agents
                    if agent.current_speed > 0.0
                )
            )
            return (
                {0: 0.8, 1: 0.1},
                {0: 1, 1: 0},
                {(1, 0): 0.9},
                {},
            )

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.8, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={(1, 0): 0.9},
                warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
            )

        self.assertEqual(decision.final_held_ids, [0])
        self.assertEqual(decision.final_moving_ids, [1])
        self.assertEqual(
            decision.warning_policy,
            SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        )
        self.assertGreaterEqual(len(checked_movers), 3)
        self.assertIn((1,), checked_movers)
        moved = commit_validated_mixed_action(
            agents,
            directions,
            decision.final_predictions,
            attention=decision.final_attention,
            warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        )
        self.assertEqual(moved, [1])

    def test_moving_only_policy_rescores_and_fairly_readmits_safe_mover(self):
        agents = [_moving_agent(0, [1.0, 1.0]), _moving_agent(1, [3.0, 3.0])]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }
        checked_movers = []

        def checker(*_args, **_kwargs):
            movers = tuple(
                agent.agent_id
                for agent in agents
                if agent.current_speed > 0.0
            )
            checked_movers.append(movers)
            predictions = {
                0: int(0 in movers),
                1: int(movers == (0, 1)),
            }
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in predictions.items()
            }
            return probabilities, predictions, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.9},
                initial_predictions={0: 1, 1: 1},
                initial_attention={},
                wait_ages={0: 1, 1: 5},
                warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
            )

        self.assertEqual(decision.readmitted_ids, [1])
        self.assertEqual(decision.final_held_ids, [0])
        self.assertEqual(decision.final_moving_ids, [1])
        self.assertIn((), checked_movers)
        self.assertIn((1,), checked_movers)
        self.assertIn((0, 1), checked_movers)

    def test_sticky_warnings_hold_every_initially_warned_action(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [3.0, 3.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        def checker(*_args, **_kwargs):
            return {0: 0.1, 1: 0.1}, {0: 0, 1: 0}, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.8},
                initial_predictions={0: 1, 1: 1},
                initial_attention={},
                warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
                sticky_warnings=True,
                allow_readmission=False,
            )

        self.assertEqual(decision.initial_warned_ids, [0, 1])
        self.assertEqual(decision.cascade_held_ids, [0, 1])
        self.assertEqual(decision.readmitted_ids, [])
        self.assertEqual(decision.final_held_ids, [0, 1])
        self.assertEqual(decision.final_moving_ids, [])
        for agent_id, agent in enumerate(agents):
            self.assertEqual(agent.current_speed, 0.0)
            np.testing.assert_array_equal(directions[agent_id], np.zeros(2))

    def test_sticky_warnings_keep_later_cascade_warning_held(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [3.0, 3.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }
        predictions = iter(
            (
                {0: 0, 1: 1},
                {0: 0, 1: 0},
                {0: 0, 1: 0},
            )
        )

        def checker(*_args, **_kwargs):
            current = next(predictions)
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in current.items()
            }
            return probabilities, current, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={},
                warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
                sticky_warnings=True,
                allow_readmission=False,
            )

        self.assertEqual(decision.initial_warned_ids, [0])
        self.assertEqual(decision.cascade_held_ids, [0, 1])
        self.assertEqual(decision.readmitted_ids, [])
        self.assertEqual(decision.final_held_ids, [0, 1])
        self.assertEqual(decision.final_moving_ids, [])

    def test_sticky_warnings_fail_closed_on_missing_initial_prediction(self):
        agent = _moving_agent(0, [1.0, 1.0])
        directions = {0: np.asarray([1.0, 0.0])}

        def checker(*_args, **_kwargs):
            return {0: 0.1}, {0: 0}, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=[agent],
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={},
                initial_predictions={},
                initial_attention={},
                warning_policy=SELECTIVE_WARNING_POLICY_MOVING_ONLY,
                sticky_warnings=True,
                allow_readmission=False,
            )

        self.assertEqual(decision.initial_warned_ids, [0])
        self.assertEqual(decision.final_held_ids, [0])
        self.assertEqual(decision.final_moving_ids, [])

    def test_sticky_reachable_policy_never_readmits_later_warning(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [8.0, 8.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }
        predictions = iter(
            (
                {0: 0, 1: 1},
                {0: 0, 1: 0},
                {0: 0, 1: 0},
            )
        )

        def checker(*_args, **_kwargs):
            current = next(predictions)
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in current.items()
            }
            return probabilities, current, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={},
                warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
                sticky_warnings=True,
                allow_readmission=False,
            )

        self.assertEqual(decision.initial_warned_ids, [0])
        self.assertEqual(decision.cascade_held_ids, [0, 1])
        self.assertEqual(decision.readmitted_ids, [])
        self.assertEqual(decision.final_held_ids, [0, 1])
        self.assertEqual(decision.final_moving_ids, [])

    def test_reachable_held_receiver_uses_inclusive_clipped_reach_bound(self):
        source = _moving_agent(1, [24.75, 5.0])
        boundary_receiver = _moving_agent(0, [24.1, 5.0], speed=0.0)
        outside_receiver = _moving_agent(
            0,
            [24.1 - 1.0e-6, 5.0],
            speed=0.0,
        )
        directions = {
            0: np.zeros(2, dtype=float),
            1: np.asarray([1.0, 0.0]),
        }

        self.assertTrue(
            _moving_source_can_reach_held_receiver(
                source,
                boundary_receiver,
                directions,
                world_size=25.0,
            )
        )
        self.assertFalse(
            _moving_source_can_reach_held_receiver(
                source,
                outside_receiver,
                directions,
                world_size=25.0,
            )
        )

    def test_reachable_policy_does_not_cascade_a_distant_warning(self):
        agents = [
            _moving_agent(0, [5.0, 5.0]),
            _moving_agent(1, [20.0, 20.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([0.0, 1.0]),
        }

        def checker(*_args, **_kwargs):
            return (
                {0: 0.9, 1: 0.1},
                {0: 1, 1: 0},
                {(1, 0): 1.0},
                {},
            )

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={(1, 0): 1.0},
                warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
            )

        self.assertEqual(decision.final_held_ids, [0])
        self.assertEqual(decision.final_moving_ids, [1])
        self.assertEqual(
            decision.warning_policy,
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )

    def test_reachable_policy_serializes_holds_and_fair_readmission(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [10.0, 10.0]),
            _moving_agent(2, [20.0, 20.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([1.0, 0.0]),
            2: np.asarray([1.0, 0.0]),
        }
        checked_movers = []

        def checker(*_args, **_kwargs):
            movers = tuple(
                agent.agent_id
                for agent in agents
                if agent.current_speed > 0.0
            )
            checked_movers.append(movers)
            if movers == (0, 2):
                predictions = {0: 0, 1: 0, 2: 1}
            else:
                predictions = {0: 0, 1: 0, 2: 0}
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in predictions.items()
            }
            return probabilities, predictions, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.9, 2: 0.9},
                initial_predictions={0: 1, 1: 1, 2: 1},
                initial_attention={},
                wait_ages={0: 5, 1: 1, 2: 3},
                warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
            )

        self.assertEqual(checked_movers[:2], [(0, 2), (0,)])
        self.assertEqual(checked_movers[2:4], [(0, 2), (0, 1)])
        self.assertNotIn((), checked_movers)
        self.assertEqual(decision.readmitted_ids, [1])
        self.assertEqual(decision.final_held_ids, [2])
        self.assertEqual(decision.final_moving_ids, [0, 1])

    def test_reachable_policy_fails_closed_on_missing_predictions(self):
        direct_agent = _moving_agent(0, [1.0, 1.0])
        direct_directions = {0: np.asarray([1.0, 0.0])}
        self.assertEqual(
            commit_validated_mixed_action(
                [direct_agent],
                direct_directions,
                predictions={},
                warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
            ),
            [],
        )
        self.assertEqual(direct_agent.current_speed, 0.0)

        receiver = _moving_agent(0, [5.0, 5.0], speed=0.0)
        source = _moving_agent(1, [6.0, 5.0])
        starts = [receiver.position.copy(), source.position.copy()]
        directions = {
            0: np.zeros(2, dtype=float),
            1: np.asarray([1.0, 0.0]),
        }
        moved = commit_validated_mixed_action(
            [receiver, source],
            directions,
            predictions={1: 0},
            warning_policy=(
                SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
            ),
        )

        self.assertEqual(moved, [])
        for agent, start in zip((receiver, source), starts):
            np.testing.assert_array_equal(agent.position, start)
            self.assertEqual(agent.current_speed, 0.0)

    def test_reachable_policy_final_rescore_fails_closed_serially(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [10.0, 10.0]),
        ]
        directions = {
            0: np.asarray([1.0, 0.0]),
            1: np.asarray([1.0, 0.0]),
        }
        prediction_sequence = [
            {0: 0, 1: 0},
            {0: 0, 1: 0},
            {0: 1, 1: 0},
            {0: 0, 1: 1},
            {0: 0, 1: 0},
        ]
        checked_movers = []

        def checker(*_args, **_kwargs):
            checked_movers.append(
                tuple(
                    agent.agent_id
                    for agent in agents
                    if agent.current_speed > 0.0
                )
            )
            predictions = prediction_sequence[len(checked_movers) - 1]
            probabilities = {
                agent_id: 0.9 if prediction else 0.1
                for agent_id, prediction in predictions.items()
            }
            return probabilities, predictions, {}, {}

        with patch(
            "dadence_collision_gat.collision_gnn.runtime.run_collision_check",
            side_effect=checker,
        ):
            decision = resolve_selective_action(
                model=object(),
                agents=agents,
                directions=directions,
                device=object(),
                threshold=0.5,
                initial_probabilities={0: 0.9, 1: 0.1},
                initial_predictions={0: 1, 1: 0},
                initial_attention={},
                warning_policy=(
                    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER
                ),
            )

        self.assertEqual(
            checked_movers,
            [(1,), (0, 1), (0, 1), (1,), ()],
        )
        self.assertEqual(decision.selection_checks, 5)
        self.assertTrue(decision.full_joint_hold)
        self.assertEqual(decision.final_held_ids, [0, 1])
        self.assertEqual(decision.final_moving_ids, [])
        for agent in agents:
            self.assertEqual(agent.current_speed, 0.0)

    def test_repair_selection_is_fair_before_repeating(self):
        agents = [
            _moving_agent(0, [1.0, 1.0]),
            _moving_agent(1, [2.0, 2.0]),
            _moving_agent(2, [3.0, 3.0]),
        ]
        probabilities = {0: 0.9, 1: 0.8, 2: 0.7}
        counts = {}
        selected = []
        for _ in range(3):
            agent_id = choose_repair_agent(
                [0, 1, 2],
                {},
                probabilities,
                agents,
                repair_counts=counts,
            )
            selected.append(agent_id)
            counts[agent_id] = counts.get(agent_id, 0) + 1
        self.assertEqual(selected, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
