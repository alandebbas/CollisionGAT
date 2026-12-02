import tempfile
import unittest
from pathlib import Path

from continuous_swept_gat.controller_evaluation import aggregate_results
from continuous_swept_gat.controller_confirmation import run_locked_confirmation
from continuous_swept_gat.controllers import (
    CheckerDecision,
    ExactOracleChecker,
    REPAIR_OPTIONS,
    UngatedChecker,
    simulate_episode,
)
from continuous_swept_gat.episodes import (
    generate_episode_suite,
    generate_split_episode_suite,
    load_or_create_locked_suite,
    load_or_create_split_suite,
    validate_episode,
)
from continuous_swept_gat.threshold_development import candidate_thresholds


class AlwaysUnsafeChecker:
    name = "always_unsafe_test"

    def assess(self, scene):
        return CheckerDecision(
            unsafe_ids={agent.agent_id for agent in scene.agents},
            scores={agent.agent_id: 1.0 for agent in scene.agents},
        )


class ControllerEvaluationTests(unittest.TestCase):
    def test_locked_suite_is_deterministic_valid_and_hashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "episodes.json"
            first, first_payload = load_or_create_locked_suite(path, 6, 20260801)
            second, second_payload = load_or_create_locked_suite(path, 6, 20260801)
            self.assertEqual(first_payload, second_payload)
            self.assertEqual(
                [episode.to_dict() for episode in first],
                [episode.to_dict() for episode in second],
            )
            self.assertTrue(all(validate_episode(episode) == [] for episode in first))
            self.assertTrue(
                all(episode.group_id.startswith("heldout-continuous-v1-") for episode in first)
            )

    def test_development_and_confirmation_suites_are_disjoint(self):
        development = generate_split_episode_suite(8, 20260811, "development_test")
        confirmation = generate_split_episode_suite(8, 20260829, "confirmation_test")
        self.assertTrue(all(validate_episode(episode) == [] for episode in development))
        self.assertTrue(all(validate_episode(episode) == [] for episode in confirmation))
        self.assertTrue(
            set(episode.group_id for episode in development).isdisjoint(
                episode.group_id for episode in confirmation
            )
        )
        self.assertNotEqual(
            [episode.to_dict() for episode in development],
            [episode.to_dict() for episode in confirmation],
        )

    def test_split_suite_lock_and_threshold_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "development.json"
            first, first_payload = load_or_create_split_suite(
                path, 6, 20260811, "development_test"
            )
            second, second_payload = load_or_create_split_suite(
                path, 6, 20260811, "development_test"
            )
            self.assertEqual(first_payload, second_payload)
            self.assertEqual(
                [episode.to_dict() for episode in first],
                [episode.to_dict() for episode in second],
            )
        thresholds = candidate_thresholds(0.08823242038488388)
        self.assertEqual(thresholds[0], 0.08823242038488388)
        self.assertIn(0.5, thresholds)
        self.assertEqual(thresholds[-1], 0.99)
        self.assertEqual(len(thresholds), 38)

    def test_ungated_executes_but_audit_records_head_on_collision(self):
        head_on = generate_episode_suite(3, 7)[0]
        result, trace = simulate_episode(
            head_on, UngatedChecker(), max_steps=30, record_trace=True
        )
        self.assertFalse(result["completed"])
        self.assertEqual(result["termination"], "executed_collision")
        self.assertGreater(result["executed_collision_events"], 0)
        self.assertTrue(
            any(
                candidate["exact_events"]
                for frame in trace["frames"]
                for candidate in frame["candidates"]
            )
        )

    def test_exact_oracle_uses_same_repairs_and_completes_head_on_safely(self):
        head_on = generate_episode_suite(3, 7)[0]
        result, trace = simulate_episode(
            head_on, ExactOracleChecker(), max_steps=40, record_trace=True
        )
        self.assertTrue(result["completed"])
        self.assertEqual(result["executed_collision_events"], 0)
        self.assertGreater(result["repair_evaluations"], 0)
        self.assertEqual(
            trace["repair_order"], [option.name for option in REPAIR_OPTIONS]
        )

    def test_exhausted_repairs_produce_joint_holds(self):
        head_on = generate_episode_suite(3, 7)[0]
        result, _ = simulate_episode(
            head_on,
            AlwaysUnsafeChecker(),
            max_steps=50,
            stall_limit=3,
        )
        self.assertEqual(result["termination"], "stalled_after_holds")
        self.assertEqual(result["holds"], 3)
        self.assertEqual(result["path_length"], 0.0)
        self.assertEqual(result["executed_collision_events"], 0)

    def test_aggregate_reports_completion_collision_and_repairs(self):
        episodes = generate_episode_suite(3, 7)
        rows = [
            simulate_episode(episode, UngatedChecker(), max_steps=30)[0]
            for episode in episodes
        ]
        summary = aggregate_results(rows)
        self.assertEqual(summary["episodes"], 3)
        self.assertGreater(summary["executed_collision_events"], 0)
        self.assertEqual(summary["repair_evaluations"], 0)

    def test_confirmation_refuses_to_overwrite_existing_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "controller_results.json").write_text("{}\n")
            with self.assertRaisesRegex(FileExistsError, "refusing"):
                run_locked_confirmation(
                    output,
                    output / "unused-checkpoint.pt",
                    output / "unused-lock.json",
                )


if __name__ == "__main__":
    unittest.main()
