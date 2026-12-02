from __future__ import annotations

import unittest

from dadence_collision_gat.collision_gnn.config import (
    BEST_CHECKPOINT,
    PROJECT_DIR,
    resolve_experiment_output,
)
from dadence_collision_gat.collision_gnn.runtime import simulate_checkpoint


class RuntimePolicyTests(unittest.TestCase):
    def test_recommended_runtime_uses_selective_fallback_policy(self) -> None:
        result = simulate_checkpoint(
            BEST_CHECKPOINT,
            seed=13,
            max_timesteps=3,
            max_repair_attempts=2,
        )
        self.assertEqual(
            result["unresolved_risk_policy"],
            "selective_hold_with_revalidation",
        )
        self.assertTrue(result["collision_free_initialization"])
        self.assertGreaterEqual(result["safety_holds"], 0)
        self.assertGreaterEqual(result["partial_hold_steps"], 0)
        self.assertGreaterEqual(result["full_joint_holds"], 0)


class ReleasePolicyTests(unittest.TestCase):
    def test_output_isolation(self) -> None:
        valid = resolve_experiment_output(PROJECT_DIR / "outputs" / "x.json")
        self.assertTrue(valid.is_relative_to(PROJECT_DIR))
        with self.assertRaises(ValueError):
            resolve_experiment_output(PROJECT_DIR.parent / "outside.json")


if __name__ == "__main__":
    unittest.main()
