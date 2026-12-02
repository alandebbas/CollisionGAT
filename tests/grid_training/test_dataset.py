from __future__ import annotations

import unittest

from discrete_dstar_gat_raw5.entities import exact_discrete_cause_labels

from discrete_dstar_gat_raw5_largeworld_fix.dataset import (
    _collision_closed_base,
    _expanded_labels,
    generate_largeworld_scenario,
    scenario_fingerprint,
)


class LargeWorldDatasetTests(unittest.TestCase):
    def test_deterministic_dense_expansion_and_split_separation(self) -> None:
        first = generate_largeworld_scenario(
            17,
            seed=99,
            split="train",
        )
        repeated = generate_largeworld_scenario(
            17,
            seed=99,
            split="train",
        )
        validation = generate_largeworld_scenario(
            17,
            seed=99,
            split="validation",
        )
        self.assertEqual(first, repeated)
        self.assertEqual(
            scenario_fingerprint(first),
            scenario_fingerprint(repeated),
        )
        self.assertNotEqual(
            scenario_fingerprint(first),
            scenario_fingerprint(validation),
        )
        self.assertIn(first.scenario.size, (50, 60, 70, 80, 90, 100))
        self.assertLessEqual(len(first.scenario.positions), 6)
        self.assertEqual(
            len(first.scenario.obstacles),
            first.metadata.actual_obstacle_count,
        )

    def test_exact_labels_are_recomputed_after_embedding(self) -> None:
        value = generate_largeworld_scenario(
            8,
            seed=1234,
            split="calibration",
            sizes=(50,),
        )
        scenario = value.scenario
        exact = exact_discrete_cause_labels(
            scenario.agents(),
            scenario.proposal_map(),
            scenario.obstacles,
        )
        self.assertEqual(
            scenario.mover_ids,
            exact.mover_ids,
        )
        self.assertEqual(
            scenario.any_collision,
            tuple(int(item) for item in exact.any_collision),
        )
        self.assertEqual(
            scenario.agent_collision,
            tuple(int(item) for item in exact.agent_collision),
        )
        self.assertEqual(
            scenario.obstacle_collision,
            tuple(int(item) for item in exact.obstacle_collision),
        )
        self.assertFalse(
            set(scenario.positions) & set(scenario.obstacles)
        )

    def test_every_obstacle_regime_is_reached(self) -> None:
        regimes = {
            generate_largeworld_scenario(
                index,
                seed=2026,
                split="train",
            ).metadata.obstacle_regime
            for index in range(80)
        }
        self.assertEqual(
            regimes,
            {
                "legacy_cap",
                "medium_count",
                "large_count",
                "benchmark_density",
            },
        )

    def test_six_agent_subset_is_collision_closed(self) -> None:
        index = 813
        base, attempt = _collision_closed_base(
            index=index,
            seed=123_456_789 + index * 17,
            split="train",
        )
        self.assertEqual(attempt, 1)
        retained_count = min(6, len(base.positions))
        retained = _expanded_labels(
            positions=base.positions[:retained_count],
            proposals=base.proposals[:retained_count],
            active=base.active[:retained_count],
            obstacles=base.obstacles,
        )
        expected = {
            mover_id: (
                base.any_collision[offset],
                base.agent_collision[offset],
                base.obstacle_collision[offset],
            )
            for offset, mover_id in enumerate(base.mover_ids)
            if mover_id < retained_count
        }
        observed = {
            mover_id: (
                retained.any_collision[offset],
                retained.agent_collision[offset],
                retained.obstacle_collision[offset],
            )
            for offset, mover_id in enumerate(retained.mover_ids)
        }
        self.assertEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
