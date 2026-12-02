from __future__ import annotations

import unittest

import numpy as np
import torch

from dadence_collision_gat.collision_gnn.config import CASE_EXPECTED_LABELS
from dadence_collision_gat.collision_gnn.fresh_goal_dataset import (
    assert_disjoint_rollout_seeds,
    generate_goal_rollout,
)
from dadence_collision_gat.collision_gnn.targeted_dataset import (
    generate_scenario_variants,
)
from dadence_collision_gat.world.agents import Agent
from dadence_collision_gat.world.audit import (
    check_agent_agent_collision,
    check_agent_square_obstacle_collision,
)
from dadence_collision_gat.world.swept_geometry import (
    swept_agent_agent_collision,
    swept_agent_square_obstacle_collision,
)


def agent(agent_id, position, radius=0.2, obstacle=False):
    return Agent(
        agent_id=agent_id,
        position=np.asarray(position, dtype=float),
        radius=radius,
        base_speed=0.0 if obstacle else 1.0,
        current_speed=0.0 if obstacle else 1.0,
        is_obstacle=obstacle,
    )


class DataAndGeometryTests(unittest.TestCase):
    def test_targeted_cases_have_expected_focus_labels(self) -> None:
        for scenario_id, seed in ((0, 100), (1, 200)):
            graphs = generate_scenario_variants(scenario_id, 0, seed)
            self.assertEqual(len(graphs), 8)
            for case_code, graph in enumerate(graphs):
                self.assertEqual(graph.x.size(1), 7)
                self.assertTrue(
                    bool(
                        (
                            graph.y[graph.focus_mask]
                            == CASE_EXPECTED_LABELS[case_code]
                        ).all()
                    )
                )

    def test_fresh_rollout_is_deterministic_and_groupable(self) -> None:
        first = generate_goal_rollout(20_000_123, split_code=1, max_steps=3)
        second = generate_goal_rollout(20_000_123, split_code=1, max_steps=3)
        self.assertEqual(len(first), 3)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left.x, right.x))
            self.assertTrue(torch.equal(left.edge_index, right.edge_index))
            self.assertTrue(torch.equal(left.y, right.y))
        assert_disjoint_rollout_seeds([10_000_000], [20_000_000])
        with self.assertRaises(ValueError):
            assert_disjoint_rollout_seeds([20_000_000], [20_000_000])

    def test_endpoint_geometry_for_disc_and_square(self) -> None:
        left = agent(0, (0.0, 0.0), radius=0.25)
        right = agent(1, (0.4, 0.0), radius=0.20)
        obstacle = agent(1000, (2.0, 2.0), radius=0.75, obstacle=True)
        self.assertTrue(check_agent_agent_collision(left, right)["collision"])
        mover = agent(2, (1.1, 2.0), radius=0.2)
        self.assertTrue(
            check_agent_square_obstacle_collision(mover, obstacle)["collision"]
        )
        corner_miss = agent(3, (2.90, 2.90), radius=0.2)
        self.assertFalse(
            check_agent_square_obstacle_collision(corner_miss, obstacle)[
                "collision"
            ]
        )

    def test_swept_audit_detects_endpoint_clear_crossing(self) -> None:
        before_a = agent(0, (0.0, 0.0))
        after_a = agent(0, (2.0, 0.0))
        before_b = agent(1, (2.0, 0.0))
        after_b = agent(1, (0.0, 0.0))
        event = swept_agent_agent_collision(before_a, after_a, before_b, after_b)
        self.assertTrue(event["collision"])
        self.assertAlmostEqual(event["t_star"], 0.5)

        obstacle = agent(1000, (1.0, 1.0), radius=0.25, obstacle=True)
        before = agent(2, (0.0, 1.0), radius=0.1)
        after = agent(2, (2.0, 1.0), radius=0.1)
        self.assertTrue(
            swept_agent_square_obstacle_collision(before, after, obstacle)[
                "collision"
            ]
        )

    def test_swept_disc_square_uses_rounded_corner_geometry(self) -> None:
        obstacle = agent(1000, (0.0, 0.0), radius=0.5, obstacle=True)
        # Both coordinates lie inside the old square inflated by 0.2, but the
        # Euclidean distance to the actual corner is sqrt(0.15^2 + 0.15^2).
        clear = agent(2, (0.65, 0.65), radius=0.2)
        clear_event = swept_agent_square_obstacle_collision(
            clear,
            agent(2, (0.65, 0.65), radius=0.2),
            obstacle,
        )
        self.assertFalse(clear_event["collision"])
        self.assertGreater(clear_event["margin"], 0.0)

        touching = agent(3, (0.64, 0.64), radius=0.2)
        touching_event = swept_agent_square_obstacle_collision(
            touching,
            agent(3, (0.64, 0.64), radius=0.2),
            obstacle,
        )
        self.assertTrue(touching_event["collision"])
        self.assertLessEqual(touching_event["margin"], 0.0)


if __name__ == "__main__":
    unittest.main()
