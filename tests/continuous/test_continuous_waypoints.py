from __future__ import annotations

import unittest

import numpy as np

from dadence_collision_gat.world.continuous_waypoints import (
    NoWaypointPathError,
    cardinal_shortest_path,
    plan_smoothed_waypoints,
    segment_has_disc_clearance,
)


class ContinuousWaypointControllerTests(unittest.TestCase):
    def test_cardinal_path_is_shortest_and_deterministic(self) -> None:
        free = np.ones((5, 5), dtype=bool)
        free[:4, 2] = False

        first = cardinal_shortest_path(free, (0, 0), (4, 0))
        second = cardinal_shortest_path(free, (0, 0), (4, 0))

        self.assertEqual(first, second)
        self.assertEqual(first[0], (0, 0))
        self.assertEqual(first[-1], (4, 0))
        self.assertEqual(len(first) - 1, 12)
        for left, right in zip(first, first[1:]):
            self.assertEqual(
                abs(left[0] - right[0]) + abs(left[1] - right[1]),
                1,
            )

    def test_smoothing_keeps_start_goal_and_avoids_expanded_obstacle(self) -> None:
        free = np.ones((5, 5), dtype=bool)
        free[2, 2] = False

        waypoints = plan_smoothed_waypoints(free, (0, 2), (4, 2), 0.2)

        self.assertEqual(waypoints[0], (0.5, 2.5))
        self.assertEqual(waypoints[-1], (4.5, 2.5))
        self.assertGreater(len(waypoints), 2)
        self.assertFalse(
            segment_has_disc_clearance(
                free,
                waypoints[0],
                waypoints[-1],
                0.2,
            )
        )
        for start, end in zip(waypoints, waypoints[1:]):
            self.assertTrue(segment_has_disc_clearance(free, start, end, 0.2))

    def test_open_world_smooths_to_one_segment(self) -> None:
        free = np.ones((6, 7), dtype=bool)

        waypoints = plan_smoothed_waypoints(free, (1, 1), (5, 4), 0.2)

        self.assertEqual(waypoints, [(1.5, 1.5), (5.5, 4.5)])

    def test_disc_that_does_not_fit_raises(self) -> None:
        free = np.zeros((3, 3), dtype=bool)
        free[1, :] = True

        with self.assertRaises(NoWaypointPathError):
            plan_smoothed_waypoints(free, (0, 1), (2, 1), 0.51)

    def test_disconnected_cells_raise(self) -> None:
        free = np.ones((3, 3), dtype=bool)
        free[:, 1] = False

        with self.assertRaises(NoWaypointPathError):
            cardinal_shortest_path(free, (0, 1), (2, 1))

    def test_negative_radius_is_rejected(self) -> None:
        free = np.ones((3, 3), dtype=bool)

        with self.assertRaises(ValueError):
            plan_smoothed_waypoints(free, (0, 0), (2, 2), -0.1)


if __name__ == "__main__":
    unittest.main()
