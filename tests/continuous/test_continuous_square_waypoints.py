from __future__ import annotations

import unittest

from dadence_collision_gat.world.continuous_square_waypoints import (
    NoSquareWaypointPathError,
    SquareObstacle,
    minimum_segment_square_distance,
    plan_square_obstacle_waypoints,
    segment_has_square_clearance,
)


class ContinuousSquareWaypointTests(unittest.TestCase):
    def assert_route_is_clear(
        self,
        route,
        obstacles,
        *,
        radius=0.22,
        world_size=25.0,
    ) -> None:
        self.assertGreaterEqual(len(route), 1)
        for start, end in zip(route, route[1:]):
            self.assertTrue(
                segment_has_square_clearance(
                    start,
                    end,
                    obstacles,
                    radius,
                    world_size,
                ),
                msg=f"unsafe route segment: {start} -> {end}",
            )

    def test_direct_clear_route_has_only_start_and_goal(self) -> None:
        route = plan_square_obstacle_waypoints(
            (2.5, 2.5),
            (22.5, 2.5),
            [],
            0.22,
            25.0,
        )
        self.assertEqual(route, [(2.5, 2.5), (22.5, 2.5)])

    def test_blocked_direct_route_is_deterministically_rerouted(self) -> None:
        obstacles = [SquareObstacle(center=(12.5, 12.5), half_size=2.0)]
        arguments = (
            (2.5, 12.5),
            (22.5, 12.5),
            obstacles,
            0.22,
            25.0,
        )
        first = plan_square_obstacle_waypoints(*arguments)
        second = plan_square_obstacle_waypoints(*arguments)

        self.assertEqual(first, second)
        self.assertEqual(first[0], (2.5, 12.5))
        self.assertEqual(first[-1], (22.5, 12.5))
        self.assertGreater(len(first), 2)
        self.assert_route_is_clear(first, obstacles)

    def test_mapping_obstacles_support_existing_synthetic_format(self) -> None:
        obstacles = [
            {"center": [12.5, 7.5], "half_size": 0.85},
            {"center": [17.8, 7.8], "half_size": 0.95},
            {"center": [17.35, 12.5], "half_size": 0.75},
            {"center": [7.2, 17.65], "half_size": 0.75},
            {"center": [12.2, 17.65], "half_size": 0.65},
        ]
        route = plan_square_obstacle_waypoints(
            (21.5, 15.5),
            (13.5, 14.5),
            obstacles,
            0.22,
            25.0,
        )

        self.assertEqual(route[0], (21.5, 15.5))
        self.assertEqual(route[-1], (13.5, 14.5))
        self.assert_route_is_clear(route, obstacles)

    def test_corner_clearance_uses_circular_not_square_inflation(self) -> None:
        obstacle = SquareObstacle(center=(5.0, 5.0), half_size=1.0)
        # This point lies inside the axis-expanded corner box for radius 0.5,
        # but its Euclidean distance from the true square exceeds 0.5.
        point = (6.4, 6.4)
        self.assertGreater(
            minimum_segment_square_distance(point, point, obstacle),
            0.5,
        )
        self.assertTrue(
            segment_has_square_clearance(
                point,
                point,
                [obstacle],
                0.5,
                25.0,
            )
        )

    def test_rejects_start_without_disc_clearance(self) -> None:
        obstacle = SquareObstacle(center=(5.0, 5.0), half_size=1.0)
        with self.assertRaisesRegex(ValueError, "start.*clearance"):
            plan_square_obstacle_waypoints(
                (5.0, 5.0),
                (10.0, 10.0),
                [obstacle],
                0.22,
                25.0,
            )

    def test_reports_when_a_square_wall_disconnects_the_lattice(self) -> None:
        obstacles = [
            SquareObstacle(center=(12.5, y), half_size=2.5)
            for y in (2.5, 7.5, 12.5, 17.5, 22.5)
        ]
        with self.assertRaises(NoSquareWaypointPathError):
            plan_square_obstacle_waypoints(
                (5.0, 12.5),
                (20.0, 12.5),
                obstacles,
                0.22,
                25.0,
            )


if __name__ == "__main__":
    unittest.main()
