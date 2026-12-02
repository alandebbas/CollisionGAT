import math
import unittest

import numpy as np
import torch

from continuous_swept_gat.entities import AgentState, SquareObstacle
from continuous_swept_gat.geometry import (
    attainable_obstacle_mask,
    segment_square_distances,
    swept_disc_pair_matrix,
    swept_disc_square_matrix,
)


class SweptGeometryTests(unittest.TestCase):
    def test_synchronous_head_on_crossing(self):
        starts = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        ends = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
        matrix = swept_disc_pair_matrix(starts, ends, torch.tensor([0.2, 0.2]))
        self.assertTrue(bool(matrix[0, 1]))
        self.assertTrue(bool(matrix[1, 0]))

    def test_geometric_crossing_at_different_times_is_safe(self):
        # Both center segments pass through the origin, but not at the same
        # common lambda.  The synchronous swept predicate is therefore safe.
        starts = torch.tensor([[-1.0, 0.0], [0.0, -0.2]], dtype=torch.float64)
        ends = torch.tensor([[1.0, 0.0], [0.0, 1.8]], dtype=torch.float64)
        matrix = swept_disc_pair_matrix(starts, ends, torch.tensor([0.1, 0.1]))
        self.assertFalse(bool(matrix[0, 1]))

    def test_tangent_contact_is_inclusive(self):
        starts = torch.tensor([[-1.0, 0.0], [0.0, 0.4]], dtype=torch.float64)
        ends = torch.tensor([[1.0, 0.0], [0.0, 0.4]], dtype=torch.float64)
        matrix = swept_disc_pair_matrix(starts, ends, torch.tensor([0.2, 0.2]))
        self.assertTrue(bool(matrix[0, 1]))

    def test_square_face_collision(self):
        collision = swept_disc_square_matrix(
            torch.tensor([[-1.0, 0.0]]),
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([0.1]),
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([0.4]),
        )
        self.assertTrue(bool(collision[0, 0]))

    def test_rounded_corner_hit(self):
        collision = swept_disc_square_matrix(
            torch.tensor([[0.25, 0.80]]),
            torch.tensor([[0.80, 0.25]]),
            torch.tensor([0.20]),
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([0.40]),
        )
        self.assertTrue(bool(collision[0, 0]))

    def test_rounded_corner_near_miss_not_inflated_box_false_positive(self):
        # Nearest corner distance is 0.30/sqrt(2) > 0.20, although part of
        # the segment lies inside the square expanded independently in x/y.
        collision = swept_disc_square_matrix(
            torch.tensor([[0.30, 0.80]]),
            torch.tensor([[0.80, 0.30]]),
            torch.tensor([0.20]),
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([0.40]),
        )
        self.assertFalse(bool(collision[0, 0]))

    def test_segment_starting_inside_square_has_zero_distance(self):
        distance = segment_square_distances(
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([[2.0, 0.0]]),
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([0.4]),
        )
        self.assertAlmostEqual(float(distance[0, 0]), 0.0, places=12)

    def test_attainable_filter_never_removes_true_swept_collision(self):
        rng = np.random.default_rng(99173)
        for case in range(750):
            current = rng.uniform(-3.0, 3.0, size=2)
            declared = current + rng.uniform(-2.0, 2.0, size=2)
            radius = float(rng.uniform(0.05, 0.6))
            center = rng.uniform(-3.0, 3.0, size=2)
            half_size = float(rng.uniform(0.05, 0.9))
            agent = AgentState(case, tuple(current), tuple(declared), radius)
            obstacle = SquareObstacle(1000 + case, tuple(center), half_size)
            collision = swept_disc_square_matrix(
                torch.as_tensor(current).reshape(1, 2),
                torch.as_tensor(declared).reshape(1, 2),
                torch.tensor([radius]),
                torch.as_tensor(center).reshape(1, 2),
                torch.tensor([half_size]),
            )[0, 0]
            selected = attainable_obstacle_mask((agent,), (obstacle,))[0]
            if bool(collision):
                self.assertTrue(bool(selected), f"lossy broad phase at case {case}")


if __name__ == "__main__":
    unittest.main()
