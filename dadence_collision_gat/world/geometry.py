import math

import numpy as np


def normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vec)

    if norm < eps:
        return np.zeros_like(vec)

    return vec / norm


def rotate(vec: np.ndarray, angle_degrees: float) -> np.ndarray:
    theta = math.radians(angle_degrees)

    rotation_matrix = np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ],
        dtype=float,
    )

    return rotation_matrix @ vec


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def clip_to_world(position: np.ndarray, world_size: float) -> np.ndarray:
    return np.clip(position, 0.0, world_size)