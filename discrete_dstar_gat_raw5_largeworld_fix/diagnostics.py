"""Controlled diagnostics for coordinate shift and sender-count dilution.

These routines use exact knowledge only to construct *offline test cases* and
identify the known relevant obstacle in attention telemetry.  They are not a
controller and must never be placed in the online action path.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Sequence

from discrete_dstar_gat_raw5.checker import Raw5CollisionGAT
from discrete_dstar_gat_raw5.entities import DiscreteAgent
from discrete_dstar_gat_raw5.grid import Cell


@dataclass(frozen=True)
class DilutionPoint:
    size: int
    current: Cell
    proposed_obstacle: Cell
    obstacle_sender_count: int
    probability: float
    threshold: float
    prediction: int
    relevant_attention_by_head: tuple[float, ...]
    relevant_rank_by_head: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _obstacles(
    *,
    size: int,
    current: Cell,
    target: Cell,
    count: int,
    seed: int,
) -> frozenset[Cell]:
    if count < 1 or count > size * size - 1:
        raise ValueError("count must leave room for the moving agent")
    if current == target:
        raise ValueError("diagnostic action must move into an adjacent obstacle")
    available = [
        (x, y)
        for x in range(size)
        for y in range(size)
        if (x, y) not in {current, target}
    ]
    rng = random.Random(seed)
    rng.shuffle(available)
    return frozenset((target, *available[: count - 1]))


def _point(
    checker: Raw5CollisionGAT,
    *,
    size: int,
    current: Cell,
    target: Cell,
    obstacle_count: int,
    seed: int,
) -> DilutionPoint:
    obstacles = _obstacles(
        size=size,
        current=current,
        target=target,
        count=obstacle_count,
        seed=seed,
    )
    prediction = checker._predict_mode(
        [DiscreteAgent(0, current, target)],
        {0: target},
        obstacles,
        size,
        "obstacles_only",
    )
    relevant = next(
        edge
        for edge in prediction.attention_edges
        if tuple(edge["source_cell"]) == target
    )
    relevant_heads = tuple(float(value) for value in relevant["heads"])
    ranks = []
    for head in range(len(relevant_heads)):
        descending = sorted(
            (
                float(edge["heads"][head])
                for edge in prediction.attention_edges
            ),
            reverse=True,
        )
        ranks.append(descending.index(relevant_heads[head]) + 1)
    probability = float(prediction.probabilities[0])
    return DilutionPoint(
        size=size,
        current=current,
        proposed_obstacle=target,
        obstacle_sender_count=obstacle_count,
        probability=probability,
        threshold=float(prediction.threshold),
        prediction=int(prediction.predictions[0]),
        relevant_attention_by_head=relevant_heads,
        relevant_rank_by_head=tuple(ranks),
    )


def obstacle_dilution_sweep(
    checker: Raw5CollisionGAT,
    *,
    size: int = 100,
    current: Cell = (49, 49),
    target: Cell = (50, 49),
    sender_counts: Sequence[int] = (1, 10, 160, 1_000, 3_000, 8_000),
    seed: int = 1,
) -> tuple[DilutionPoint, ...]:
    """Hold one positive action fixed while adding irrelevant obstacles."""

    return tuple(
        _point(
            checker,
            size=size,
            current=current,
            target=target,
            obstacle_count=int(count),
            seed=seed,
        )
        for count in sender_counts
    )


def obstacle_translation_sweep(
    checker: Raw5CollisionGAT,
    *,
    size: int = 100,
    obstacle_count: int = 160,
    seed: int = 1,
) -> tuple[DilutionPoint, ...]:
    """Translate the same one-cell positive pattern across the fixed frame."""

    pairs = (
        ((1, 1), (2, 1)),
        ((49, 49), (50, 49)),
        ((97, 97), (98, 97)),
        ((1, 97), (2, 97)),
        ((97, 1), (98, 1)),
    )
    return tuple(
        _point(
            checker,
            size=size,
            current=current,
            target=target,
            obstacle_count=obstacle_count,
            seed=seed,
        )
        for current, target in pairs
    )


__all__ = [
    "DilutionPoint",
    "obstacle_dilution_sweep",
    "obstacle_translation_sweep",
]
