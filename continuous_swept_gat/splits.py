"""Deterministic group-level splitting with exact leakage checks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Mapping


SPLIT_NAMES = ("train", "validation", "calibration", "test")


@dataclass(frozen=True)
class SplitFractions:
    train: float = 0.70
    validation: float = 0.10
    calibration: float = 0.10
    test: float = 0.10

    def as_dict(self) -> dict[str, float]:
        values = {
            "train": self.train,
            "validation": self.validation,
            "calibration": self.calibration,
            "test": self.test,
        }
        if any(value < 0.0 for value in values.values()):
            raise ValueError("Split fractions cannot be negative")
        if abs(sum(values.values()) - 1.0) > 1.0e-9:
            raise ValueError("Split fractions must sum to one")
        return values


def _stable_key(group_id: str, seed: int) -> bytes:
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()


def partition_group_ids(
    group_ids: Iterable[str],
    seed: int,
    fractions: SplitFractions = SplitFractions(),
) -> dict[str, str]:
    """Map each unique group to one split, never individual graph samples."""

    materialized = list(group_ids)
    unique = sorted(set(materialized), key=lambda group_id: _stable_key(group_id, seed))
    if len(unique) != len(materialized):
        # ``group_ids`` may intentionally repeat when called on samples.  Repeats
        # are harmless; the set above is the unit of assignment.
        pass
    n = len(unique)
    if n == 0:
        return {}
    values = fractions.as_dict()
    raw = {name: n * values[name] for name in SPLIT_NAMES}
    counts = {name: int(raw[name]) for name in SPLIT_NAMES}
    remaining = n - sum(counts.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda name: (raw[name] - counts[name], values[name], name),
        reverse=True,
    )
    for name in order[:remaining]:
        counts[name] += 1

    positive = [name for name in SPLIT_NAMES if values[name] > 0.0]
    if n >= len(positive):
        for empty_name in [name for name in positive if counts[name] == 0]:
            donor = max(positive, key=lambda name: counts[name])
            if counts[donor] <= 1:
                break
            counts[donor] -= 1
            counts[empty_name] += 1

    assignment: dict[str, str] = {}
    cursor = 0
    for name in SPLIT_NAMES:
        for group_id in unique[cursor : cursor + counts[name]]:
            assignment[group_id] = name
        cursor += counts[name]
    assert cursor == n
    return assignment


def assert_group_disjoint(split_to_group_ids: Mapping[str, Iterable[str]]) -> None:
    seen: dict[str, str] = {}
    for split, group_ids in split_to_group_ids.items():
        for group_id in group_ids:
            previous = seen.get(group_id)
            if previous is not None and previous != split:
                raise ValueError(
                    f"Group leakage: {group_id!r} occurs in {previous} and {split}"
                )
            seen[group_id] = split
