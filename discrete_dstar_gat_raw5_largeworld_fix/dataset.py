"""Deterministic large-world collision scenes with dense obstacle senders.

The original raw-five generator already contains carefully constructed safe,
agent-collision, obstacle-collision, mixed, queue, boundary, and bottleneck
cases.  This module embeds those local physical scenes at random positions in
50--100 grids and adds independently sampled obstacle distractors.

The embedding preserves every original collision label: proposed cells that
were obstacle-free remain protected while original obstacle-entry targets
remain obstacles.  Labels are nevertheless recomputed from exact discrete
geometry after expansion as an integrity check.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from discrete_dstar_gat_raw5.dataset import (
    CASE_KINDS,
    Raw5Scenario,
    generate_scenario,
)
from discrete_dstar_gat_raw5.entities import (
    DiscreteAgent,
    exact_discrete_cause_labels,
)
from discrete_dstar_gat_raw5.grid import Cell

from .config import (
    MAX_AGENTS,
    OOD_INTERMEDIATE_SIZES,
    TRAIN_SIZES,
    VALIDATION_SIZES,
)
from .graph import build_scaled_raw5_graph


DATASET_SCHEMA_VERSION = "raw5_largeworld_embedded_dense_collision_closed_v2"
SPLITS = ("train", "validation", "calibration", "acceptance", "test", "ood")
_BASE_SPLIT = {
    "train": "train",
    "validation": "validation",
    "calibration": "calibration",
    "acceptance": "validation",
    "test": "test",
    "ood": "ood",
}
_SPLIT_SALTS = {
    name: value
    for name, value in zip(
        SPLITS,
        (
            0x128A_4D13,
            0x29F1_C857,
            0x3E62_7B91,
            0x4C05_1AE3,
            0x57D4_93AF,
            0x6B18_E245,
        ),
    )
}


@dataclass(frozen=True)
class LargeWorldScenarioMetadata:
    """Generation facts not represented by the base scenario dataclass."""

    source_size: int
    source_generation_attempt: int
    target_size: int
    translation: Cell
    requested_obstacle_count: int
    actual_obstacle_count: int
    obstacle_regime: str


@dataclass(frozen=True)
class LargeWorldScenario:
    """Expanded scene plus its reproducibility metadata."""

    scenario: Raw5Scenario
    metadata: LargeWorldScenarioMetadata


def _seed(master_seed: int, split: str, index: int) -> int:
    payload = (
        f"{DATASET_SCHEMA_VERSION}|{master_seed}|{_SPLIT_SALTS[split]}|{index}"
    ).encode("ascii")
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=8).digest(),
        "little",
    )


def _translated(cell: Cell, offset: Cell) -> Cell:
    return (cell[0] + offset[0], cell[1] + offset[1])


def _obstacle_target(
    rng: random.Random,
    size: int,
    minimum: int,
) -> tuple[int, str]:
    """Sample both small and benchmark-scale sender populations."""

    area = size * size
    draw = rng.random()
    if draw < 0.15:
        regime = "legacy_cap"
        requested = rng.randint(80, 160)
    elif draw < 0.40:
        regime = "medium_count"
        requested = rng.randint(256, min(1_200, area - 1))
    elif draw < 0.70:
        regime = "large_count"
        requested = rng.randint(
            min(1_000, area - 1),
            min(3_000, area - 1),
        )
    else:
        regime = "benchmark_density"
        requested = round(area * rng.uniform(0.40, 0.72))
    return max(minimum, min(requested, area - 1)), regime


def _expanded_labels(
    *,
    positions: Sequence[Cell],
    proposals: Sequence[Cell],
    active: Sequence[bool],
    obstacles: frozenset[Cell],
) -> object:
    agents = [
        DiscreteAgent(
            agent_id=index,
            cell=cell,
            goal=cell,
            active=bool(active[index]),
        )
        for index, cell in enumerate(positions)
    ]
    return exact_discrete_cause_labels(
        agents,
        {index: cell for index, cell in enumerate(proposals)},
        obstacles,
    )


def _collision_closed_base(
    *,
    index: int,
    seed: int,
    split: str,
) -> tuple[Raw5Scenario, int]:
    """Regenerate until removing agents above ``MAX_AGENTS`` changes no label.

    Some crowded random scenes contain a collision between a retained mover
    and a seventh-or-later agent.  Blindly slicing the first six agents would
    silently turn that retained positive into a negative.  This rejection
    loop keeps the intended case kind while ensuring the retained physical
    subscene is collision-closed.
    """

    for attempt in range(128):
        attempt_seed = seed ^ (
            0xA5A5_5A5A_D3C4_B2E1 + attempt * 0x9E37_79B9_7F4A_7C15
        )
        base = generate_scenario(
            index,
            seed=attempt_seed,
            split=split,
        )
        keep = min(MAX_AGENTS, len(base.positions))
        if keep == len(base.positions):
            return base, attempt
        retained = _expanded_labels(
            positions=base.positions[:keep],
            proposals=base.proposals[:keep],
            active=base.active[:keep],
            obstacles=base.obstacles,
        )
        expected_by_id = {
            mover_id: (
                int(base.any_collision[offset]),
                int(base.agent_collision[offset]),
                int(base.obstacle_collision[offset]),
            )
            for offset, mover_id in enumerate(base.mover_ids)
            if mover_id < keep
        }
        observed_by_id = {
            mover_id: (
                int(retained.any_collision[offset]),
                int(retained.agent_collision[offset]),
                int(retained.obstacle_collision[offset]),
            )
            for offset, mover_id in enumerate(retained.mover_ids)
        }
        if observed_by_id == expected_by_id:
            return base, attempt
    raise RuntimeError(
        "Unable to generate a collision-closed retained base scene after "
        "128 deterministic attempts"
    )


def generate_largeworld_scenario(
    index: int,
    *,
    seed: int,
    split: str,
    sizes: Sequence[int] | None = None,
) -> LargeWorldScenario:
    """Generate one deterministic expanded scene without global RNG state."""

    if index < 0:
        raise ValueError("index must be non-negative")
    split = split.lower()
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if sizes is None:
        sizes = (
            OOD_INTERMEDIATE_SIZES
            if split == "ood"
            else (
                VALIDATION_SIZES
                if split in {"validation", "calibration", "acceptance", "test"}
                else TRAIN_SIZES
            )
        )
    sizes = tuple(int(value) for value in sizes)
    if not sizes or any(value < 25 for value in sizes):
        raise ValueError("large-world sizes must be a non-empty sequence >=25")

    local_seed = _seed(int(seed), split, int(index))
    rng = random.Random(local_seed)
    base, base_attempt = _collision_closed_base(
        index=index,
        seed=local_seed,
        split=_BASE_SPLIT[split],
    )
    target_size = rng.choice(sizes)
    if target_size < base.size:
        raise ValueError("target size cannot be smaller than source scene")
    offset = (
        rng.randint(0, target_size - base.size),
        rng.randint(0, target_size - base.size),
    )

    keep = min(MAX_AGENTS, len(base.positions))
    positions = tuple(
        _translated(cell, offset) for cell in base.positions[:keep]
    )
    proposals = tuple(
        _translated(cell, offset) for cell in base.proposals[:keep]
    )
    active = tuple(bool(value) for value in base.active[:keep])
    translated_obstacles = {
        _translated(cell, offset) for cell in base.obstacles
    }

    # Do not turn a base obstacle-negative proposal into an obstacle entry.
    # Existing positive targets remain in translated_obstacles.
    base_obstacle_by_agent = {
        mover_id: int(base.obstacle_collision[mover_offset])
        for mover_offset, mover_id in enumerate(base.mover_ids)
        if mover_id < keep
    }
    protected = {
        proposals[agent_id]
        for agent_id, is_active in enumerate(active)
        if is_active and base_obstacle_by_agent.get(agent_id, 0) == 0
    }
    excluded = set(positions) | protected
    translated_obstacles.difference_update(excluded)

    target_count, regime = _obstacle_target(
        rng,
        target_size,
        len(translated_obstacles),
    )
    available = [
        (x, y)
        for x in range(target_size)
        for y in range(target_size)
        if (x, y) not in excluded
        and (x, y) not in translated_obstacles
    ]
    needed = min(target_count - len(translated_obstacles), len(available))
    if needed > 0:
        translated_obstacles.update(rng.sample(available, needed))
    obstacles = frozenset(translated_obstacles)

    labels = _expanded_labels(
        positions=positions,
        proposals=proposals,
        active=active,
        obstacles=obstacles,
    )
    focus_ids = tuple(value for value in base.focus_ids if value < keep)
    scenario = Raw5Scenario(
        scenario_id=int(index),
        split=_BASE_SPLIT[split],
        size=target_size,
        positions=positions,
        proposals=proposals,
        active=active,
        obstacles=obstacles,
        case_kind=base.case_kind,
        layout_kind=f"{base.layout_kind}+{regime}",
        focus_ids=focus_ids,
        mover_ids=tuple(int(value) for value in labels.mover_ids),
        any_collision=tuple(
            int(value) for value in labels.any_collision
        ),
        agent_collision=tuple(
            int(value) for value in labels.agent_collision
        ),
        obstacle_collision=tuple(
            int(value) for value in labels.obstacle_collision
        ),
        events=tuple(labels.events),
    )
    metadata = LargeWorldScenarioMetadata(
        source_size=int(base.size),
        source_generation_attempt=base_attempt,
        target_size=target_size,
        translation=offset,
        requested_obstacle_count=target_count,
        actual_obstacle_count=len(obstacles),
        obstacle_regime=regime,
    )
    return LargeWorldScenario(scenario=scenario, metadata=metadata)


def iter_largeworld_scenarios(
    count: int,
    *,
    seed: int,
    split: str,
    sizes: Sequence[int] | None = None,
) -> Iterator[LargeWorldScenario]:
    if count < 1:
        raise ValueError("count must be positive")
    for index in range(count):
        yield generate_largeworld_scenario(
            index,
            seed=seed,
            split=split,
            sizes=sizes,
        )


def scenario_fingerprint(value: LargeWorldScenario) -> str:
    scenario = value.scenario
    payload = repr(
        (
            DATASET_SCHEMA_VERSION,
            scenario.size,
            scenario.positions,
            scenario.proposals,
            scenario.active,
            tuple(sorted(scenario.obstacles)),
        )
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_largeworld_scenario_graph(
    value: LargeWorldScenario,
    message_mode: str,
) -> Data:
    """Render one expanded scene using the fixed-scale raw-five contract."""

    if message_mode not in ("full", "agents_only", "obstacles_only"):
        raise ValueError(f"unknown message mode: {message_mode}")
    scenario = value.scenario
    labels_by_mode = {
        "full": scenario.any_collision,
        "agents_only": scenario.agent_collision,
        "obstacles_only": scenario.obstacle_collision,
    }
    graph, mover_ids, _ = build_scaled_raw5_graph(
        scenario.agents(),
        scenario.proposal_map(),
        scenario.obstacles,
        scenario.size,
        labels=np.asarray(labels_by_mode[message_mode], dtype=np.float32),
        message_mode=message_mode,
    )
    if tuple(mover_ids) != scenario.mover_ids:
        raise ValueError("graph mover order disagrees with exact labels")
    graph.focus_mask = torch.zeros(graph.num_nodes, dtype=torch.bool)
    focus_ids = set(scenario.focus_ids)
    for mover_offset, mover_id in enumerate(mover_ids):
        graph.focus_mask[mover_offset] = mover_id in focus_ids
    graph.largeworld_size = torch.tensor(
        [scenario.size],
        dtype=torch.long,
    )
    graph.largeworld_obstacle_count = torch.tensor(
        [len(scenario.obstacles)],
        dtype=torch.long,
    )
    graph.largeworld_scenario_id = torch.tensor(
        [scenario.scenario_id],
        dtype=torch.long,
    )
    graph.largeworld_case = scenario.case_kind
    graph.largeworld_obstacle_regime = value.metadata.obstacle_regime
    return graph


__all__ = [
    "CASE_KINDS",
    "DATASET_SCHEMA_VERSION",
    "LargeWorldScenario",
    "LargeWorldScenarioMetadata",
    "SPLITS",
    "build_largeworld_scenario_graph",
    "generate_largeworld_scenario",
    "iter_largeworld_scenarios",
    "scenario_fingerprint",
]
