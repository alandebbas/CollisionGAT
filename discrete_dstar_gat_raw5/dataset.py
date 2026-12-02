"""Deterministic procedural datasets for the raw-five discrete collision GAT.

Each physical scenario can be rendered as three message-passing views:

``full``
    Agent and obstacle senders are present; labels are the union of all
    collision causes.
``agents_only``
    Only agent senders contribute messages; labels contain agent-agent
    collision causes.
``obstacles_only``
    Only obstacle senders contribute messages; labels contain obstacle-entry
    causes.

The view-specific supervision is important.  Reusing the full label for a
sender-ablated graph would teach a contradiction whenever the hidden cause was
removed.  Scenarios are generated from ``(split, seed, index)`` on demand, so a
large training corpus does not need to reside in memory.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .entities import DiscreteAgent, exact_discrete_cause_labels
from .graph import build_raw5_graph
from .grid import Cell, cardinal_neighbors


DATASET_SCHEMA_VERSION = "raw5-discrete-v2-size-disjoint"
IN_DISTRIBUTION_SIZES = tuple(range(9, 24))
OOD_SIZES = (7, 8, 24, 25)

MESSAGE_MODES = ("full", "agents_only", "obstacles_only")
MODE_CODE = {mode: index for index, mode in enumerate(MESSAGE_MODES)}

CASE_KINDS = (
    "safe_random",
    "safe_wait",
    "adjacent_safe",
    "parallel_safe",
    "following_safe",
    "cyclic_rotation_4_safe",
    "near_obstacle_safe",
    "obstacle_entry",
    "same_target_2",
    "same_target_3",
    "same_target_merge_4_6",
    "mixed_obstacle_merge",
    "head_on_swap",
    "stationary_occupancy",
    "mixed_simultaneous",
    "crowded_random",
    "boundary_corridor",
    "bottleneck_queue_advance_safe",
    "bottleneck_queue_wait_safe",
    "bottleneck_vacate_safe",
    "bottleneck_retry_agent_conflict",
)
CASE_CODE = {kind: index for index, kind in enumerate(CASE_KINDS)}

LAYOUT_KINDS = ("sparse", "dense", "wall", "box", "scattered")
LAYOUT_CODE = {kind: index for index, kind in enumerate(LAYOUT_KINDS)}

SPLIT_CODE = {
    "train": 0,
    "validation": 1,
    "calibration": 2,
    "test": 3,
    "ood": 4,
}
_SPLIT_ALIASES = {"val": "validation", "valid": "validation", "cal": "calibration"}
_SPLIT_SALTS = {
    "train": 0x13A5_91C7,
    "validation": 0x2F71_B03D,
    "calibration": 0x43C9_DA61,
    "test": 0x5E27_84B9,
    "ood": 0x79B3_1F45,
}
_DIRECTIONS: Tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class Raw5Scenario:
    """A physical scene before choosing a causal message view."""

    scenario_id: int
    split: str
    size: int
    positions: Tuple[Cell, ...]
    proposals: Tuple[Cell, ...]
    active: Tuple[bool, ...]
    obstacles: frozenset[Cell]
    case_kind: str
    layout_kind: str
    focus_ids: Tuple[int, ...]
    mover_ids: Tuple[int, ...]
    any_collision: Tuple[int, ...]
    agent_collision: Tuple[int, ...]
    obstacle_collision: Tuple[int, ...]
    events: Tuple[Dict[str, object], ...]

    def agents(self) -> Tuple[DiscreteAgent, ...]:
        return tuple(
            DiscreteAgent(
                agent_id=index,
                cell=cell,
                goal=cell,
                active=self.active[index],
            )
            for index, cell in enumerate(self.positions)
        )

    def proposal_map(self) -> Dict[int, Cell]:
        return {index: cell for index, cell in enumerate(self.proposals)}


def _canonical_split(split: str) -> str:
    result = _SPLIT_ALIASES.get(split.lower(), split.lower())
    if result not in SPLIT_CODE:
        raise ValueError(f"Unknown split {split!r}; choose from {tuple(SPLIT_CODE)}")
    return result


def _scenario_seed(seed: int, split: str, index: int, attempt: int) -> int:
    payload = (
        f"{DATASET_SCHEMA_VERSION}|{seed}|{_SPLIT_SALTS[split]}|{index}|{attempt}"
    ).encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _in_bounds(cell: Cell, size: int) -> bool:
    return 0 <= cell[0] < size and 0 <= cell[1] < size


def _add(left: Cell, right: Cell) -> Cell:
    return left[0] + right[0], left[1] + right[1]


def _sample_cells(
    rng: random.Random,
    size: int,
    count: int,
    forbidden: Iterable[Cell] = (),
) -> list[Cell]:
    excluded = set(forbidden)
    available = [
        (x, y)
        for x in range(size)
        for y in range(size)
        if (x, y) not in excluded
    ]
    if count > len(available):
        raise ValueError("Not enough cells for the requested scene")
    return rng.sample(available, count)


def _fill_positions(
    rng: random.Random,
    size: int,
    forced: Sequence[Cell],
    count: int,
    forbidden: Iterable[Cell] = (),
) -> list[Cell]:
    if len(set(forced)) != len(forced):
        raise ValueError("Forced agent positions must be unique")
    extras = _sample_cells(
        rng,
        size,
        count - len(forced),
        forbidden=(*forbidden, *forced),
    )
    return [*forced, *extras]


def _random_action(rng: random.Random, cell: Cell, size: int) -> Cell:
    return rng.choice((cell, *cardinal_neighbors(cell, size)))


def _agent_causes(
    positions: Sequence[Cell],
    proposals: Sequence[Cell],
    active: Sequence[bool],
) -> list[bool]:
    """Small generation-time oracle used only to reject unintended safe cases."""

    result = [False] * len(positions)
    destinations: Dict[Cell, list[int]] = {}
    for agent_id, target in enumerate(proposals):
        destinations.setdefault(target, []).append(agent_id)
    for ids in destinations.values():
        if len(ids) > 1:
            for agent_id in ids:
                if active[agent_id]:
                    result[agent_id] = True
    for left in range(len(positions)):
        for right in range(left + 1, len(positions)):
            if (
                positions[left] != positions[right]
                and proposals[left] == positions[right]
                and proposals[right] == positions[left]
            ):
                if active[left]:
                    result[left] = True
                if active[right]:
                    result[right] = True
    return result


def _safe_random_proposals(
    rng: random.Random,
    positions: Sequence[Cell],
    active: Sequence[bool],
    size: int,
) -> list[Cell]:
    for _ in range(300):
        proposals = [
            _random_action(rng, cell, size) if active[index] else cell
            for index, cell in enumerate(positions)
        ]
        if not any(_agent_causes(positions, proposals, active)):
            return proposals
    return list(positions)


def _layout_obstacles(
    rng: random.Random,
    size: int,
    kind: str,
    forbidden: Iterable[Cell],
) -> set[Cell]:
    """Generate varied distractor geometry without reusing named demo maps."""

    excluded = set(forbidden)
    result: set[Cell] = set()

    if kind == "wall":
        for _ in range(rng.randint(1, 3)):
            vertical = rng.random() < 0.5
            fixed = rng.randrange(1, size - 1)
            gap_count = rng.randint(1, min(3, size - 2))
            gaps = set(rng.sample(range(1, size - 1), gap_count))
            for varying in range(size):
                if varying in gaps:
                    continue
                cell = (fixed, varying) if vertical else (varying, fixed)
                if cell not in excluded:
                    result.add(cell)

    elif kind == "box":
        boxes = 1 if size < 14 else rng.randint(1, 2)
        for _ in range(boxes):
            left = rng.randrange(1, max(2, size - 5))
            bottom = rng.randrange(1, max(2, size - 5))
            right = rng.randrange(left + 2, min(size - 1, left + max(3, size // 2)))
            top = rng.randrange(bottom + 2, min(size - 1, bottom + max(3, size // 2)))
            perimeter = (
                {(x, bottom) for x in range(left, right + 1)}
                | {(x, top) for x in range(left, right + 1)}
                | {(left, y) for y in range(bottom, top + 1)}
                | {(right, y) for y in range(bottom, top + 1)}
            )
            result.update(perimeter - excluded)

    else:
        if kind == "sparse":
            low, high = 1, max(2, size)
        elif kind == "scattered":
            low = max(2, int(size * size * 0.04))
            high = max(low, int(size * size * 0.12))
        elif kind == "dense":
            low = max(size, int(size * size * 0.15))
            high = max(low, int(size * size * 0.30))
        else:
            raise ValueError(f"Unknown obstacle layout: {kind}")
        target_count = rng.randint(low, min(high, size * size - len(excluded)))
        result.update(_sample_cells(rng, size, target_count, excluded))

    # Keep graph size practical while still presenting many distractor senders.
    cap = min(160, max(1, int(size * size * 0.35)))
    if len(result) > cap:
        result = set(rng.sample(sorted(result), cap))
    return result


def _adjacent_pair(rng: random.Random, size: int, *, interior: bool = False) -> Tuple[Cell, Cell]:
    margin = 2 if interior and size >= 7 else 0
    for _ in range(200):
        first = (
            rng.randrange(margin, size - margin),
            rng.randrange(margin, size - margin),
        )
        direction = rng.choice(_DIRECTIONS)
        second = _add(first, direction)
        if _in_bounds(second, size):
            return first, second
    raise RuntimeError("Unable to sample adjacent cells")


def _target_with_neighbors(
    rng: random.Random,
    size: int,
    count: int,
) -> Tuple[Cell, list[Cell]]:
    target = (rng.randrange(1, size - 1), rng.randrange(1, size - 1))
    neighbors = list(cardinal_neighbors(target, size))
    return target, rng.sample(neighbors, count)


def _offset(cell: Cell, direction: Cell, distance: int) -> Cell:
    return (
        cell[0] + direction[0] * distance,
        cell[1] + direction[1] * distance,
    )


def _structured_bottleneck(
    rng: random.Random,
    size: int,
    *,
    back_clearance: int = 6,
    forward_clearance: int = 2,
) -> Tuple[Cell, Cell, set[Cell]]:
    """Return a one-cell wall opening and a cardinal travel direction.

    The D* controller begins with an obstacle-blind grid.  These local scenes
    deliberately put queues and retry actions next to a structured wall while
    retaining raw node features only.  The opening, the cells behind it, and
    the cells immediately after it are guaranteed to be in bounds.
    """

    for _ in range(500):
        direction = rng.choice(_DIRECTIONS)
        choke = (rng.randrange(size), rng.randrange(size))
        required = [
            _offset(choke, direction, -back_clearance),
            _offset(choke, direction, forward_clearance),
        ]
        if not all(_in_bounds(cell, size) for cell in required):
            continue
        if direction[0]:
            wall = {(choke[0], y) for y in range(size)}
        else:
            wall = {(x, choke[1]) for x in range(size)}
        wall.remove(choke)
        return choke, direction, wall
    raise RuntimeError("Unable to place a structured bottleneck")


def _base_size(rng: random.Random, split: str) -> int:
    if split == "ood":
        # Hold out the smallest/largest supported grids from model selection.
        return rng.choice(OOD_SIZES)
    return rng.choice(IN_DISTRIBUTION_SIZES)


def _build_case(
    rng: random.Random,
    *,
    scenario_id: int,
    split: str,
    case_kind: str,
    layout_kind: str,
) -> Raw5Scenario:
    size = _base_size(rng, split)
    requested_count = rng.randint(1, 12)
    case_repeat = scenario_id // len(CASE_KINDS)
    forced_obstacles: set[Cell] = set()
    protected_targets: set[Cell] = set()
    focus_ids: Tuple[int, ...] = ()

    if case_kind == "safe_random":
        count = requested_count
        positions = _sample_cells(rng, size, count)
        active = [True] * count
        proposals = _safe_random_proposals(rng, positions, active, size)
        protected_targets.update(proposals)

    elif case_kind == "safe_wait":
        count = requested_count
        positions = _sample_cells(rng, size, count)
        active = [True] * count
        proposals = list(positions)
        protected_targets.update(proposals)

    elif case_kind == "adjacent_safe":
        count = max(2, requested_count)
        first, second = _adjacent_pair(rng, size)
        positions = _fill_positions(rng, size, (first, second), count)
        active = [True] * count
        proposals = list(positions)
        protected_targets.update(proposals)
        focus_ids = (0, 1)

    elif case_kind == "parallel_safe":
        count = max(2, requested_count)
        for _ in range(200):
            first, second = _adjacent_pair(rng, size, interior=True)
            axis = (second[0] - first[0], second[1] - first[1])
            directions = ((0, 1), (0, -1)) if axis[0] else ((1, 0), (-1, 0))
            move = rng.choice(directions)
            targets = (_add(first, move), _add(second, move))
            if all(_in_bounds(cell, size) for cell in targets):
                break
        else:
            raise RuntimeError("Unable to build parallel-safe case")
        positions = _fill_positions(
            rng, size, (first, second), count, forbidden=targets
        )
        active = [True] * count
        proposals = [targets[0], targets[1], *positions[2:]]
        protected_targets.update(proposals)
        focus_ids = (0, 1)

    elif case_kind == "following_safe":
        count = max(2, requested_count)
        chain_length = min(count, rng.randint(2, min(6, size - 1)))
        direction = rng.choice(_DIRECTIONS)
        for _ in range(300):
            start = (rng.randrange(size), rng.randrange(size))
            chain = [
                (start[0] + direction[0] * offset, start[1] + direction[1] * offset)
                for offset in range(chain_length)
            ]
            terminal = _add(chain[-1], direction)
            if all(_in_bounds(cell, size) for cell in (*chain, terminal)):
                break
        else:
            raise RuntimeError("Unable to build following-safe case")
        positions = _fill_positions(
            rng, size, chain, count, forbidden=(terminal,)
        )
        active = [True] * count
        proposals = [*chain[1:], terminal, *positions[chain_length:]]
        protected_targets.update(proposals)
        focus_ids = tuple(range(chain_length))

    elif case_kind == "cyclic_rotation_4_safe":
        # A simultaneous four-cycle is legal even though every mover enters
        # another agent's current cell.  This is a high-value hard negative:
        # pairwise proximity alone must not be treated as a collision.
        count = max(4, requested_count)
        lower_left = (
            rng.randrange(0, size - 1),
            rng.randrange(0, size - 1),
        )
        x, y = lower_left
        cycle = (
            (x, y),
            (x + 1, y),
            (x + 1, y + 1),
            (x, y + 1),
        )
        positions = _fill_positions(rng, size, cycle, count)
        active = [True] * count
        proposals = [
            cycle[1],
            cycle[2],
            cycle[3],
            cycle[0],
            *positions[4:],
        ]
        protected_targets.update(proposals)
        focus_ids = (0, 1, 2, 3)

    elif case_kind == "near_obstacle_safe":
        count = requested_count
        mover, obstacle = _adjacent_pair(rng, size, interior=True)
        positions = _fill_positions(rng, size, (mover,), count, forbidden=(obstacle,))
        active = [True] * count
        safe_choices = [
            mover,
            *(
                neighbor
                for neighbor in cardinal_neighbors(mover, size)
                if neighbor != obstacle and neighbor not in positions[1:]
            ),
        ]
        proposals = [rng.choice(safe_choices), *positions[1:]]
        forced_obstacles.add(obstacle)
        protected_targets.update(proposals)
        focus_ids = (0,)

    elif case_kind == "obstacle_entry":
        count = requested_count
        target = (rng.randrange(1, size - 1), rng.randrange(1, size - 1))
        source = rng.choice(list(cardinal_neighbors(target, size)))
        positions = _fill_positions(rng, size, (source,), count, forbidden=(target,))
        active = [True] * count
        proposals = [target, *positions[1:]]
        forced_obstacles.add(target)
        protected_targets.update(proposals[1:])
        focus_ids = (0,)

    elif case_kind in {"same_target_2", "same_target_3"}:
        participants = 2 if case_kind.endswith("_2") else 3
        count = max(participants, requested_count)
        target, sources = _target_with_neighbors(rng, size, participants)
        positions = _fill_positions(rng, size, sources, count, forbidden=(target,))
        active = [True] * count
        proposals = [target] * participants + positions[participants:]
        protected_targets.update(proposals)
        focus_ids = tuple(range(participants))

    elif case_kind == "same_target_merge_4_6":
        # A four-connected grid has at most five distinct legal one-step
        # claimants for one cell: four neighbors plus a stationary occupant.
        # We therefore vary four/five actual claimants in scenes containing
        # four through six agents rather than inventing a non-cardinal move.
        merge_variants = (
            (4, 4),
            (4, 4),
            (4, 5),
            (5, 5),
            (4, 6),
            (5, 6),
        )
        participant_count, count = merge_variants[
            case_repeat % len(merge_variants)
        ]
        target, neighbors = _target_with_neighbors(rng, size, 4)
        participant_positions = list(neighbors)
        if participant_count == 5:
            participant_positions.append(target)
        rng.shuffle(participant_positions)
        forbidden = () if target in participant_positions else (target,)
        positions = _fill_positions(
            rng,
            size,
            participant_positions,
            count,
            forbidden=forbidden,
        )
        active = [True] * count
        proposals = [
            *([target] * participant_count),
            *positions[participant_count:],
        ]
        protected_targets.update(proposals)
        focus_ids = tuple(range(participant_count))

    elif case_kind == "mixed_obstacle_merge":
        # Multiple movers can simultaneously receive both causes: they claim
        # the same destination and that destination is an obstacle cell.
        participant_count = 2 + case_repeat % 3
        target, sources = _target_with_neighbors(
            rng, size, participant_count
        )
        count = participant_count + (case_repeat // 3) % 4
        positions = _fill_positions(
            rng,
            size,
            sources,
            count,
            forbidden=(target,),
        )
        active = [True] * count
        proposals = [
            *([target] * participant_count),
            *positions[participant_count:],
        ]
        forced_obstacles.add(target)
        protected_targets.update(proposals[participant_count:])
        focus_ids = tuple(range(participant_count))

    elif case_kind == "head_on_swap":
        count = max(2, requested_count)
        first, second = _adjacent_pair(rng, size)
        positions = _fill_positions(rng, size, (first, second), count)
        active = [True] * count
        proposals = [second, first, *positions[2:]]
        protected_targets.update(proposals)
        focus_ids = (0, 1)

    elif case_kind == "stationary_occupancy":
        count = max(2, requested_count)
        mover, occupant = _adjacent_pair(rng, size)
        positions = _fill_positions(rng, size, (mover, occupant), count)
        active = [True] * count
        # Alternate an active waiter and a passive physical occupant.  The
        # former exercises deterministic priority; the latter protects uses
        # where a non-controlling entity remains in the sensed scene.
        if case_repeat % 2 == 0:
            active[1] = False
        proposals = [occupant, occupant, *positions[2:]]
        protected_targets.update(proposals)
        focus_ids = (0,)

    elif case_kind == "mixed_simultaneous":
        count = max(5, requested_count)
        obstacle_target, obstacle_sources = _target_with_neighbors(rng, size, 1)
        obstacle_source = obstacle_sources[0]
        used = {obstacle_target, obstacle_source}
        for _ in range(300):
            shared_target, shared_sources = _target_with_neighbors(rng, size, 2)
            swap_left, swap_right = _adjacent_pair(rng, size)
            component_cells = {
                shared_target,
                *shared_sources,
                swap_left,
                swap_right,
            }
            if not used & component_cells and len(component_cells) == 5:
                break
        else:
            raise RuntimeError("Unable to separate mixed collision components")
        forced = [
            obstacle_source,
            shared_sources[0],
            shared_sources[1],
            swap_left,
            swap_right,
        ]
        forbidden = (obstacle_target, shared_target)
        positions = _fill_positions(rng, size, forced, count, forbidden=forbidden)
        active = [True] * count
        proposals = [
            obstacle_target,
            shared_target,
            shared_target,
            swap_right,
            swap_left,
            *positions[5:],
        ]
        forced_obstacles.add(obstacle_target)
        protected_targets.update(proposals[1:])
        focus_ids = (0, 1, 2, 3, 4)

    elif case_kind == "crowded_random":
        count = rng.randint(min(6, size), min(12, size * size // 4))
        positions = _sample_cells(rng, size, count)
        active = [True] * count
        proposals = [_random_action(rng, cell, size) for cell in positions]
        # Half the scenes contain an explicit conflict so crowd cases are not
        # overwhelmingly easy negatives.
        if case_repeat % 2 == 0 and count >= 2:
            target, sources = _target_with_neighbors(rng, size, 2)
            if target not in positions and not set(sources) & set(positions[2:]):
                positions[0:2] = sources
                proposals[0:2] = [target, target]
                focus_ids = (0, 1)

    elif case_kind == "boundary_corridor":
        corridor_x = rng.randrange(1, size - 1)
        corridor = [(corridor_x, y) for y in range(size)]
        count = min(max(2, requested_count), size)
        positions = rng.sample(corridor, count)
        positions.sort(key=lambda cell: cell[1])
        active = [True] * count
        proposals = _safe_random_proposals(rng, positions, active, size)
        corridor_walls = {
            (x, y)
            for x in (corridor_x - 1, corridor_x + 1)
            for y in range(size)
            if 0 <= x < size
        }
        forced_obstacles.update(corridor_walls)
        if scenario_id % 3 == 0:
            wall_neighbors = [
                cell
                for cell in cardinal_neighbors(positions[0], size)
                if cell in corridor_walls
            ]
            if wall_neighbors:
                proposals[0] = rng.choice(wall_neighbors)
                focus_ids = (0,)
        elif scenario_id % 3 == 1 and count >= 2:
            target = positions[1]
            proposals[0] = target
            proposals[1] = target
            focus_ids = (0, 1)
        protected_targets.update(
            target for target in proposals if target not in forced_obstacles
        )

    elif case_kind in {
        "bottleneck_queue_advance_safe",
        "bottleneck_queue_wait_safe",
        "bottleneck_vacate_safe",
        "bottleneck_retry_agent_conflict",
    }:
        count = 4 + case_repeat % 3
        two_sided_retry = (
            case_kind == "bottleneck_retry_agent_conflict"
            and case_repeat % 2 == 1
        )
        if case_kind in {
            "bottleneck_queue_advance_safe",
            "bottleneck_queue_wait_safe",
        }:
            back_clearance = count
            forward_clearance = 0
        elif case_kind == "bottleneck_vacate_safe":
            back_clearance = count - 1
            forward_clearance = 1
        elif two_sided_retry:
            back_clearance = count - 2
            forward_clearance = 1
        else:
            back_clearance = count - 1
            forward_clearance = 0
        choke, direction, bottleneck_wall = _structured_bottleneck(
            rng,
            size,
            back_clearance=back_clearance,
            forward_clearance=forward_clearance,
        )
        forced_obstacles.update(bottleneck_wall)
        active = [True] * count

        if case_kind == "bottleneck_queue_advance_safe":
            # A compact queue advances through the newly available opening.
            offsets = [-(index + 1) for index in range(count)]
            positions = [
                _offset(choke, direction, distance)
                for distance in offsets
            ]
            proposals = [
                _offset(choke, direction, distance + 1)
                for distance in offsets
            ]
            focus_ids = tuple(range(count))

        elif case_kind == "bottleneck_queue_wait_safe":
            # All agents retain their distinct cells for one repair round.
            offsets = [-(index + 1) for index in range(count)]
            positions = [
                _offset(choke, direction, distance)
                for distance in offsets
            ]
            proposals = list(positions)
            focus_ids = tuple(range(count))

        elif case_kind == "bottleneck_vacate_safe":
            # The choke occupant vacates while the queue follows it.  Like the
            # four-cycle, entering currently occupied cells is safe here.
            offsets = [-index for index in range(count)]
            positions = [
                _offset(choke, direction, distance)
                for distance in offsets
            ]
            proposals = [
                _offset(choke, direction, distance + 1)
                for distance in offsets
            ]
            focus_ids = tuple(range(count))

        else:
            # The choke remains occupied while one or two adjacent agents
            # retry it.  A private one-tick D* edge block can produce this
            # configuration repeatedly until the occupant moves.
            two_sided = two_sided_retry
            offsets = [0, -1]
            if two_sided:
                offsets.append(1)
            next_back = -2
            while len(offsets) < count:
                offsets.append(next_back)
                next_back -= 1
            positions = [
                _offset(choke, direction, distance)
                for distance in offsets
            ]
            participant_count = 3 if two_sided else 2
            proposals = [
                *([choke] * participant_count),
                *positions[participant_count:],
            ]
            focus_ids = tuple(range(participant_count))

        protected_targets.update(proposals)

    else:
        raise ValueError(f"Unknown case kind: {case_kind}")

    forbidden_for_layout = {*positions, *protected_targets}
    obstacles = _layout_obstacles(
        rng, size, layout_kind, forbidden_for_layout
    )
    obstacles.update(forced_obstacles)
    obstacles.difference_update(positions)

    agents = tuple(
        DiscreteAgent(
            agent_id=index,
            cell=cell,
            goal=cell,
            active=active[index],
        )
        for index, cell in enumerate(positions)
    )
    proposal_map = {
        index: cell for index, cell in enumerate(proposals)
    }
    causes = exact_discrete_cause_labels(
        agents,
        proposal_map,
        frozenset(obstacles),
    )
    scenario = Raw5Scenario(
        scenario_id=scenario_id,
        split=split,
        size=size,
        positions=tuple(positions),
        proposals=tuple(proposals),
        active=tuple(active),
        obstacles=frozenset(obstacles),
        case_kind=case_kind,
        layout_kind=layout_kind,
        focus_ids=focus_ids,
        mover_ids=causes.mover_ids,
        any_collision=tuple(int(value) for value in causes.any_collision),
        agent_collision=tuple(int(value) for value in causes.agent_collision),
        obstacle_collision=tuple(
            int(value) for value in causes.obstacle_collision
        ),
        events=causes.events,
    )
    _validate_scenario(scenario)
    return scenario


def _validate_scenario(scenario: Raw5Scenario) -> None:
    count = len(scenario.positions)
    if not 1 <= count <= 12:
        raise ValueError(f"Scenario has {count} agents; expected 1..12")
    if not (
        len(scenario.proposals) == count
        and len(scenario.active) == count
    ):
        raise ValueError("Position/proposal/activity lengths differ")
    if not any(scenario.active):
        raise ValueError("At least one agent must be active")
    active_count = sum(scenario.active)
    if len(scenario.mover_ids) != active_count or any(
        len(values) != active_count
        for values in (
            scenario.any_collision,
            scenario.agent_collision,
            scenario.obstacle_collision,
        )
    ):
        raise ValueError("Stored cause-label lengths disagree with active agents")
    for any_value, agent_value, obstacle_value in zip(
        scenario.any_collision,
        scenario.agent_collision,
        scenario.obstacle_collision,
    ):
        if any_value != int(bool(agent_value or obstacle_value)):
            raise ValueError("any_collision must be the union of cause labels")
    if len(set(scenario.positions)) != count:
        raise ValueError("Agents cannot share a current cell")
    if set(scenario.positions) & set(scenario.obstacles):
        raise ValueError("An obstacle overlaps a current agent")
    if len(set(scenario.focus_ids)) != len(scenario.focus_ids):
        raise ValueError("focus_ids must be unique")
    if any(
        agent_id < 0
        or agent_id >= count
        or not scenario.active[agent_id]
        for agent_id in scenario.focus_ids
    ):
        raise ValueError("Every focus ID must name an active agent")
    for current, future in zip(scenario.positions, scenario.proposals):
        if not (_in_bounds(current, scenario.size) and _in_bounds(future, scenario.size)):
            raise ValueError("An agent cell is outside the grid")
        distance = abs(current[0] - future[0]) + abs(current[1] - future[1])
        if distance not in (0, 1):
            raise ValueError("Discrete proposals must be wait/cardinal actions")
    for obstacle in scenario.obstacles:
        if not _in_bounds(obstacle, scenario.size):
            raise ValueError("An obstacle cell is outside the grid")

    # Recompute from the immutable scene representation.  This catches drift
    # between a hand-built case and the exact supervision saved on it.
    exact = exact_discrete_cause_labels(
        scenario.agents(),
        scenario.proposal_map(),
        scenario.obstacles,
    )
    expected_arrays = (
        tuple(int(value) for value in exact.any_collision),
        tuple(int(value) for value in exact.agent_collision),
        tuple(int(value) for value in exact.obstacle_collision),
    )
    stored_arrays = (
        scenario.any_collision,
        scenario.agent_collision,
        scenario.obstacle_collision,
    )
    if exact.mover_ids != scenario.mover_ids or expected_arrays != stored_arrays:
        raise ValueError("Stored labels disagree with the exact collision oracle")

    label_by_id = {
        mover_id: (
            scenario.any_collision[offset],
            scenario.agent_collision[offset],
            scenario.obstacle_collision[offset],
        )
        for offset, mover_id in enumerate(scenario.mover_ids)
    }
    focus_labels = [label_by_id[agent_id] for agent_id in scenario.focus_ids]

    guaranteed_safe_cases = {
        "cyclic_rotation_4_safe",
        "bottleneck_queue_advance_safe",
        "bottleneck_queue_wait_safe",
        "bottleneck_vacate_safe",
    }
    if scenario.case_kind in guaranteed_safe_cases and any(
        any_label for any_label, _, _ in focus_labels
    ):
        raise ValueError(
            f"{scenario.case_kind} must remain an exact hard-negative case"
        )

    if scenario.case_kind == "cyclic_rotation_4_safe":
        if len(scenario.focus_ids) != 4:
            raise ValueError("A cyclic rotation must contain four focus movers")

    if scenario.case_kind == "same_target_merge_4_6":
        if not 4 <= count <= 6 or not 4 <= len(scenario.focus_ids) <= 5:
            raise ValueError("Large merge scenes require 4..6 agents")
        if any(
            agent_label != 1 or obstacle_label != 0
            for _, agent_label, obstacle_label in focus_labels
        ):
            raise ValueError("Every large-merge claimant must have agent cause")

    if scenario.case_kind == "mixed_obstacle_merge":
        if not 2 <= len(scenario.focus_ids) <= 4 or any(
            (any_label, agent_label, obstacle_label) != (1, 1, 1)
            for any_label, agent_label, obstacle_label in focus_labels
        ):
            raise ValueError(
                "Every obstacle-merge claimant must have both collision causes"
            )

    if scenario.case_kind == "bottleneck_retry_agent_conflict" and any(
        (any_label, agent_label, obstacle_label) != (1, 1, 0)
        for any_label, agent_label, obstacle_label in focus_labels
    ):
        raise ValueError(
            "Every retry claimant must have an agent-only collision cause"
        )


def generate_scenario(
    index: int,
    *,
    seed: int,
    split: str,
    case_kinds: Sequence[str] = CASE_KINDS,
) -> Raw5Scenario:
    """Generate one scene deterministically without consulting global RNG state."""

    if index < 0:
        raise ValueError("index must be non-negative")
    split = _canonical_split(split)
    if not case_kinds:
        raise ValueError("case_kinds cannot be empty")
    unknown = set(case_kinds) - set(CASE_KINDS)
    if unknown:
        raise ValueError(f"Unknown cases: {sorted(unknown)}")
    case_kind = case_kinds[index % len(case_kinds)]
    layout_kind = LAYOUT_KINDS[
        (index // len(case_kinds)) % len(LAYOUT_KINDS)
    ]
    for attempt in range(100):
        rng = random.Random(_scenario_seed(seed, split, index, attempt))
        try:
            return _build_case(
                rng,
                scenario_id=index,
                split=split,
                case_kind=case_kind,
                layout_kind=layout_kind,
            )
        except (RuntimeError, ValueError):
            continue
    raise RuntimeError(
        f"Unable to generate split={split} index={index} case={case_kind}"
    )


def scenario_fingerprint(scenario: Raw5Scenario) -> str:
    """Canonical identity used by split-integrity tests and manifests."""

    payload = repr(
        (
            scenario.size,
            scenario.positions,
            scenario.proposals,
            scenario.active,
            tuple(sorted(scenario.obstacles)),
        )
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_scenario_graph(
    scenario: Raw5Scenario,
    message_mode: str,
) -> Data:
    """Render a scenario with labels matching exactly the available senders."""

    if message_mode not in MODE_CODE:
        raise ValueError(f"Unknown message mode: {message_mode}")
    agents = scenario.agents()
    proposals = scenario.proposal_map()
    labels_by_mode = {
        "full": scenario.any_collision,
        "agents_only": scenario.agent_collision,
        "obstacles_only": scenario.obstacle_collision,
    }
    labels = np.asarray(labels_by_mode[message_mode], dtype=np.float32)
    graph, mover_ids, _ = build_raw5_graph(
        agents,
        proposals,
        scenario.obstacles,
        scenario.size,
        labels=labels,
        message_mode=message_mode,
    )
    mover_count = len(mover_ids)
    if mover_count != len(labels):
        raise ValueError(
            f"Graph mover count {mover_count} != oracle labels {len(labels)}"
        )
    expected_ids = [
        agent.agent_id
        for agent in sorted(agents, key=lambda item: item.agent_id)
        if agent.active
    ]
    if list(mover_ids) != expected_ids:
        raise ValueError("Graph mover ordering disagrees with collision oracle")

    node_count = int(graph.num_nodes)
    graph.case_code = torch.full(
        (node_count,), CASE_CODE[scenario.case_kind], dtype=torch.long
    )
    graph.mode_code = torch.full(
        (node_count,), MODE_CODE[message_mode], dtype=torch.long
    )
    graph.layout_code = torch.full(
        (node_count,), LAYOUT_CODE[scenario.layout_kind], dtype=torch.long
    )
    graph.split_code = torch.full(
        (node_count,), SPLIT_CODE[scenario.split], dtype=torch.long
    )
    graph.scenario_index = torch.full(
        (node_count,), scenario.scenario_id, dtype=torch.long
    )
    graph.focus_mask = torch.zeros(node_count, dtype=torch.bool)
    focus_set = set(scenario.focus_ids)
    for mover_offset, mover_id in enumerate(mover_ids):
        graph.focus_mask[mover_offset] = mover_id in focus_set

    def padded(values: np.ndarray) -> torch.Tensor:
        result = torch.full((node_count,), -1.0, dtype=torch.float32)
        result[:mover_count] = torch.as_tensor(values, dtype=torch.float32)
        return result

    graph.any_collision = padded(np.asarray(scenario.any_collision))
    graph.agent_collision = padded(np.asarray(scenario.agent_collision))
    graph.obstacle_collision = padded(np.asarray(scenario.obstacle_collision))
    graph.event_count = torch.tensor([len(scenario.events)], dtype=torch.long)
    return graph


def generate_graph_views(
    scenario: Raw5Scenario,
    modes: Sequence[str] = MESSAGE_MODES,
) -> Dict[str, Data]:
    return {mode: build_scenario_graph(scenario, mode) for mode in modes}


class ProceduralRaw5Dataset(Dataset[Data]):
    """On-demand graph views with exact case and message-mode balance."""

    def __init__(
        self,
        scenario_count: int,
        *,
        seed: int,
        split: str,
        modes: Sequence[str] = MESSAGE_MODES,
        case_kinds: Sequence[str] = CASE_KINDS,
    ) -> None:
        if scenario_count < 1:
            raise ValueError("scenario_count must be positive")
        if not modes:
            raise ValueError("modes cannot be empty")
        unknown_modes = set(modes) - set(MESSAGE_MODES)
        if unknown_modes:
            raise ValueError(f"Unknown message modes: {sorted(unknown_modes)}")
        self.scenario_count = int(scenario_count)
        self.seed = int(seed)
        self.split = _canonical_split(split)
        self.modes = tuple(modes)
        self.case_kinds = tuple(case_kinds)

    def __len__(self) -> int:
        return self.scenario_count * len(self.modes)

    def __getitem__(self, index: int) -> Data:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        scenario_index, mode_offset = divmod(index, len(self.modes))
        scenario = generate_scenario(
            scenario_index,
            seed=self.seed,
            split=self.split,
            case_kinds=self.case_kinds,
        )
        return build_scenario_graph(scenario, self.modes[mode_offset])

    @property
    def counts(self) -> Dict[str, Dict[str, int]]:
        case_counts = Counter(
            self.case_kinds[index % len(self.case_kinds)]
            for index in range(self.scenario_count)
        )
        return {
            "cases": dict(case_counts),
            "modes": {
                mode: self.scenario_count for mode in self.modes
            },
        }

    def iter_scenarios(self) -> Iterator[Raw5Scenario]:
        for index in range(self.scenario_count):
            yield generate_scenario(
                index,
                seed=self.seed,
                split=self.split,
                case_kinds=self.case_kinds,
            )


def generate_dataset(
    scenario_count: int,
    seed: int,
    split: str,
    *,
    modes: Sequence[str] = MESSAGE_MODES,
    case_kinds: Sequence[str] = CASE_KINDS,
) -> ProceduralRaw5Dataset:
    """Compatibility factory used by training, tuning, and evaluation CLIs."""

    return ProceduralRaw5Dataset(
        scenario_count,
        seed=seed,
        split=split,
        modes=modes,
        case_kinds=case_kinds,
    )


__all__ = [
    "CASE_CODE",
    "CASE_KINDS",
    "DATASET_SCHEMA_VERSION",
    "IN_DISTRIBUTION_SIZES",
    "LAYOUT_CODE",
    "LAYOUT_KINDS",
    "MESSAGE_MODES",
    "MODE_CODE",
    "OOD_SIZES",
    "ProceduralRaw5Dataset",
    "Raw5Scenario",
    "SPLIT_CODE",
    "build_scenario_graph",
    "generate_dataset",
    "generate_graph_views",
    "generate_scenario",
    "scenario_fingerprint",
]
