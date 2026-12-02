"""Deterministic GIF rendering for saved discrete raw-five traces.

The renderer is intentionally downstream-only: it imports no model, checker,
planner, or simulation code and makes no control decisions.  It draws exactly
what a validated JSON trace records.  Exact geometry appears only as a red
post-commit audit overlay.

Coordinates preserve the dataset convention ``cell=(PNG column, PNG row)``;
x grows rightward and y grows downward, so raster obstacles are not
transposed or vertically flipped.
"""

from __future__ import annotations

import json
import gzip
import math
import os
import tempfile
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont


TRACE_SCHEMA_VERSION = "obstacle_blind_true_world_actionspace_gat_v3"

AGENT_COLORS = (
    (37, 99, 235),
    (234, 88, 12),
    (22, 163, 74),
    (124, 58, 237),
    (8, 145, 178),
    (219, 39, 119),
    (202, 138, 4),
    (71, 85, 105),
)
BACKGROUND = (248, 250, 252)
PANEL_BACKGROUND = (241, 245, 249)
FREE_CELL = (255, 255, 255)
GRID_LINE = (220, 226, 234)
OBSTACLE = (51, 65, 85)
OBSTACLE_EDGE = (30, 41, 59)
TEXT = (15, 23, 42)
MUTED = (100, 116, 139)
RAW = (148, 163, 184)
GAT_ORANGE = (245, 128, 24)
PRIORITY_PURPLE = (168, 85, 247)
GOAL_GREEN = (34, 197, 94)
AUDIT_RED = (220, 38, 38)

TraceInput = Mapping[str, object] | Path | str
Point = tuple[float, float]


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array")
    return value


def _require_keys(
    value: Mapping[str, object],
    keys: Iterable[str],
    name: str,
) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        suffix = "s" if len(missing) != 1 else ""
        raise ValueError(
            f"{name} is missing required field{suffix}: {', '.join(missing)}"
        )


def _size(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or int(value) != value
        or int(value) < 1
    ):
        raise ValueError("scenario.size must be a positive integer")
    return int(value)


def _cell(value: object, *, name: str, size: int) -> Point:
    coordinates = _sequence(value, name)
    if len(coordinates) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    result: list[float] = []
    for coordinate in coordinates:
        if (
            isinstance(coordinate, bool)
            or not isinstance(coordinate, (int, float))
            or not math.isfinite(float(coordinate))
            or not float(coordinate).is_integer()
        ):
            raise ValueError(f"{name} coordinates must be finite integers")
        result.append(float(coordinate))
    if any(coordinate < 0 or coordinate >= size for coordinate in result):
        raise ValueError(f"{name} is outside the {size}x{size} world")
    return result[0], result[1]


def _positions(
    value: object,
    *,
    name: str,
    size: int,
) -> dict[int, Point]:
    payload = _mapping(value, name)
    result: dict[int, Point] = {}
    for raw_agent_id, raw_cell in payload.items():
        try:
            agent_id = int(raw_agent_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} contains a non-integer agent ID") from error
        if agent_id < 0 or str(agent_id) != str(raw_agent_id):
            raise ValueError(f"{name} contains an invalid agent ID")
        if agent_id in result:
            raise ValueError(f"{name} contains a duplicate agent ID")
        result[agent_id] = _cell(
            raw_cell,
            name=f"{name}[{agent_id}]",
            size=size,
        )
    return result


def _load_trace(trace_or_path: TraceInput) -> dict[str, object]:
    if isinstance(trace_or_path, Mapping):
        return dict(trace_or_path)
    path = Path(trace_or_path)
    opener = gzip.open if path.suffix == ".gz" else path.open
    with opener(path, "rt", encoding="utf-8") if path.suffix == ".gz" else opener(
        "r",
        encoding="utf-8",
    ) as stream:
        value = json.load(stream)
    if not isinstance(value, Mapping):
        raise ValueError("trace document must contain one JSON object")
    return dict(value)


def validate_trace(trace_or_path: TraceInput) -> dict[str, object]:
    """Return a validated trace, rejecting other or malformed schemas."""

    trace = _load_trace(trace_or_path)
    if trace.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"expected trace schema {TRACE_SCHEMA_VERSION!r}, got "
            f"{trace.get('schema_version')!r}"
        )
    _require_keys(
        trace,
        (
            "scenario",
            "configuration",
            "controller_contract",
            "initial_agents",
            "frames",
            "offline_audit",
            "summary",
        ),
        "trace",
    )
    scenario = _mapping(trace["scenario"], "scenario")
    _require_keys(
        scenario,
        (
            "name",
            "size",
            "goal_mode",
            "starts",
            "goals",
            "obstacle_cells",
        ),
        "scenario",
    )
    size = _size(scenario["size"])
    configuration = _mapping(trace["configuration"], "configuration")
    _require_keys(
        configuration,
        (
            "controller_policy",
            "initial_obstacle_cells_supplied_to_controller",
            "obstacle_sender_scope",
            "obstacle_sender_policy_version",
        ),
        "configuration",
    )
    if configuration["initial_obstacle_cells_supplied_to_controller"] != []:
        raise ValueError("obstacle-blind D* must begin with no obstacle cells")
    if configuration["obstacle_sender_scope"] != "action_space":
        raise ValueError("blind trace must use action-space obstacle senders")
    controller = _mapping(
        trace["controller_contract"],
        "controller_contract",
    )
    if controller.get("known_map") is not False:
        raise ValueError("trace controller must declare known_map=false")
    if scenario["goal_mode"] not in ("common", "multiple", "distinct"):
        raise ValueError(
            "scenario.goal_mode must be common, multiple, or legacy distinct"
        )
    obstacle_cells = {
        _cell(
            value,
            name=f"scenario.obstacle_cells[{index}]",
            size=size,
        )
        for index, value in enumerate(
            _sequence(
                scenario["obstacle_cells"],
                "scenario.obstacle_cells",
            )
        )
    }
    for index, value in enumerate(_sequence(scenario["goals"], "scenario.goals")):
        _cell(value, name=f"scenario.goals[{index}]", size=size)

    initial_ids: set[int] = set()
    initial_agents = _sequence(trace["initial_agents"], "initial_agents")
    for index, raw_agent in enumerate(initial_agents):
        agent = _mapping(raw_agent, f"initial_agents[{index}]")
        _require_keys(agent, ("agent_id", "start", "goal"), "initial agent")
        agent_id = agent["agent_id"]
        if isinstance(agent_id, bool) or not isinstance(agent_id, int):
            raise ValueError("initial agent IDs must be integers")
        if agent_id < 0 or agent_id in initial_ids:
            raise ValueError("initial agent IDs must be unique and nonnegative")
        initial_ids.add(agent_id)
        _cell(
            agent["start"],
            name=f"initial_agents[{index}].start",
            size=size,
        )
        _cell(
            agent["goal"],
            name=f"initial_agents[{index}].goal",
            size=size,
        )
    if not initial_ids:
        raise ValueError("trace must contain at least one agent")

    required_frame_keys = (
        "tick",
        "before_positions",
        "active_before",
        "naive_proposals",
        "gat",
        "assessment_rounds",
        "executed_proposals",
        "committed",
        "after_positions",
        "arrivals",
        "priority_interventions",
        "planner_wall_proposals",
        "joint_action_space",
        "gat_obstacle_senders",
        "shared_obstacle_discoveries",
        "shared_known_obstacle_cells_before",
        "shared_known_obstacle_cells",
        "exact_executed_audit",
    )
    previous_tick = -1
    previous_known: set[Point] = set()
    observed_cycle_breaks = 0
    for index, raw_frame in enumerate(_sequence(trace["frames"], "frames")):
        frame = _mapping(raw_frame, f"frames[{index}]")
        _require_keys(frame, required_frame_keys, f"frames[{index}]")
        tick = frame["tick"]
        if isinstance(tick, bool) or not isinstance(tick, int) or tick <= previous_tick:
            raise ValueError("frame ticks must be strictly increasing integers")
        previous_tick = tick
        for field in (
            "before_positions",
            "naive_proposals",
            "executed_proposals",
            "after_positions",
        ):
            positions = _positions(
                frame[field],
                name=f"frames[{index}].{field}",
                size=size,
            )
            if not set(positions) <= initial_ids:
                raise ValueError(f"frames[{index}].{field} has an unknown agent")
        before_positions = _positions(
            frame["before_positions"],
            name=f"frames[{index}].before_positions",
            size=size,
        )
        active_before = {
            int(value)
            for value in _sequence(
                frame["active_before"],
                f"frames[{index}].active_before",
            )
        }
        if not active_before <= initial_ids:
            raise ValueError("active_before contains an unknown agent")
        expected_actions: set[Point] = set()
        for agent_id in active_before:
            if agent_id not in before_positions:
                raise ValueError("active agent is missing a before position")
            x, y = before_positions[agent_id]
            expected_actions.update(
                (x + dx, y + dy)
                for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= x + dx < size and 0 <= y + dy < size
            )
        observed_actions = {
            _cell(
                value,
                name=f"frames[{index}].joint_action_space",
                size=size,
            )
            for value in _sequence(
                frame["joint_action_space"],
                f"frames[{index}].joint_action_space",
            )
        }
        if observed_actions != expected_actions:
            raise ValueError("joint action space differs from active positions")
        observed_senders = {
            _cell(
                value,
                name=f"frames[{index}].gat_obstacle_senders",
                size=size,
            )
            for value in _sequence(
                frame["gat_obstacle_senders"],
                f"frames[{index}].gat_obstacle_senders",
            )
        }
        if observed_senders != obstacle_cells & expected_actions:
            raise ValueError(
                "GAT obstacle senders differ from local true obstacles"
            )
        known_before = {
            _cell(
                value,
                name=f"frames[{index}].shared_known_before",
                size=size,
            )
            for value in _sequence(
                frame["shared_known_obstacle_cells_before"],
                f"frames[{index}].shared_known_obstacle_cells_before",
            )
        }
        known_after = {
            _cell(
                value,
                name=f"frames[{index}].shared_known_after",
                size=size,
            )
            for value in _sequence(
                frame["shared_known_obstacle_cells"],
                f"frames[{index}].shared_known_obstacle_cells",
            )
        }
        if known_before != previous_known or not known_before <= known_after:
            raise ValueError("shared obstacle memory is not monotone")
        discoveries = _sequence(
            frame["shared_obstacle_discoveries"],
            f"frames[{index}].shared_obstacle_discoveries",
        )
        discovered_cells: set[Point] = set()
        for raw_discovery in discoveries:
            discovery = _mapping(raw_discovery, "shared discovery")
            if (
                discovery.get("type") != "gat_obstacle_veto"
                or discovery.get("action")
                != "shared_permanent_block_replan"
            ):
                raise ValueError("invalid shared obstacle discovery record")
            discovered_cells.add(
                _cell(
                    discovery["cell"],
                    name="shared discovery cell",
                    size=size,
                )
            )
        if known_after - known_before != discovered_cells:
            raise ValueError("shared memory delta differs from discoveries")
        previous_known = known_after
        gat = _mapping(frame["gat"], f"frames[{index}].gat")
        _require_keys(gat, ("unsafe_agents", "causes", "passes"), "frame.gat")
        unsafe = _sequence(gat["unsafe_agents"], "frame.gat.unsafe_agents")
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in initial_ids
            for value in unsafe
        ):
            raise ValueError("frame.gat.unsafe_agents contains an unknown agent")
        assessment_rounds = _sequence(
            frame["assessment_rounds"],
            "frame.assessment_rounds",
        )
        for round_index, raw_round in enumerate(assessment_rounds):
            round_payload = _mapping(
                raw_round,
                f"frames[{index}].assessment_rounds[{round_index}]",
            )
            _require_keys(
                round_payload,
                (
                    "round",
                    "proposals",
                    "gat",
                    "control_unsafe_agents",
                    "ignored_nonmoving_veto_agents",
                    "control_decision",
                ),
                "assessment round",
            )
            round_proposals = _positions(
                round_payload["proposals"],
                name="assessment round proposals",
                size=size,
            )
            if set(round_proposals) != active_before:
                raise ValueError(
                    "assessment-round proposals differ from active agents"
                )
            round_gat = _mapping(
                round_payload["gat"],
                "assessment round GAT",
            )
            raw_unsafe = {
                int(value)
                for value in _sequence(
                    round_gat["unsafe_agents"],
                    "assessment round unsafe agents",
                )
            }
            if not raw_unsafe <= active_before:
                raise ValueError(
                    "assessment-round GAT contains an inactive agent"
                )
            control_unsafe = {
                int(value)
                for value in _sequence(
                    round_payload["control_unsafe_agents"],
                    "assessment round control unsafe agents",
                )
            }
            ignored_nonmoving = {
                int(value)
                for value in _sequence(
                    round_payload[
                        "ignored_nonmoving_veto_agents"
                    ],
                    "assessment round ignored wait agents",
                )
            }
            expected_control = {
                agent_id
                for agent_id in raw_unsafe
                if round_proposals[agent_id]
                != before_positions[agent_id]
            }
            expected_ignored = raw_unsafe - expected_control
            if (
                control_unsafe != expected_control
                or ignored_nonmoving != expected_ignored
            ):
                raise ValueError(
                    "raw GAT unsafe agents are not partitioned into "
                    "moving control vetoes and stationary audit-only vetoes"
                )
            decision = str(round_payload["control_decision"])
            if decision == "accepted_ignored_nonmoving_veto" and (
                control_unsafe or not ignored_nonmoving
            ):
                raise ValueError(
                    "accepted ignored-wait decision has inconsistent vetoes"
                )
            if decision in {
                "gat_memory_update_replan",
                "gat_uncommitted",
            } and not control_unsafe:
                raise ValueError(
                    "GAT control decision has no moving unsafe agent"
                )
        _sequence(frame["arrivals"], "frame.arrivals")
        frame_interventions = _sequence(
            frame["priority_interventions"],
            "frame.priority_interventions",
        )
        observed_cycle_breaks += sum(
            int(
                isinstance(value, Mapping)
                and value.get("type") == "cycle_memory"
                and value.get("cause") == "repeated_joint_state"
            )
            for value in frame_interventions
        )
        if not isinstance(frame["committed"], bool):
            raise ValueError("frame.committed must be Boolean")
        wall_count = frame["planner_wall_proposals"]
        if (
            isinstance(wall_count, bool)
            or not isinstance(wall_count, int)
            or wall_count < 0
        ):
            raise ValueError("planner_wall_proposals must be nonnegative")
        exact = _mapping(
            frame["exact_executed_audit"],
            "frame.exact_executed_audit",
        )
        _require_keys(
            exact,
            ("events", "collision_agents", "used_for_control"),
            "exact executed audit",
        )
        _sequence(exact["events"], "exact audit events")
        _sequence(exact["collision_agents"], "exact collision agents")
        if exact["used_for_control"] is not False:
            raise ValueError("exact executed audit must not be used for control")
    summary = _mapping(trace["summary"], "summary")
    _require_keys(
        summary,
        (
            "status",
            "ticks",
            "agents_total",
            "agents_arrived",
            "safe",
            "completed",
            "shared_obstacles_learned",
            "shared_known_obstacle_cells",
            "repeated_joint_state_breaks",
        ),
        "summary",
    )
    if int(summary["ticks"]) != len(trace["frames"]):  # type: ignore[arg-type]
        raise ValueError("summary tick count differs from frames")
    if int(summary["agents_total"]) != len(initial_ids):
        raise ValueError("summary agent count differs from initial agents")
    summary_known = {
        _cell(value, name="summary shared obstacle", size=size)
        for value in _sequence(
            summary["shared_known_obstacle_cells"],
            "summary.shared_known_obstacle_cells",
        )
    }
    if summary_known != previous_known:
        raise ValueError("summary shared obstacle memory differs from final frame")
    if int(summary["shared_obstacles_learned"]) != len(summary_known):
        raise ValueError("summary learned-obstacle count is inconsistent")
    if int(summary["repeated_joint_state_breaks"]) != observed_cycle_breaks:
        raise ValueError("summary repeated-state escape count is inconsistent")
    return trace


def _is_eventful(frame: Mapping[str, object]) -> bool:
    gat = frame.get("gat")
    unsafe = gat.get("unsafe_agents") if isinstance(gat, Mapping) else ()
    exact = frame.get("exact_executed_audit")
    exact_event = bool(
        isinstance(exact, Mapping)
        and (exact.get("collision_agents") or exact.get("events"))
    )
    rounds = frame.get("assessment_rounds")
    nonaccepting_round = bool(
        isinstance(rounds, Sequence)
        and any(
            isinstance(value, Mapping)
            and value.get("control_decision") != "accepted"
            for value in rounds
        )
    )
    return bool(
        unsafe
        or frame.get("shared_obstacle_discoveries")
        or frame.get("priority_interventions")
        or frame.get("arrivals")
        or frame.get("planner_wall_proposals")
        or frame.get("committed") is False
        or exact_event
        or nonaccepting_round
    )


def _evenly_spaced(indices: Sequence[int], count: int) -> set[int]:
    if count <= 0 or not indices:
        return set()
    if count >= len(indices):
        return set(indices)
    if count == 1:
        return {indices[len(indices) // 2]}
    selected = {
        indices[round(offset * (len(indices) - 1) / (count - 1))]
        for offset in range(count)
    }
    for index in indices:
        if len(selected) >= count:
            break
        selected.add(index)
    return selected


def select_frame_indices(
    trace_or_path: TraceInput,
    *,
    max_frames: int | None = 140,
) -> tuple[int, ...]:
    """Deterministically retain endpoints, events, and spaced context frames.

    ``max_frames`` is a soft cap.  If there are more eventful frames than the
    cap, all events remain visible rather than being silently omitted.
    """

    if max_frames is not None and (
        isinstance(max_frames, bool)
        or not isinstance(max_frames, int)
        or max_frames < 2
    ):
        raise ValueError("max_frames must be an integer of at least 2 or None")
    trace = validate_trace(trace_or_path)
    frames = list(_sequence(trace["frames"], "frames"))
    if not frames:
        return ()
    if max_frames is None or len(frames) <= max_frames:
        return tuple(range(len(frames)))
    mandatory = {
        index
        for index, raw_frame in enumerate(frames)
        if _is_eventful(_mapping(raw_frame, f"frames[{index}]"))
    }
    mandatory.update((0, len(frames) - 1))
    candidates = [
        index for index in range(len(frames)) if index not in mandatory
    ]
    selected = mandatory | _evenly_spaced(
        candidates,
        max(0, max_frames - len(mandatory)),
    )
    return tuple(sorted(selected))


@lru_cache(maxsize=None)
def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = (
        (
            "DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
        if bold
        else (
            "DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _layout(size: int) -> dict[str, float]:
    plot = float(min(620, max(320, round(size * 6.2))))
    left, top = 32.0, 64.0
    panel_left, panel_width = left + plot + 28.0, 304.0
    return {
        "width": float(int(panel_left + panel_width + 28)),
        "height": float(int(max(top + plot + 34, 650))),
        "left": left,
        "top": top,
        "plot": plot,
        "scale": plot / size,
        "panel_left": panel_left,
        "panel_width": panel_width,
    }


def _project(point: Point, layout: Mapping[str, float]) -> Point:
    return (
        layout["left"] + point[0] * layout["scale"],
        layout["top"] + point[1] * layout["scale"],
    )


def _center(cell: Point) -> Point:
    return cell[0] + 0.5, cell[1] + 0.5


def _color(agent_id: int, ordered_ids: Sequence[int]) -> tuple[int, int, int]:
    try:
        index = ordered_ids.index(agent_id)
    except ValueError:
        index = agent_id
    return AGENT_COLORS[index % len(AGENT_COLORS)]


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    start: Point,
    end: Point,
    *,
    fill: tuple[int, int, int],
    width: int,
    dash: float = 7.0,
    gap: float = 5.0,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return
    offset = 0.0
    while offset < length:
        stop = min(length, offset + dash)
        draw.line(
            (
                start[0] + dx * offset / length,
                start[1] + dy * offset / length,
                start[0] + dx * stop / length,
                start[1] + dy * stop / length,
            ),
            fill=fill,
            width=width,
        )
        offset += dash + gap


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: Point,
    end: Point,
    *,
    fill: tuple[int, int, int],
    width: int = 3,
    dashed: bool = False,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 2.0:
        radius = max(3, width + 1)
        draw.ellipse(
            (end[0] - radius, end[1] - radius, end[0] + radius, end[1] + radius),
            outline=fill,
            width=width,
        )
        return
    if dashed:
        _dashed_line(draw, start, end, fill=fill, width=width)
    else:
        draw.line((start, end), fill=fill, width=width)
    ux, uy = dx / length, dy / length
    head, wing = max(8.0, width * 3.0), max(5.0, width * 1.6)
    base = (end[0] - ux * head, end[1] - uy * head)
    draw.polygon(
        (
            end,
            (base[0] - uy * wing, base[1] + ux * wing),
            (base[0] + uy * wing, base[1] - ux * wing),
        ),
        fill=fill,
    )


def _parallel_offset(start: Point, end: Point, amount: float) -> tuple[Point, Point]:
    """Offset a segment perpendicular to itself for legible overlays."""

    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return start, end
    offset = (-dy * amount / length, dx * amount / length)
    return (
        (start[0] + offset[0], start[1] + offset[1]),
        (end[0] + offset[0], end[1] + offset[1]),
    )


def _cross(
    draw: ImageDraw.ImageDraw,
    center: Point,
    *,
    fill: tuple[int, int, int],
    radius: float,
    width: int = 4,
) -> None:
    draw.line(
        (
            center[0] - radius,
            center[1] - radius,
            center[0] + radius,
            center[1] + radius,
        ),
        fill=fill,
        width=width,
    )
    draw.line(
        (
            center[0] - radius,
            center[1] + radius,
            center[0] + radius,
            center[1] - radius,
        ),
        fill=fill,
        width=width,
    )


def _world(
    draw: ImageDraw.ImageDraw,
    *,
    size: int,
    obstacles: Sequence[Point],
    layout: Mapping[str, float],
) -> None:
    left, top = layout["left"], layout["top"]
    plot, scale = layout["plot"], layout["scale"]
    draw.rectangle(
        (left, top, left + plot, top + plot),
        fill=FREE_CELL,
        outline=OBSTACLE_EDGE,
        width=2,
    )
    if scale >= 4.0:
        for coordinate in range(1, size):
            offset = coordinate * scale
            draw.line(
                (left + offset, top, left + offset, top + plot),
                fill=GRID_LINE,
            )
            draw.line(
                (left, top + offset, left + plot, top + offset),
                fill=GRID_LINE,
            )
    obstacle_edge = OBSTACLE_EDGE if scale >= 5 else OBSTACLE
    for cell in obstacles:
        x0, y0 = _project(cell, layout)
        draw.rectangle(
            (x0, y0, x0 + scale, y0 + scale),
            fill=OBSTACLE,
            outline=obstacle_edge,
        )
    draw.rectangle(
        (left, top, left + plot, top + plot),
        outline=OBSTACLE_EDGE,
        width=2,
    )
    draw.text((left, top - 23), "x ->   y down", fill=MUTED, font=_font(12))


def _star(center: Point, outer: float) -> list[Point]:
    points: list[Point] = []
    for index in range(10):
        angle = -math.pi / 2 + index * math.pi / 5
        radius = outer if index % 2 == 0 else outer * 0.45
        points.append(
            (
                center[0] + math.cos(angle) * radius,
                center[1] + math.sin(angle) * radius,
            )
        )
    return points


def _goal(
    draw: ImageDraw.ImageDraw,
    center: Point,
    *,
    color: tuple[int, int, int],
    radius: float,
    label: str,
    map_right: float,
) -> None:
    points = _star(center, radius)
    draw.polygon(points, fill=(255, 255, 255))
    draw.line(points + [points[0]], fill=color, width=3, joint="curve")
    font = _font(11, True)
    box = draw.textbbox((0, 0), label, font=font)
    label_width = box[2] - box[0]
    label_x = center[0] + radius + 2
    if label_x + label_width > map_right - 2:
        label_x = center[0] - radius - label_width - 4
    draw.text(
        (label_x, center[1] - radius),
        label,
        fill=color,
        font=font,
    )


def _trails(
    trace: Mapping[str, object],
    frame_index: int | None,
) -> dict[int, list[Point]]:
    scenario = _mapping(trace["scenario"], "scenario")
    size = int(scenario["size"])
    trails = {
        int(agent["agent_id"]): [
            _cell(agent["start"], name="initial start", size=size)
        ]
        for item in _sequence(trace["initial_agents"], "initial_agents")
        for agent in (_mapping(item, "initial agent"),)
    }
    if frame_index is None:
        return trails
    for raw_frame in _sequence(trace["frames"], "frames")[: frame_index + 1]:
        after = _positions(
            _mapping(raw_frame, "frame")["after_positions"],
            name="after_positions",
            size=size,
        )
        for agent_id, cell in after.items():
            if trails[agent_id][-1] != cell:
                trails[agent_id].append(cell)
    return trails


def _draw_trails(
    draw: ImageDraw.ImageDraw,
    trails: Mapping[int, Sequence[Point]],
    *,
    agent_ids: Sequence[int],
    layout: Mapping[str, float],
) -> None:
    for agent_id in agent_ids:
        points = [_project(_center(cell), layout) for cell in trails[agent_id]]
        if len(points) > 1:
            draw.line(
                points,
                fill=_color(agent_id, agent_ids),
                width=3,
                joint="curve",
            )
        for point in points[:-1]:
            draw.ellipse(
                (point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2),
                fill=_color(agent_id, agent_ids),
            )


def _agent(
    draw: ImageDraw.ImageDraw,
    cell: Point,
    *,
    agent_id: int,
    agent_ids: Sequence[int],
    layout: Mapping[str, float],
) -> None:
    center = _project(_center(cell), layout)
    radius = max(5.0, layout["scale"] * 0.30)
    draw.ellipse(
        (
            center[0] - radius,
            center[1] - radius,
            center[0] + radius,
            center[1] + radius,
        ),
        fill=_color(agent_id, agent_ids),
        outline=(255, 255, 255),
        width=2,
    )
    label = str(agent_id)
    box = draw.textbbox((0, 0), label, font=_font(11, True))
    draw.text(
        (
            center[0] - (box[2] - box[0]) / 2,
            center[1] - (box[3] - box[1]) / 2 - 1,
        ),
        label,
        fill=(255, 255, 255),
        font=_font(11, True),
    )


def _panel(
    draw: ImageDraw.ImageDraw,
    layout: Mapping[str, float],
    *,
    subtitle: str,
    lines: Sequence[tuple[str, tuple[int, int, int], bool]],
) -> float:
    x, width = layout["panel_left"], layout["panel_width"]
    draw.rounded_rectangle(
        (x - 14, 52, x + width, layout["height"] - 24),
        radius=12,
        fill=PANEL_BACKGROUND,
        outline=GRID_LINE,
    )
    y = 70.0
    draw.text((x, y), "DISCRETE - RAW-FIVE GAT", fill=TEXT, font=_font(17, True))
    y += 27
    for wrapped in textwrap.wrap(subtitle, width=36) or [""]:
        draw.text((x, y), wrapped, fill=MUTED, font=_font(12))
        y += 17
    y += 9
    for value, color, bold in lines:
        for wrapped in textwrap.wrap(value, width=38) or [""]:
            draw.text(
                (x, y),
                wrapped,
                fill=color,
                font=_font(13, bold),
            )
            y += 19
        y += 2
    return y


def _legend(
    draw: ImageDraw.ImageDraw,
    layout: Mapping[str, float],
    start_y: float,
) -> None:
    x = layout["panel_left"]
    y = max(start_y + 7, layout["height"] - 162)
    draw.text((x, y), "Legend", fill=TEXT, font=_font(13, True))
    y += 21
    for label, color in (
        ("raw proposal", RAW),
        ("executed action / trail", AGENT_COLORS[0]),
        ("GAT veto", GAT_ORANGE),
        ("priority backstop", PRIORITY_PURPLE),
        ("post-commit exact audit", AUDIT_RED),
    ):
        draw.line((x, y + 7, x + 28, y + 7), fill=color, width=4)
        draw.text((x + 38, y), label, fill=TEXT, font=_font(12))
        y += 20


def _intervention_target(
    intervention: Mapping[str, object],
    *,
    size: int,
) -> Point | None:
    value = intervention.get("cell", intervention.get("blocked_proposal"))
    if not isinstance(value, Sequence):
        return None
    return _cell(value, name="intervention target", size=size)


def _render_frame(
    trace: Mapping[str, object],
    frame_index: int | None,
) -> Image.Image:
    scenario = _mapping(trace["scenario"], "scenario")
    summary = _mapping(trace["summary"], "summary")
    size = int(scenario["size"])
    layout = _layout(size)
    image = Image.new(
        "RGB",
        (int(layout["width"]), int(layout["height"])),
        BACKGROUND,
    )
    draw = ImageDraw.Draw(image)
    draw.text(
        (32, 22),
        "True-world collision-GAT benchmark",
        fill=TEXT,
        font=_font(22, True),
    )
    obstacles = [
        _cell(value, name="obstacle", size=size)
        for value in _sequence(scenario["obstacle_cells"], "obstacle_cells")
    ]
    _world(draw, size=size, obstacles=obstacles, layout=layout)

    initial_agents = [
        _mapping(value, "initial agent")
        for value in _sequence(trace["initial_agents"], "initial_agents")
    ]
    agent_ids = sorted(int(agent["agent_id"]) for agent in initial_agents)
    _draw_trails(
        draw,
        _trails(trace, frame_index),
        agent_ids=agent_ids,
        layout=layout,
    )

    goals = {
        int(agent["agent_id"]): _cell(
            agent["goal"],
            name="goal",
            size=size,
        )
        for agent in initial_agents
    }
    if len(set(goals.values())) == 1:
        goal = next(iter(goals.values()))
        _goal(
            draw,
            _project(_center(goal), layout),
            color=GOAL_GREEN,
            radius=max(8.0, layout["scale"] * 0.38),
            label="shared goal",
            map_right=layout["left"] + layout["plot"],
        )
    else:
        for agent_id, goal in goals.items():
            _goal(
                draw,
                _project(_center(goal), layout),
                color=_color(agent_id, agent_ids),
                radius=max(6.0, layout["scale"] * 0.31),
                label=f"G{agent_id}",
                map_right=layout["left"] + layout["plot"],
            )

    frames = list(_sequence(trace["frames"], "frames"))
    frame = (
        None
        if frame_index is None
        else _mapping(frames[frame_index], f"frames[{frame_index}]")
    )
    if frame is None:
        before = {
            int(agent["agent_id"]): _cell(
                agent["start"],
                name="start",
                size=size,
            )
            for agent in initial_agents
        }
        raw = dict(before)
        executed = dict(before)
        current = dict(before)
        unsafe: set[int] = set()
        interventions: list[Mapping[str, object]] = []
        arrivals: set[int] = set()
        collision_agents: set[int] = set()
        audit_events: list[Mapping[str, object]] = []
        committed = False
        active_count = len(agent_ids)
        wall_proposals = 0
        tick_text = "initial state"
    else:
        before = _positions(
            frame["before_positions"],
            name="before_positions",
            size=size,
        )
        raw = _positions(
            frame["naive_proposals"],
            name="naive_proposals",
            size=size,
        )
        executed = _positions(
            frame["executed_proposals"],
            name="executed_proposals",
            size=size,
        )
        current = _positions(
            frame["after_positions"],
            name="after_positions",
            size=size,
        )
        gat = _mapping(frame["gat"], "gat")
        unsafe = {
            int(value)
            for value in _sequence(gat["unsafe_agents"], "unsafe_agents")
        }
        interventions = [
            _mapping(value, "intervention")
            for value in _sequence(
                frame["priority_interventions"],
                "priority_interventions",
            )
        ]
        arrivals = {
            int(value) for value in _sequence(frame["arrivals"], "arrivals")
        }
        exact = _mapping(frame["exact_executed_audit"], "exact audit")
        collision_agents = {
            int(value)
            for value in _sequence(
                exact["collision_agents"],
                "collision_agents",
            )
        }
        audit_events = [
            _mapping(value, "audit event")
            for value in _sequence(exact["events"], "audit events")
        ]
        committed = bool(frame["committed"])
        active_after = frame.get("active_after")
        active_count = (
            len(active_after)
            if isinstance(active_after, Sequence)
            else len(agent_ids) - len(arrivals)
        )
        wall_proposals = int(frame["planner_wall_proposals"])
        tick_text = f"tick {frame['tick']}"

    # Proposal and execution layers start at the recorded pre-step position.
    for agent_id, target in raw.items():
        raw_start, raw_end = _parallel_offset(
            _project(_center(before[agent_id]), layout),
            _project(_center(target), layout),
            min(3.0, max(1.5, layout["scale"] * 0.10)),
        )
        _arrow(
            draw,
            raw_start,
            raw_end,
            fill=RAW,
            width=2,
            dashed=True,
        )
    for agent_id, target in executed.items():
        if target == before[agent_id]:
            continue
        _arrow(
            draw,
            _project(_center(before[agent_id]), layout),
            _project(_center(target), layout),
            fill=_color(agent_id, agent_ids),
            width=3,
        )

    gat_vetoes = [
        value for value in interventions if value.get("type") == "model_veto"
    ]
    veto_keys: set[tuple[int, Point]] = set()
    for intervention in gat_vetoes:
        try:
            agent_id = int(intervention["blocked_agent"])
        except (KeyError, TypeError, ValueError):
            continue
        target = _intervention_target(intervention, size=size)
        source_value = intervention.get("from")
        source = (
            _cell(source_value, name="veto source", size=size)
            if isinstance(source_value, Sequence)
            else before.get(agent_id)
        )
        if source is None or target is None:
            continue
        veto_keys.add((agent_id, target))
        _arrow(
            draw,
            _project(_center(source), layout),
            _project(_center(target), layout),
            fill=GAT_ORANGE,
            width=5,
        )
        _cross(
            draw,
            _project(_center(target), layout),
            fill=GAT_ORANGE,
            radius=max(5.0, layout["scale"] * 0.25),
            width=3,
        )
    # A malformed/incomplete intervention list cannot hide the naive GAT pass.
    for agent_id in unsafe:
        if agent_id not in before or agent_id not in raw:
            continue
        target = raw[agent_id]
        if (agent_id, target) in veto_keys:
            continue
        _arrow(
            draw,
            _project(_center(before[agent_id]), layout),
            _project(_center(target), layout),
            fill=GAT_ORANGE,
            width=5,
        )
        _cross(
            draw,
            _project(_center(target), layout),
            fill=GAT_ORANGE,
            radius=max(5.0, layout["scale"] * 0.25),
            width=3,
        )

    priority = [
        value for value in interventions if value.get("type") != "model_veto"
    ]
    for intervention in priority:
        edge = intervention.get("edge")
        if isinstance(edge, Sequence) and len(edge) == 2:
            first = _cell(edge[0], name="priority edge", size=size)
            second = _cell(edge[1], name="priority edge", size=size)
            _arrow(
                draw,
                _project(_center(first), layout),
                _project(_center(second), layout),
                fill=PRIORITY_PURPLE,
                width=5,
            )
        target = _intervention_target(intervention, size=size)
        if target is not None:
            center = _project(_center(target), layout)
            radius = max(6.0, layout["scale"] * 0.34)
            draw.ellipse(
                (
                    center[0] - radius,
                    center[1] - radius,
                    center[0] + radius,
                    center[1] + radius,
                ),
                outline=PRIORITY_PURPLE,
                width=4,
            )

    # Exact audit events are red and visually separate from controller cues.
    for event in audit_events:
        edge = event.get("edge")
        value = event.get("cell")
        if isinstance(edge, Sequence) and len(edge) == 2:
            first = _cell(edge[0], name="audit edge", size=size)
            second = _cell(edge[1], name="audit edge", size=size)
            draw.line(
                (
                    _project(_center(first), layout),
                    _project(_center(second), layout),
                ),
                fill=AUDIT_RED,
                width=5,
            )
            midpoint = (
                (first[0] + second[0]) / 2 + 0.5,
                (first[1] + second[1]) / 2 + 0.5,
            )
            _cross(
                draw,
                _project(midpoint, layout),
                fill=AUDIT_RED,
                radius=max(7.0, layout["scale"] * 0.35),
            )
        elif isinstance(value, Sequence):
            cell = _cell(value, name="audit cell", size=size)
            _cross(
                draw,
                _project(_center(cell), layout),
                fill=AUDIT_RED,
                radius=max(7.0, layout["scale"] * 0.38),
            )
    for agent_id in collision_agents:
        if agent_id in current:
            _cross(
                draw,
                _project(_center(current[agent_id]), layout),
                fill=AUDIT_RED,
                radius=max(8.0, layout["scale"] * 0.43),
            )

    for agent_id, cell in current.items():
        _agent(
            draw,
            cell,
            agent_id=agent_id,
            agent_ids=agent_ids,
            layout=layout,
        )
        if agent_id in arrivals:
            center = _project(_center(cell), layout)
            radius = max(9.0, layout["scale"] * 0.44)
            draw.ellipse(
                (
                    center[0] - radius,
                    center[1] - radius,
                    center[0] + radius,
                    center[1] + radius,
                ),
                outline=GOAL_GREEN,
                width=4,
            )

    final = frame_index is None or frame_index == len(frames) - 1
    status = str(summary.get("status", "unknown")) if final else "running"
    lines = (
        (f"{tick_text}  -  {status.upper()}", TEXT, True),
        (
            f"Goal mode: {scenario['goal_mode']}  |  "
            f"Committed: {'yes' if committed else 'no'}",
            TEXT,
            False,
        ),
        (
            f"GAT warnings: {len(unsafe)}  |  "
            f"veto interventions: {len(gat_vetoes)}",
            GAT_ORANGE if unsafe or gat_vetoes else TEXT,
            False,
        ),
        (
            f"Priority interventions: {len(priority)}",
            PRIORITY_PURPLE if priority else TEXT,
            False,
        ),
        (
            f"Arrivals: {len(arrivals)}  |  active: {active_count}",
            GOAL_GREEN if arrivals else TEXT,
            False,
        ),
        (
            f"Post-commit collision movers: {len(collision_agents)}",
            AUDIT_RED if collision_agents else TEXT,
            False,
        ),
        (
            f"Planner wall proposals: {wall_proposals}",
            AUDIT_RED if wall_proposals else MUTED,
            False,
        ),
    )
    y = _panel(
        draw,
        layout,
        subtitle=str(scenario.get("name", "world")),
        lines=lines,
    )
    _legend(draw, layout, y)
    return image


def render_discrete_gif(
    trace_or_path: TraceInput,
    output_path: Path | str,
    *,
    max_frames: int | None = 140,
    duration_ms: int = 120,
    final_pause_frames: int = 3,
) -> Path:
    """Render a validated trace to an atomically replaced Pillow GIF."""

    if (
        isinstance(duration_ms, bool)
        or not isinstance(duration_ms, int)
        or duration_ms < 20
    ):
        raise ValueError("duration_ms must be an integer of at least 20")
    if (
        isinstance(final_pause_frames, bool)
        or not isinstance(final_pause_frames, int)
        or final_pause_frames < 0
    ):
        raise ValueError("final_pause_frames must be a nonnegative integer")
    trace = validate_trace(trace_or_path)
    selected = select_frame_indices(trace, max_frames=max_frames)
    slots: tuple[int | None, ...] = selected if selected else (None,)

    output = Path(output_path)
    if output.suffix.lower() != ".gif":
        raise ValueError("output_path must end in .gif")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        first = _render_frame(trace, slots[0])
        remaining = (_render_frame(trace, slot) for slot in slots[1:])
        durations = [duration_ms] * len(slots)
        durations[-1] += duration_ms * final_pause_frames
        first.save(
            temporary,
            format="GIF",
            save_all=True,
            append_images=remaining,
            duration=durations,
            loop=0,
            disposal=2,
            optimize=False,
        )
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


# Concise orchestration alias.  It remains discrete-only and validates the
# exact raw-five benchmark trace schema before writing.
render_trace_gif = render_discrete_gif


__all__ = [
    "TRACE_SCHEMA_VERSION",
    "render_discrete_gif",
    "render_trace_gif",
    "select_frame_indices",
    "validate_trace",
]
