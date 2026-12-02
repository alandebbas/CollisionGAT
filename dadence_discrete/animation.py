"""Render true-world traces in the ``size50_high_fixed.gif`` visual style.

The reference animation lives in
``discrete_dstar_gat_raw5_largeworld_fix/artifacts/animations``.  This module
keeps its compact Matplotlib layout and palette while replaying the richer
true-world trace schema.  It never queries the model or controller.
"""

from __future__ import annotations

import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .trace_validation import select_frame_indices, validate_trace


AGENT_COLORS = (
    "#2563eb",
    "#f97316",
    "#16a34a",
    "#7c3aed",
    "#db2777",
    "#0891b2",
    "#ca8a04",
    "#475569",
    "#0f766e",
    "#be123c",
)
OBSTACLE_COLOR = "#334155"
FREE_COLOR = "#f8fafc"
REJECTED_PROPOSAL_COLOR = "#f97316"
ACCEPTED_COLLISION_COLOR = "#dc2626"
LEARNED_OBSTACLE_COLOR = "#facc15"
LOCAL_SENDER_COLOR = "#fb923c"
AUDIT_ONLY_WAIT_COLOR = "#64748b"
from .config import MPLCONFIG_ROOT as MPLCONFIG_DIR


@dataclass(frozen=True)
class LargeworldStyleConfig:
    """Frame retention and output settings matching the reference GIF."""

    fps: int = 7
    dpi: int = 90
    max_frames: int = 180
    trail_length: int = 60
    final_hold_frames: int = 7

    def validate(self) -> None:
        if self.fps < 1:
            raise ValueError("fps must be positive")
        if self.dpi < 30:
            raise ValueError("dpi must be at least 30")
        if self.max_frames < 2:
            raise ValueError("max_frames must be at least two")
        if self.trail_length < 1:
            raise ValueError("trail_length must be positive")
        if self.final_hold_frames < 0:
            raise ValueError("final_hold_frames cannot be negative")


def _cell(value: Sequence[int | float]) -> tuple[int, int]:
    return int(value[0]), int(value[1])


def _positions(
    values: Mapping[str, Sequence[int | float]],
) -> dict[int, tuple[int, int]]:
    return {
        int(agent_id): _cell(cell)
        for agent_id, cell in values.items()
    }


def _initial_positions(
    trace: Mapping[str, object],
) -> dict[int, tuple[int, int]]:
    return {
        int(item["agent_id"]): _cell(item["start"])
        for item in trace["initial_agents"]  # type: ignore[union-attr]
    }


def _history(
    trace: Mapping[str, object],
    frame_index: int | None,
    trail_length: int,
) -> dict[int, list[tuple[int, int]]]:
    snapshots = [_initial_positions(trace)]
    if frame_index is not None:
        frames = trace["frames"]
        assert isinstance(frames, list)
        snapshots.extend(
            _positions(frame["after_positions"])
            for frame in frames[: frame_index + 1]
        )
    histories: dict[int, list[tuple[int, int]]] = {}
    for positions in snapshots[-trail_length:]:
        for agent_id, cell in positions.items():
            path = histories.setdefault(agent_id, [])
            if not path or path[-1] != cell:
                path.append(cell)
    return histories


def _collision_cells(
    audit: Mapping[str, object],
    positions: Mapping[int, tuple[int, int]],
) -> tuple[set[int], set[tuple[float, float]]]:
    agents = {int(value) for value in audit["collision_agents"]}
    cells: set[tuple[float, float]] = {
        tuple(float(value) for value in positions[agent_id])
        for agent_id in agents
        if agent_id in positions
    }
    for raw_event in audit["events"]:
        if not isinstance(raw_event, Mapping):
            continue
        cell = raw_event.get("cell")
        edge = raw_event.get("edge")
        if isinstance(cell, Sequence) and len(cell) == 2:
            cells.add((float(cell[0]), float(cell[1])))
        elif isinstance(edge, Sequence) and len(edge) == 2:
            first = _cell(edge[0])
            second = _cell(edge[1])
            cells.add(
                (
                    (first[0] + second[0]) / 2,
                    (first[1] + second[1]) / 2,
                )
            )
    return agents, cells


def _source_label(scenario: Mapping[str, object]) -> tuple[str, str]:
    relative = str(scenario.get("relative_path", scenario["name"]))
    parts = Path(relative).parts
    dataset = parts[0] if len(parts) > 1 else "true-world PNG"
    return dataset, Path(relative).name


def _hard_frame_cap(
    indices: Sequence[int],
    maximum: int,
) -> list[int]:
    """Keep a deterministic overview when a long trace has many events."""

    values = list(indices)
    if len(values) <= maximum:
        return values
    if maximum < 2:
        raise ValueError("maximum frame count must be at least two")
    return [
        values[round(offset * (len(values) - 1) / (maximum - 1))]
        for offset in range(maximum)
    ]


def render_largeworld_reference_gif(
    trace_or_path: Mapping[str, object] | Path | str,
    output_path: Path | str,
    *,
    difficulty: str = "selected",
    config: LargeworldStyleConfig | None = None,
) -> Path:
    """Atomically render one trace like ``size50_high_fixed.gif``."""

    config = config or LargeworldStyleConfig()
    config.validate()
    trace = validate_trace(trace_or_path)
    scenario = trace["scenario"]
    summary = trace["summary"]
    frames = trace["frames"]
    assert isinstance(scenario, Mapping)
    assert isinstance(summary, Mapping)
    assert isinstance(frames, list)

    output = Path(output_path)
    if output.suffix.lower() != ".gif":
        raise ValueError("output_path must end in .gif")
    output.parent.mkdir(parents=True, exist_ok=True)
    MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    size = int(scenario["size"])
    obstacle_image = np.zeros((size, size), dtype=np.uint8)
    for x, y in (_cell(value) for value in scenario["obstacle_cells"]):
        obstacle_image[y, x] = 1

    if frames:
        selected = _hard_frame_cap(
            select_frame_indices(
                trace,
                max_frames=config.max_frames - 1,
            ),
            config.max_frames - 1,
        )
        slots: list[int | None] = [None, *selected]
    else:
        slots = [None]
    render_slots = list(slots)
    if config.final_hold_frames:
        render_slots.extend([slots[-1]] * config.final_hold_frames)

    initial = _initial_positions(trace)
    agent_ids = sorted(initial)
    total_agents = len(agent_ids)
    dataset, map_name = _source_label(scenario)
    goals = sorted(
        {
            _cell(value)
            for value in scenario["goals"]  # type: ignore[union-attr]
        }
    )
    goal_mode = str(scenario["goal_mode"])
    final_frame_index = len(frames) - 1
    base_cmap = ListedColormap([FREE_COLOR, OBSTACLE_COLOR])

    fig, (axis, info_axis) = plt.subplots(
        1,
        2,
        figsize=(10.8, 7.2),
        gridspec_kw={"width_ratios": (4.3, 1.7)},
    )
    fig.patch.set_facecolor("#f1f5f9")

    def update(render_index: int) -> list[object]:
        frame_index = render_slots[render_index]
        if frame_index is None:
            frame = None
            tick = 0
            positions = initial
            active = set(agent_ids)
            unsafe: set[int] = set()
            ignored_wait_vetoes: set[int] = set()
            raw_proposals: dict[int, tuple[int, int]] = {}
            control_decision = "initial"
            before = positions
            interventions: Sequence[object] = ()
            discoveries: Sequence[object] = ()
            collision_agents: set[int] = set()
            collision_cells: set[tuple[float, float]] = set()
            local_sender_cells = (
                {_cell(value) for value in frames[0].get(
                    "gat_obstacle_senders",
                    (),
                )}
                if frames
                else set()
            )
            learned_obstacles: set[tuple[int, int]] = set()
            phase = "INITIAL · D* KNOWS ZERO WALLS"
        else:
            frame = frames[frame_index]
            tick = int(frame["tick"])
            positions = _positions(frame["after_positions"])
            before = _positions(frame["before_positions"])
            rounds = frame["assessment_rounds"]
            assert isinstance(rounds, Sequence) and rounds
            decision_round = rounds[-1]
            assert isinstance(decision_round, Mapping)
            raw_proposals = _positions(decision_round["proposals"])
            active = {int(value) for value in frame["active_after"]}
            unsafe = {
                int(value)
                for value in decision_round["control_unsafe_agents"]
            }
            ignored_wait_vetoes = {
                int(value)
                for value in decision_round[
                    "ignored_nonmoving_veto_agents"
                ]
            }
            control_decision = str(
                decision_round["control_decision"]
            )
            interventions = frame["priority_interventions"]
            discoveries = frame["shared_obstacle_discoveries"]
            audit = frame["exact_executed_audit"]
            assert isinstance(audit, Mapping)
            collision_agents, collision_cells = _collision_cells(
                audit,
                positions,
            )
            local_sender_cells = {
                _cell(value)
                for value in frame.get("gat_obstacle_senders", ())
            }
            learned_obstacles = {
                _cell(value)
                for value in frame.get(
                    "shared_known_obstacle_cells",
                    (),
                )
            }
            phase = (
                str(summary["status"]).upper()
                if frame_index == final_frame_index
                else (
                    "GAT WALL DISCOVERY · UPDATE ALL D* GRAPHS"
                    if discoveries
                    else (
                        "RUNNING · SAFE WAIT SCORE AUDIT-ONLY"
                        if ignored_wait_vetoes
                        else "RUNNING"
                    )
                )
            )

        histories = _history(trace, frame_index, config.trail_length)
        arrived = total_agents - len(active)

        axis.clear()
        info_axis.clear()
        axis.imshow(
            obstacle_image,
            origin="upper",
            extent=(-0.5, size - 0.5, size - 0.5, -0.5),
            interpolation="nearest",
            cmap=base_cmap,
            vmin=0,
            vmax=1,
        )
        if learned_obstacles:
            axis.scatter(
                [cell[0] for cell in learned_obstacles],
                [cell[1] for cell in learned_obstacles],
                marker="s",
                s=max(12, 1200 / size),
                facecolors=LEARNED_OBSTACLE_COLOR,
                edgecolors="#a16207",
                linewidths=0.45,
                zorder=2,
            )
        if local_sender_cells:
            axis.scatter(
                [cell[0] for cell in local_sender_cells],
                [cell[1] for cell in local_sender_cells],
                marker="s",
                s=max(14, 1400 / size),
                facecolors="none",
                edgecolors=LOCAL_SENDER_COLOR,
                linewidths=0.8,
                zorder=3,
            )

        for agent_id, history in sorted(histories.items()):
            if len(history) < 2:
                continue
            color = AGENT_COLORS[agent_id % len(AGENT_COLORS)]
            axis.plot(
                [cell[0] for cell in history],
                [cell[1] for cell in history],
                color=color,
                linewidth=1.4,
                alpha=0.62,
                zorder=3,
            )

        for goal_index, goal in enumerate(goals, start=1):
            axis.scatter(
                [goal[0]],
                [goal[1]],
                marker="*",
                s=max(90, 6500 / size),
                color="#facc15",
                edgecolor="#713f12",
                linewidth=1.1,
                zorder=8,
            )
            if len(goals) > 1:
                axis.text(
                    goal[0],
                    goal[1],
                    str(goal_index),
                    ha="center",
                    va="center",
                    fontsize=max(5, min(8, 280 / size)),
                    weight="bold",
                    color="#713f12",
                    zorder=9,
                )
        for agent_id in sorted(active):
            x, y = positions[agent_id]
            color = AGENT_COLORS[agent_id % len(AGENT_COLORS)]
            axis.scatter(
                [x],
                [y],
                s=max(55, 4300 / size),
                color=color,
                edgecolor="white",
                linewidth=1.1,
                zorder=9,
            )
            axis.text(
                x,
                y,
                str(agent_id),
                ha="center",
                va="center",
                fontsize=max(5, min(8, 280 / size)),
                weight="bold",
                color="white",
                zorder=10,
            )

        for agent_id in sorted(unsafe):
            source = before.get(agent_id)
            target = raw_proposals.get(agent_id)
            if source is None or target is None:
                continue
            if source == target:
                axis.scatter(
                    [target[0]],
                    [target[1]],
                    marker="x",
                    s=max(35, 2600 / size),
                    color=REJECTED_PROPOSAL_COLOR,
                    linewidth=1.7,
                    zorder=11,
                )
            else:
                axis.annotate(
                    "",
                    xy=target,
                    xytext=source,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": REJECTED_PROPOSAL_COLOR,
                        "linewidth": 1.7,
                        "linestyle": "--",
                        "shrinkA": 1,
                        "shrinkB": 1,
                    },
                    zorder=11,
                )
                axis.scatter(
                    [target[0]],
                    [target[1]],
                    marker="x",
                    s=max(28, 2100 / size),
                    color=REJECTED_PROPOSAL_COLOR,
                    linewidth=1.4,
                    zorder=11,
                )

        for agent_id in sorted(ignored_wait_vetoes):
            target = raw_proposals.get(agent_id)
            if target is None:
                continue
            axis.scatter(
                [target[0]],
                [target[1]],
                marker="o",
                s=max(48, 3300 / size),
                facecolors="none",
                edgecolors=AUDIT_ONLY_WAIT_COLOR,
                linewidths=1.8,
                zorder=11,
            )

        # Discoveries can occur after several within-timestamp repair rounds,
        # so draw them from their own recorded source/target rather than
        # incorrectly reusing only the naive first proposal.
        for raw_discovery in discoveries:
            if not isinstance(raw_discovery, Mapping):
                continue
            source = _cell(raw_discovery["from"])
            target = _cell(raw_discovery["cell"])
            axis.annotate(
                "",
                xy=target,
                xytext=source,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": LEARNED_OBSTACLE_COLOR,
                    "linewidth": 2.0,
                    "linestyle": "--",
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
                zorder=12,
            )
            axis.scatter(
                [target[0]],
                [target[1]],
                marker="s",
                s=max(34, 2600 / size),
                facecolors=LEARNED_OBSTACLE_COLOR,
                edgecolors="#a16207",
                linewidths=1.2,
                zorder=12,
            )

        if collision_cells:
            x_values = [cell[0] for cell in sorted(collision_cells)]
            y_values = [cell[1] for cell in sorted(collision_cells)]
            axis.scatter(
                x_values,
                y_values,
                marker="o",
                s=max(125, 10_000 / size),
                facecolors=ACCEPTED_COLLISION_COLOR,
                edgecolors=ACCEPTED_COLLISION_COLOR,
                linewidths=2.8,
                alpha=0.22,
                zorder=12,
            )
            axis.scatter(
                x_values,
                y_values,
                marker="o",
                s=max(125, 10_000 / size),
                facecolors="none",
                edgecolors=ACCEPTED_COLLISION_COLOR,
                linewidths=2.8,
                zorder=13,
            )

        major = max(5, round(size / 10))
        axis.set_xticks(range(0, size, major))
        axis.set_yticks(range(0, size, major))
        axis.set_xlim(-0.5, size - 0.5)
        axis.set_ylim(size - 0.5, -0.5)
        axis.set_aspect("equal")
        axis.grid(color="#94a3b8", linewidth=0.35, alpha=0.30)
        axis.set_title(
            f"{map_name}  ·  tick {tick}  ·  {phase}",
            fontsize=12,
            weight="bold",
            color="#0f172a",
        )
        axis.set_xlabel("grid x")
        axis.set_ylabel("grid y")

        priority_replans = sum(
            isinstance(value, Mapping)
            and value.get("type")
            in {"same_target", "head_on_swap", "nonmoving_occupied"}
            for value in interventions
        )
        cycle_breaks = sum(
            isinstance(value, Mapping)
            and value.get("cause") == "repeated_joint_state"
            for value in interventions
        )
        info_axis.axis("off")
        info_axis.text(
            0.0,
            0.98,
            "OBSTACLE-BLIND D* + RAW5 GAT",
            transform=info_axis.transAxes,
            va="top",
            fontsize=11.2,
            weight="bold",
            color="#0f172a",
        )
        decision_labels = {
            "initial": "initial",
            "accepted": "accepted",
            "accepted_ignored_nonmoving_veto": (
                "accepted (WAIT score audit-only)"
            ),
            "priority_private_block_replan": "priority replan",
            "priority_uncommitted": "priority hold",
            "gat_memory_update_replan": "GAT memory update + replan",
            "gat_uncommitted": "GAT hold",
        }
        lines = [
            f"World: {size}×{size} · {dataset}",
            f"Case: {difficulty}",
            f"Mode: {goal_mode} · {len(goals)} target(s)",
            (
                f"Agents: {len(active)} active · "
                f"{arrived}/{total_agents} arrived"
            ),
            (
                "D* prior: 0 walls · "
                f"{summary['initial_dstar_graph_nodes_per_agent']} cells"
            ),
            "Local wall senders: "
            f"{len(local_sender_cells)}/"
            f"{int(scenario['obstacle_cell_count'])}",
            f"Shared walls learned: {len(learned_obstacles)}",
            "Planner wall proposals (run): "
            f"{summary['blind_planner_obstacle_proposals']}",
            "",
            f"Control-vetoed movers: {len(unsafe)}",
            f"Audit-only WAIT scores: {len(ignored_wait_vetoes)}",
            f"New shared walls: {len(discoveries)}",
            f"Priority replans: {priority_replans}",
            f"Repeated-state escapes: {cycle_breaks}",
            f"Post-commit collisions: {len(collision_agents)}",
            "Decision: "
            f"{decision_labels.get(control_decision, control_decision)}",
            "",
            (
                f"Final: {summary['status']} · "
                f"safe={summary['completed_and_safe']}"
            ),
        ]
        info_axis.text(
            0.0,
            0.89,
            "\n".join(lines),
            transform=info_axis.transAxes,
            va="top",
            fontsize=8.0,
            linespacing=1.28,
            color="#334155",
        )
        info_axis.legend(
            handles=[
                Patch(
                    facecolor=OBSTACLE_COLOR,
                    label="true wall (viewer only)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="",
                    markerfacecolor=LEARNED_OBSTACLE_COLOR,
                    markeredgecolor="#a16207",
                    label="GAT-learned shared wall",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="",
                    markerfacecolor="none",
                    markeredgecolor=LOCAL_SENDER_COLOR,
                    label="current action-space sender",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    markersize=12,
                    color="none",
                    markerfacecolor="#facc15",
                    markeredgecolor="#713f12",
                    label=(
                        "shared absorbing goal"
                        if len(goals) == 1
                        else "grouped absorbing targets"
                    ),
                ),
                Line2D(
                    [0],
                    [0],
                    color=AGENT_COLORS[0],
                    linewidth=1.8,
                    label="agent trajectory",
                ),
                Line2D(
                    [0],
                    [0],
                    color=REJECTED_PROPOSAL_COLOR,
                    linestyle="--",
                    marker="x",
                    label="GAT-rejected proposal",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markerfacecolor="none",
                    markeredgecolor=AUDIT_ONLY_WAIT_COLOR,
                    label="nonmoving GAT score (audit-only)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    markersize=10,
                    color="none",
                    markerfacecolor=ACCEPTED_COLLISION_COLOR,
                    markeredgecolor=ACCEPTED_COLLISION_COLOR,
                    alpha=0.55,
                    label="accepted collision (false negative)",
                ),
            ],
            loc="upper left",
            bbox_to_anchor=(0.0, 0.43),
            frameon=False,
            fontsize=7.2,
            borderaxespad=0.0,
            labelspacing=0.42,
        )
        info_axis.text(
            0.0,
            0.02,
            "Walls: viewer-only; D*: zero-wall prior.\n"
            "GAT walls: current joint action space only.\n"
            "Conflict-free WAIT scores: audit-only.\n"
            "Exact collision labels: post-decision audit.",
            transform=info_axis.transAxes,
            va="bottom",
            fontsize=6.5,
            linespacing=1.2,
            color="#64748b",
        )
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(render_slots),
        interval=1000 / config.fps,
        blit=False,
        repeat=True,
    )
    descriptor, temporary_name = tempfile.mkstemp(
        # A dot-prefixed temporary GIF can acquire macOS's UF_HIDDEN flag
        # while PillowWriter is working and retain it after os.replace().
        prefix=f"{output.stem}.rendering-",
        suffix=".tmp.gif",
        dir=output.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        animation.save(
            temporary,
            writer=PillowWriter(fps=config.fps),
            dpi=config.dpi,
        )
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        output.chmod(0o644)
        if hasattr(output.stat(), "st_flags"):
            flags = output.stat().st_flags
            if flags & stat.UF_HIDDEN:
                os.chflags(output, flags & ~stat.UF_HIDDEN)
    finally:
        plt.close(fig)
        if temporary.exists():
            temporary.unlink()
    return output


__all__ = [
    "LargeworldStyleConfig",
    "render_largeworld_reference_gif",
]
