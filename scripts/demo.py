"""Run both paper controllers on small, bundled scenarios and plot their paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import networkx as nx
import torch

from dadence_collision_gat.continuous_benchmark.benchmark import selective_warning_policy_for_protocol
from dadence_collision_gat.continuous_benchmark.simulation import run_episode
from dadence_collision_gat.continuous_benchmark.swept_runtime import (
    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    load_swept_typed_runtime_bundle,
)
from dadence_discrete.config import CHECKPOINT_PATH
from dadence_discrete.gat import LargeWorldBenchmarkChecker
from dadence_discrete.simulation import simulate_discrete_scenario


ROOT = Path(__file__).resolve().parents[1]
CONTINUOUS_CHECKPOINT = ROOT / "checkpoints/continuous_swept.pt"
CONTINUOUS_SCENARIO = ROOT / "evidence/continuous/demo_scenario.json"
COLORS = ("#007C83", "#B74320", "#3A5FB0", "#8D4FAA", "#686E19", "#0275B1", "#BB3C72")


def run_continuous_demo() -> tuple[dict, dict]:
    scenario = json.loads(CONTINUOUS_SCENARIO.read_text(encoding="utf-8"))
    runtime = load_swept_typed_runtime_bundle(
        CONTINUOUS_CHECKPOINT, physical_edge_broad_phase=SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    )
    trace = run_episode(
        scenario, runtime, retain_trace=True,
        selective_warning_policy=selective_warning_policy_for_protocol(scenario["protocol_version"]),
    )
    return scenario, trace


def run_grid_demo() -> tuple[dict, dict]:
    # The wall forces the initially empty D* Lite maps to learn blocked cells.
    size = 50
    starts = ((8, 18), (8, 23))
    goals = ((16, 18), (16, 23))
    walls = frozenset((12, row) for row in range(16, 25))
    free = frozenset((x, y) for x in range(size) for y in range(size)) - walls

    # These distances report path excess after execution.
    free_graph = nx.grid_2d_graph(size, size)
    free_graph.remove_nodes_from(walls)
    distances = tuple(
        nx.shortest_path_length(free_graph, start, goal) for start, goal in zip(starts, goals)
    )
    world = SimpleNamespace(
        size=size, obstacle_cells=walls, free_cells=free, world_id="synthetic_grid_wall",
        sha256=hashlib.sha256(json.dumps([size, sorted(walls)]).encode()).hexdigest(),
    )
    scenario = SimpleNamespace(
        starts=starts, goals_for_mode=lambda mode: goals, target_cells=goals,
        max_shortest_path=max(distances), route_lengths=distances,
        scenario_id="grid_wall_two_agents", episode_id="grid_demo",
    )
    checker = LargeWorldBenchmarkChecker(CHECKPOINT_PATH)
    trace = simulate_discrete_scenario(world, scenario, checker, goal_mode="multiple", max_steps=100)
    layout = {
        "starts": starts,
        "assigned_goals": goals,
        "obstacles": [{"center": cell, "half_size": 0.5} for cell in sorted(walls)],
    }
    return layout, trace


def plot_paths(ax, scenario: dict, frames: list[dict], position_key: str) -> None:
    for obstacle in scenario["obstacles"]:
        x, y = obstacle["center"]
        half = obstacle["half_size"]
        ax.add_patch(Rectangle((x - half, y - half), 2 * half, 2 * half,
                               facecolor="#DAE1EC", edgecolor="#A6B5C8", linewidth=0.7))
    for agent_id, (start, goal) in enumerate(zip(scenario["starts"], scenario["assigned_goals"])):
        color = COLORS[agent_id % len(COLORS)]
        samples = [start, *(frame[position_key][str(agent_id)] for frame in frames)]
        xs, ys = zip(*samples)
        ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.9)
        ax.scatter(*start, color=color, marker="s", s=35, zorder=4)
        ax.scatter(*goal, color="#182638", marker="*", s=102, zorder=5)
    ax.set_aspect("equal")
    ax.grid(color="#E9EEF4", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def render_demo(output: Path, continuous: tuple[dict, dict], grid: tuple[dict, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1), layout="constrained")
    continuous_scenario, continuous_trace = continuous
    grid_scenario, grid_trace = grid
    plot_paths(axes[0], continuous_scenario, continuous_trace["frames"], "positions_after")
    plot_paths(axes[1], grid_scenario, grid_trace["frames"], "after_positions")
    axes[0].set(xlim=(0, 25), ylim=(0, 25))
    axes[1].set(xlim=(6.5, 17.5), ylim=(14.5, 26.5))
    discovered = grid_trace["summary"]["shared_known_obstacle_cells"]
    if discovered:
        xs, ys = zip(*discovered)
        axes[1].scatter(xs, ys, marker="x", s=33, color="#9C381B", zorder=5)
    for axis, title, trace in (
        (axes[0], "Continuous waypoint guard", continuous_trace),
        (axes[1], "Discrete GATeD", grid_trace),
    ):
        summary = trace["summary"]
        axis.set_title(f"{title}\n{summary['agents_arrived']}/{summary['agents_total']} agents arrived",
                       fontsize=12, loc="left", color="#182638")
    handles = [
        Line2D([], [], color="#182638", marker="s", linestyle="", label="Start"),
        Line2D([], [], color="#182638", marker="*", linestyle="", label="Goal"),
        Patch(facecolor="#DAE1EC", edgecolor="#A6B5C8", label="Obstacle"),
        Line2D([], [], color="#9C381B", marker="x", linestyle="", label="Discovered wall"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    continuous = run_continuous_demo()
    grid = run_grid_demo()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (_, trace) in (("continuous", continuous), ("grid", grid)):
        with (args.output / f"{name}_trace.json").open("w", encoding="utf-8") as stream:
            json.dump(trace, stream, indent=2)
            stream.write("\n")
        summary = trace["summary"]
        collision_key = "swept_collision_events" if name == "continuous" else "accepted_collision_actions"
        collisions = summary[collision_key]
        print(f"{name}: {summary['agents_arrived']}/{summary['agents_total']} arrivals, "
              f"{collisions} audited collisions ({summary['status']})")
    render_demo(args.output / "trajectories.png", continuous, grid)


if __name__ == "__main__":
    main()
