"""Compact reporting for the paired obstacle-blind D* benchmark."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def _pct(value: object) -> str:
    if value is None:
        return "N/A"
    return f"{100.0 * float(value):.2f}%"


def build_markdown(
    result: Mapping[str, object],
    *,
    animations: Sequence[Mapping[str, object]] = (),
) -> str:
    overall = result["aggregate"]["overall"]  # type: ignore[index]
    assert isinstance(overall, Mapping)
    run = result["run"]
    assert isinstance(run, Mapping)
    lines = [
        "# DADENCE obstacle-blind D* true-world benchmark",
        "",
        (
            "Exactly the same 100 locked PNG scenarios from `divided_world_1`, "
            "`divided_world_2`, and `divided_world_3` were tested, with an "
            "overall 50 common-target / 50 grouped-target split."
        ),
        "",
        "## Overall",
        "",
        f"- Episodes completed: {overall['completed']}/{overall['episodes']}",
        f"- Collision-free episodes: {overall['safe']}/{overall['episodes']}",
        (
            "- Episodes both completed and collision-free: "
            f"{overall['completed_and_safe']}/{overall['episodes']}"
        ),
        (
            f"- Agents arrived: {overall['agents_arrived']}/"
            f"{overall['agents_total']} "
            f"({_pct(overall['agent_arrival_rate'])})"
        ),
        (
            "- Executed collision joint actions: "
            f"{overall['executed_collision_joint_actions']}"
        ),
        f"- Planner wall proposals: {overall['planner_wall_proposals']}",
        f"- Raw GAT unsafe predictions: {overall['model_vetoes']}",
        f"- Moving control vetoes: {overall['control_gat_vetoes']}",
        (
            "- Stationary WAIT predictions retained for audit only: "
            f"{overall['ignored_nonmoving_vetoes']}"
        ),
        (
            "- Repeated-joint-state one-tick escapes: "
            f"{overall['repeated_joint_state_breaks']}"
        ),
        (
            "- Unique shared wall discoveries summed across episodes: "
            f"{overall['shared_obstacles_learned']}"
        ),
        (
            "- False shared wall discoveries: "
            f"{overall['false_obstacles_learned']}"
        ),
        f"- Compute errors: {overall['errors']}",
        (
            "- Dynamic obstacle-sender edge reduction: "
            f"{_pct(overall['gat_obstacle_sender_edge_reduction_rate'])}"
        ),
        f"- Recorded simulation wall time: {overall['wall_seconds_sum']:.2f} s",
        "",
        "## Scope and interpretation",
        "",
        (
            "- Agent counts are 7–13. The checkpoint was trained with 2–6 "
            "movers, so every episode is an out-of-distribution stress test."
        ),
        (
            "- All selected maps are size 50 or 100, matching the checkpoint's "
            "trained world-size range. The eight size-250 maps in division 3 "
            "were excluded before selection."
        ),
        (
            "- Every agent's D* Lite planner begins on the complete square "
            "cardinal grid with no PNG obstacle cells. Wall proposals are "
            "expected and exercise the learned GAT veto."
        ),
        (
            "- At every timestamp, only true obstacles inside the union of all "
            "active agents' wait/cardinal one-step action spaces are supplied "
            "as sender-only GAT nodes. This is local true-map collision "
            "sensing, not full sensor blindness."
        ),
        (
            "- An obstacle-attributed veto permanently shares the proposed "
            "cell as blocked across every D* planner; agent and priority "
            "blocks are private for one timestamp."
        ),
        (
            "- Exact collision geometry never changes action acceptance. An "
            "already-committed violation terminates the corrupted run."
        ),
        (
            "- Runtime inference uses the checkpoint's zero-false-negative "
            "anchor thresholds without the former extra 3-logit margin."
        ),
        (
            "- Native D* backtracking remains available because an obstacle-"
            "blind planner can need to retreat as it learns the map."
        ),
        (
            "- After deterministic priority protects every stationary "
            "occupant, a raw GAT flag on a no-op WAIT is retained in metrics "
            "but does not veto the conflict-free joint action."
        ),
        (
            "- If the same active joint state recurs without any new shared "
            "wall, the controller rotates a one-tick private block across "
            "nominal moving edges; the repaired move is still GAT-validated."
        ),
        (
            "- The obstacle-blind policy was piloted on one locked episode "
            "before the v4 replay, and this liveness policy was selected after "
            "the v4 and v5 complete replays. Treat the results as an "
            "engineering comparison, not a sealed test."
        ),
        "",
        "## By division",
        "",
        "| Division | Episodes | Safe complete | Agents arrived | Collisions |",
        "|---|---:|---:|---:|---:|",
    ]
    divisions = result["aggregate"]["by_division"]  # type: ignore[index]
    assert isinstance(divisions, Mapping)
    for division, values in sorted(divisions.items()):
        assert isinstance(values, Mapping)
        lines.append(
            f"| `{division}` | {values['episodes']} | "
            f"{values['completed_and_safe']} | "
            f"{values['agents_arrived']}/{values['agents_total']} | "
            f"{values['executed_collision_joint_actions']} |"
        )

    if animations:
        lines.extend(
            [
                "",
                "## Locked paired animations",
                "",
                "| Division | Mode | Agents | Targets | GIF |",
                "|---|---|---:|---:|---|",
            ]
        )
        for item in animations:
            lines.append(
                f"| `{item['division']}` | {item['goal_mode']} | "
                f"{item['agent_count']} | {item['target_count']} | "
                f"[GIF](../animations/{item['gif_filename']}) |"
            )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Manifest SHA-256: `{run['manifest_sha256']}`",
            f"- Checkpoint SHA-256: `{run['checkpoint_sha256']}`",
            (
                "- Selection was frozen before model execution and contains "
                "no outcome-based world replacement."
            ),
            "",
        ]
    )
    return "\n".join(lines)


__all__ = ["build_markdown"]
