"""Render baseline-versus-multi-head goal-motion decision animations.

Pillow is used directly so rendering is headless and has no system font-cache
or ffmpeg dependency.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .animation_trace import (
    collect_episode_trace,
    evaluate_recorded_actions,
    overlay_recorded_predictions,
)
from .config import (
    ARTIFACT_DIR,
    BEST_CHECKPOINT,
    EXPERIMENT_DIR,
    LEGACY_CHECKPOINT,
    resolve_experiment_output,
)


ANIMATION_DIR = ARTIFACT_DIR / "animations"
DEFAULT_CANDIDATE = BEST_CHECKPOINT

OUTCOME_COLORS = {
    "TP": "#f39c12",
    "FP": "#8e44ad",
    "TN": "#2e86c1",
    "FN": "#e74c3c",
}


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size=size)
    except OSError:
        return ImageFont.load_default()


def _resolve_output(path: Optional[Path], default_name: str) -> Path:
    target = path if path is not None else ANIMATION_DIR / default_name
    target = resolve_experiment_output(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _build_controlled_comparison(
    baseline_checkpoint: Path,
    candidate_checkpoint: Path,
    action_trace: Dict[str, object],
    baseline_threshold: Optional[float],
    candidate_threshold: Optional[float],
):
    baseline_evaluation = evaluate_recorded_actions(
        baseline_checkpoint,
        action_trace,
        threshold=baseline_threshold,
    )
    candidate_evaluation = evaluate_recorded_actions(
        candidate_checkpoint,
        action_trace,
        threshold=candidate_threshold,
    )
    return {
        "baseline_evaluation": baseline_evaluation,
        "candidate_evaluation": candidate_evaluation,
        "baseline_trace": overlay_recorded_predictions(
            action_trace,
            baseline_evaluation,
        ),
        "candidate_trace": overlay_recorded_predictions(
            action_trace,
            candidate_evaluation,
        ),
    }


def _representative_frame_index(trace: Dict[str, object]) -> int:
    """Prefer an event-FN frame, then any collision-heavy decision frame."""

    return max(
        range(len(trace["frames"])),
        key=lambda index: (
            trace["frames"][index]["step_false_negative_events"],
            trace["frames"][index]["step_collision_events"],
            trace["frames"][index]["step_confusion"]["FN"],
        ),
    )


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    first: Tuple[float, float],
    second: Tuple[float, float],
    fill,
    width: int,
    dash: float = 6.0,
    gap: float = 4.0,
):
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return
    ux, uy = dx / length, dy / length
    offset = 0.0
    while offset < length:
        end = min(offset + dash, length)
        draw.line(
            (
                first[0] + ux * offset,
                first[1] + uy * offset,
                first[0] + ux * end,
                first[1] + uy * end,
            ),
            fill=fill,
            width=width,
        )
        offset += dash + gap


def _arrow(
    draw: ImageDraw.ImageDraw,
    first: Tuple[float, float],
    second: Tuple[float, float],
    fill,
    width: int,
):
    draw.line((first[0], first[1], second[0], second[1]), fill=fill, width=width)
    dx, dy = second[0] - first[0], second[1] - first[1]
    length = math.hypot(dx, dy)
    if length < 3.0:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    size = max(5.0, width * 2.6)
    base_x, base_y = second[0] - ux * size, second[1] - uy * size
    draw.polygon(
        (
            second,
            (base_x + px * size * 0.45, base_y + py * size * 0.45),
            (base_x - px * size * 0.45, base_y - py * size * 0.45),
        ),
        fill=fill,
    )


def _text_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font,
    fill="#17202a",
    background="#ffffff",
    outline="#5d6d7e",
    padding: int = 4,
):
    bbox = draw.multiline_textbbox(xy, text, font=font, spacing=2)
    box = (
        bbox[0] - padding,
        bbox[1] - padding,
        bbox[2] + padding,
        bbox[3] + padding,
    )
    draw.rounded_rectangle(box, radius=4, fill=background, outline=outline, width=1)
    draw.multiline_text(xy, text, font=font, fill=fill, spacing=2)


def _draw_panel(
    image: Image.Image,
    trace: Dict[str, object],
    frame_index: int,
    title: str,
    panel_box: Tuple[int, int, int, int],
    scale: float,
):
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = panel_box
    frame_index = min(frame_index, len(trace["frames"]) - 1)
    frame = trace["frames"][frame_index]
    world_size = float(trace["world_size"])
    title_font = _font(max(11, round(14 * scale)), bold=True)
    small_font = _font(max(8, round(9 * scale)))
    label_font = _font(max(7, round(8 * scale)))
    stats_font = _font(max(8, round(9 * scale)))

    status = "complete" if trace["summary"]["completed"] else "incomplete"
    panel_title = (
        f"{title}\n{status}: {trace['summary']['total_collision_events']} events, "
        f"{trace['summary']['false_negative_events']} event-FN"
    )
    title_bbox = draw.multiline_textbbox((0, 0), panel_title, font=title_font, align="center")
    title_width = title_bbox[2] - title_bbox[0]
    draw.multiline_text(
        ((left + right - title_width) // 2, top),
        panel_title,
        font=title_font,
        fill="#17202a",
        align="center",
        spacing=1,
    )

    plot_top = top + round(39 * scale)
    available_height = bottom - plot_top - round(5 * scale)
    # Reserve the right side for a stable decision table.  Keeping numeric
    # labels off the map makes clustered-agent frames readable.
    plot_size = min(round((right - left) * 0.73), available_height)
    plot_left = left + round(3 * scale)
    plot_box = (plot_left, plot_top, plot_left + plot_size, plot_top + plot_size)
    draw.rectangle(plot_box, fill="#fbfcfc", outline="#566573", width=max(1, round(scale)))
    sidebar_left = plot_left + plot_size + round(5 * scale)
    sidebar_right = right - round(2 * scale)
    draw.rounded_rectangle(
        (sidebar_left, plot_top, sidebar_right, plot_top + plot_size),
        radius=max(2, round(4 * scale)),
        fill="#ffffff",
        outline="#aab7b8",
        width=1,
    )

    def world(point: Sequence[float]):
        return (
            plot_left + float(point[0]) / world_size * plot_size,
            plot_top + (1.0 - float(point[1]) / world_size) * plot_size,
        )

    pixels_per_world = plot_size / world_size
    for grid_value in range(0, int(world_size) + 1, 5):
        x, _ = world((grid_value, 0))
        _, y = world((0, grid_value))
        draw.line((x, plot_top, x, plot_top + plot_size), fill="#e5e7e9", width=1)
        draw.line((plot_left, y, plot_left + plot_size, y), fill="#e5e7e9", width=1)
        draw.text((x + 2, plot_top + plot_size - 12 * scale), str(grid_value), font=small_font, fill="#7b7d7d")

    goal_xy = world(trace["goal"])
    goal_radius = max(3, round(float(trace["goal_radius"]) * pixels_per_world))
    draw.ellipse(
        (
            goal_xy[0] - goal_radius,
            goal_xy[1] - goal_radius,
            goal_xy[0] + goal_radius,
            goal_xy[1] + goal_radius,
        ),
        fill="#82e0aa",
        outline="#196f3d",
        width=max(1, round(1.5 * scale)),
    )
    goal_text = "GOAL"
    goal_bbox = draw.textbbox((0, 0), goal_text, font=small_font)
    draw.text(
        (goal_xy[0] - (goal_bbox[2] - goal_bbox[0]) / 2, goal_xy[1] - 5 * scale),
        goal_text,
        font=small_font,
        fill="#145a32",
    )

    obstacle_positions = {}
    for obstacle in trace["obstacles"]:
        center = world(obstacle["position"])
        obstacle_positions[int(obstacle["agent_id"])] = center
        radius = float(obstacle["half_size"]) * pixels_per_world
        box = (
            center[0] - radius,
            center[1] - radius,
            center[0] + radius,
            center[1] + radius,
        )
        draw.rectangle(box, fill="#99a3a4", outline="#424949", width=max(1, round(scale)))
        obstacle_text = f"O{int(obstacle['agent_id']) - 1000}"
        text_bbox = draw.textbbox((0, 0), obstacle_text, font=small_font)
        draw.text(
            (center[0] - (text_bbox[2] - text_bbox[0]) / 2, center[1] - 5 * scale),
            obstacle_text,
            font=small_font,
            fill="#1c2833",
        )

    endpoints = {
        int(row["agent_id"]): world(row["executed_endpoint"])
        for row in frame["agents"]
    }
    for event in frame["events"]:
        first = endpoints.get(int(event["a"]))
        if event["type"] == "agent_agent":
            second = endpoints.get(int(event["b"]))
        else:
            second = obstacle_positions.get(int(event["b"]))
        if first is not None and second is not None:
            _dashed_line(
                draw,
                first,
                second,
                "#c0392b",
                max(1, round(1.5 * scale)),
                dash=3 * scale,
                gap=3 * scale,
            )

    agent_label_specs = []
    for row in frame["agents"]:
        start = world(row["start"])
        proposed = world(row["proposed_endpoint"])
        executed = world(row["executed_endpoint"])
        outcome = row["outcome"]
        color = OUTCOME_COLORS[outcome]
        agent_radius = max(3, round(float(row["radius"]) * pixels_per_world))

        _dashed_line(
            draw,
            start,
            proposed,
            "#7f8c8d",
            max(1, round(scale)),
            dash=4 * scale,
            gap=3 * scale,
        )
        cross = max(2, round(2.5 * scale))
        draw.line((proposed[0] - cross, proposed[1] - cross, proposed[0] + cross, proposed[1] + cross), fill="#616a6b", width=1)
        draw.line((proposed[0] - cross, proposed[1] + cross, proposed[0] + cross, proposed[1] - cross), fill="#616a6b", width=1)
        _arrow(draw, start, executed, color, max(2, round(1.7 * scale)))
        draw.ellipse(
            (
                start[0] - agent_radius,
                start[1] - agent_radius,
                start[0] + agent_radius,
                start[1] + agent_radius,
            ),
            outline="#95a5a6",
            width=1,
        )
        draw.ellipse(
            (
                executed[0] - agent_radius,
                executed[1] - agent_radius,
                executed[0] + agent_radius,
                executed[1] + agent_radius,
            ),
            fill=color,
            outline="#17202a",
            width=max(1, round(scale)),
        )
        # Spatial view carries only identity; positions are laid out below so
        # clustered labels do not overwrite one another.
        agent_label_specs.append(
            (int(row["agent_id"]), executed, agent_radius)
        )

    placed_label_boxes = []
    for agent_id, executed, agent_radius in sorted(agent_label_specs):
        text = f"A{agent_id}"
        bbox = draw.textbbox((0, 0), text, font=label_font, stroke_width=1)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        pad = max(2.0, agent_radius + 1.5 * scale)
        candidates = [
            (pad, -text_height / 2),
            (-text_width - pad, -text_height / 2),
            (-text_width / 2, -text_height - pad),
            (-text_width / 2, pad),
            (pad, -text_height - pad),
            (-text_width - pad, -text_height - pad),
            (pad, pad),
            (-text_width - pad, pad),
        ]
        rotation = agent_id % len(candidates)
        candidates = candidates[rotation:] + candidates[:rotation]
        best = None
        best_overlap = float("inf")
        for offset_x, offset_y in candidates:
            x = min(
                max(executed[0] + offset_x, plot_left + 1),
                plot_left + plot_size - text_width - 1,
            )
            y = min(
                max(executed[1] + offset_y, plot_top + 1),
                plot_top + plot_size - text_height - 1,
            )
            candidate_box = (x, y, x + text_width, y + text_height)
            overlap = 0.0
            for other in placed_label_boxes:
                overlap_width = max(
                    0.0,
                    min(candidate_box[2], other[2])
                    - max(candidate_box[0], other[0]),
                )
                overlap_height = max(
                    0.0,
                    min(candidate_box[3], other[3])
                    - max(candidate_box[1], other[1]),
                )
                overlap += overlap_width * overlap_height
            if overlap < best_overlap:
                best = (x, y, candidate_box)
                best_overlap = overlap
            if overlap == 0.0:
                break
        label_x, label_y, label_box = best
        placed_label_boxes.append(label_box)
        draw.text(
            (label_x, label_y),
            text,
            font=label_font,
            fill="#17202a",
            stroke_width=1,
            stroke_fill="#ffffff",
        )

    step = frame["step_confusion"]
    cumulative = frame["cumulative_confusion"]
    altered = ",".join(f"A{agent_id}" for agent_id in frame["altered_agents"]) or "none"
    if frame.get("held_for_safety", False):
        warned = ",".join(
            f"A{agent_id}" for agent_id in frame.get("unresolved_unsafe_agents", [])
        ) or "unknown"
        decision = f"HOLD ALL (unresolved {warned})"
    elif frame.get("selective_hold_applied", False):
        held = ",".join(
            f"A{agent_id}" for agent_id in frame.get("held_agent_ids", [])
        ) or "none"
        decision = f"MOVE + HOLD ({held})"
    else:
        decision = "COMMIT"
    stats = (
        f"step {int(frame['timestep']) + 1}/{len(trace['frames'])}  tau {float(trace['threshold']):.3f}\n"
        f"decision {decision}\n"
        f"now  T{step['TP']} P{step['FP']} N{step['TN']} F{step['FN']}\n"
        f"events {frame['step_collision_events']} / FN {frame['step_false_negative_events']}\n"
        f"cum events {frame['cumulative_collision_events']} / FN {frame['cumulative_false_negative_events']}\n"
        f"cum T{cumulative['TP']} P{cumulative['FP']} N{cumulative['TN']} F{cumulative['FN']}\n"
        f"altered {altered}"
    )
    sidebar_x = sidebar_left + round(4 * scale)
    sidebar_y = plot_top + round(4 * scale)
    draw.multiline_text(
        (sidebar_x, sidebar_y),
        stats,
        font=stats_font,
        fill="#17202a",
        spacing=max(1, round(scale)),
    )
    stats_bbox = draw.multiline_textbbox(
        (sidebar_x, sidebar_y),
        stats,
        font=stats_font,
        spacing=max(1, round(scale)),
    )
    table_y = stats_bbox[3] + round(8 * scale)
    draw.line(
        (sidebar_x, table_y - round(3 * scale), sidebar_right - round(3 * scale), table_y - round(3 * scale)),
        fill="#aab7b8",
        width=1,
    )
    draw.text(
        (sidebar_x, table_y),
        "non-TN: ID  p  P/Y class",
        font=label_font,
        fill="#566573",
    )
    row_height = max(10, round(13 * scale))
    table_y += row_height
    non_tn_rows = sorted(
        (row for row in frame["agents"] if row["outcome"] != "TN"),
        key=lambda item: int(item["agent_id"]),
    )
    if not non_tn_rows:
        draw.text(
            (sidebar_x, table_y),
            "none",
            font=label_font,
            fill="#566573",
        )
    for row in non_tn_rows:
        color = OUTCOME_COLORS[row["outcome"]]
        swatch = max(5, round(7 * scale))
        draw.rectangle(
            (sidebar_x, table_y + scale, sidebar_x + swatch, table_y + scale + swatch),
            fill=color,
            outline="#17202a",
            width=1,
        )
        decision = (
            f"A{int(row['agent_id']):<2} {float(row['probability']):.2f}  "
            f"{int(row['prediction'])}/{int(row['true_endpoint_label'])}  {row['outcome']}"
        )
        draw.text(
            (sidebar_x + swatch + round(3 * scale), table_y),
            decision,
            font=label_font,
            fill="#17202a",
        )
        table_y += row_height


def render_comparison_frame(
    baseline_trace: Dict[str, object],
    candidate_trace: Dict[str, object],
    frame_index: int,
    baseline_title: str = "Baseline checkpoint (legacy behavior)",
    candidate_title: str = "Calibrated 4-head raw7",
    comparison_title: Optional[str] = None,
    audit_note: Optional[str] = None,
    dpi: int = 90,
) -> Image.Image:
    """Render one synchronized comparison frame as an in-memory RGB image."""

    scale = max(0.65, float(dpi) / 90.0)
    width, height = round(1280 * scale), round(720 * scale)
    image = Image.new("RGB", (width, height), "#f4f6f7")
    draw = ImageDraw.Draw(image)
    header = round(75 * scale)
    footer = round(70 * scale)
    margin = round(20 * scale)
    gap = round(18 * scale)
    panel_width = (width - 2 * margin - gap) // 2

    if comparison_title is None:
        comparison_title = (
            "Goal-motion checker: independent closed-loop decisions vs exact "
            "executed endpoint labels"
        )
    if audit_note is None:
        audit_note = (
            "Predictions drive repair; exact endpoint labels are audit-only and "
            "never enter model inputs."
        )
    heading_font = _font(max(12, round(17 * scale)), bold=True)
    sub_font = _font(max(9, round(11 * scale)))
    heading = f"{comparison_title} (seed {baseline_trace['seed']})"
    heading_bbox = draw.textbbox((0, 0), heading, font=heading_font)
    draw.text(
        ((width - (heading_bbox[2] - heading_bbox[0])) / 2, round(8 * scale)),
        heading,
        font=heading_font,
        fill="#17202a",
    )
    subtitle = "map = agent ID; sidebar = probability, prediction/label, outcome for non-TN decisions"
    subtitle_bbox = draw.textbbox((0, 0), subtitle, font=sub_font)
    draw.text(
        ((width - (subtitle_bbox[2] - subtitle_bbox[0])) / 2, round(36 * scale)),
        subtitle,
        font=sub_font,
        fill="#566573",
    )

    first_box = (margin, header, margin + panel_width, height - footer)
    second_left = margin + panel_width + gap
    second_box = (second_left, header, second_left + panel_width, height - footer)
    _draw_panel(image, baseline_trace, frame_index, baseline_title, first_box, scale)
    _draw_panel(image, candidate_trace, frame_index, candidate_title, second_box, scale)

    legend_font = _font(max(9, round(10 * scale)))
    legend_y = height - round(50 * scale)
    items = [
        ("TP", OUTCOME_COLORS["TP"]),
        ("FP", OUTCOME_COLORS["FP"]),
        ("TN", OUTCOME_COLORS["TN"]),
        ("FN", OUTCOME_COLORS["FN"]),
    ]
    x = round(155 * scale)
    for label, color in items:
        size = round(12 * scale)
        draw.rectangle((x, legend_y, x + size, legend_y + size), fill=color, outline="#17202a")
        draw.text((x + size + 4 * scale, legend_y - scale), label, font=legend_font, fill="#17202a")
        x += round(58 * scale)
    _dashed_line(draw, (x, legend_y + 6 * scale), (x + 35 * scale, legend_y + 6 * scale), "#7f8c8d", max(1, round(scale)))
    draw.text((x + 40 * scale, legend_y - scale), "original proposal", font=legend_font, fill="#17202a")
    x += round(175 * scale)
    _arrow(draw, (x, legend_y + 6 * scale), (x + 35 * scale, legend_y + 6 * scale), "#17202a", max(1, round(scale)))
    draw.text((x + 40 * scale, legend_y - scale), "executed after repair", font=legend_font, fill="#17202a")
    x += round(205 * scale)
    _dashed_line(draw, (x, legend_y + 6 * scale), (x + 35 * scale, legend_y + 6 * scale), "#c0392b", max(1, round(scale)), dash=3 * scale, gap=3 * scale)
    draw.text((x + 40 * scale, legend_y - scale), "exact collision pair", font=legend_font, fill="#17202a")

    note_bbox = draw.textbbox((0, 0), audit_note, font=sub_font)
    draw.text(
        ((width - (note_bbox[2] - note_bbox[0])) / 2, height - round(24 * scale)),
        audit_note,
        font=sub_font,
        fill="#34495e",
    )
    return image


def render_comparison_gif(
    baseline_trace: Dict[str, object],
    candidate_trace: Dict[str, object],
    output: Path,
    fps: float = 3.0,
    dpi: int = 90,
    baseline_title: str = "Baseline checkpoint (legacy behavior)",
    candidate_title: str = "Calibrated 4-head raw7",
    comparison_title: Optional[str] = None,
    audit_note: Optional[str] = None,
) -> Path:
    """Render two independently controlled traces into one synchronized GIF."""

    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if not baseline_trace["frames"] or not candidate_trace["frames"]:
        raise ValueError("Both traces must contain at least one frame")
    output = resolve_experiment_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = max(len(baseline_trace["frames"]), len(candidate_trace["frames"]))
    frames = [
        render_comparison_frame(
            baseline_trace,
            candidate_trace,
            frame_index,
            baseline_title=baseline_title,
            candidate_title=candidate_title,
            comparison_title=comparison_title,
            audit_note=audit_note,
            dpi=dpi,
        )
        for frame_index in range(frame_count)
    ]
    duration = max(1, round(1000.0 / fps))
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return output


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Animate baseline and calibrated multi-head goal-motion episodes "
            "against exact post-execution endpoint labels."
        )
    )
    parser.add_argument("--baseline", type=Path, default=LEGACY_CHECKPOINT)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--baseline-threshold", type=float)
    parser.add_argument("--candidate-threshold", type=float)
    parser.add_argument("--max-timesteps", type=int, default=180)
    parser.add_argument("--max-repair-attempts", type=int, default=5)
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--controlled-output",
        type=Path,
        help="Controlled GIF on the candidate/MH4 trajectory.",
    )
    parser.add_argument(
        "--baseline-actions-output",
        type=Path,
        help="Controlled GIF on the baseline trajectory.",
    )
    parser.add_argument("--preview-output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    parser.add_argument(
        "--reuse-trace",
        type=Path,
        help="Reuse baseline/candidate traces from a prior comparison JSON.",
    )
    parser.add_argument(
        "--trace-only",
        action="store_true",
        help="Record the exact traces without rendering GIFs.",
    )
    parser.add_argument(
        "--skip-controlled",
        action="store_true",
        help="Skip the same-state/same-action controlled comparison.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ANIMATION_DIR.mkdir(parents=True, exist_ok=True)
    if args.reuse_trace is not None:
        reuse_path = resolve_experiment_output(args.reuse_trace)
        reused = json.loads(reuse_path.read_text(encoding="utf-8"))
        baseline_trace = reused["baseline"]
        candidate_trace = reused["candidate"]
        args.seed = int(reused["seed"])
    else:
        baseline_trace = collect_episode_trace(
            checkpoint=args.baseline,
            seed=args.seed,
            threshold=args.baseline_threshold,
            max_timesteps=args.max_timesteps,
            max_repair_attempts=args.max_repair_attempts,
        )
        candidate_trace = collect_episode_trace(
            checkpoint=args.candidate,
            seed=args.seed,
            threshold=args.candidate_threshold,
            max_timesteps=args.max_timesteps,
            max_repair_attempts=args.max_repair_attempts,
        )

    controlled = None
    candidate_action_control = None
    baseline_action_control = None
    if not args.skip_controlled:
        candidate_action_control = _build_controlled_comparison(
            args.baseline,
            args.candidate,
            candidate_trace,
            args.baseline_threshold,
            args.candidate_threshold,
        )
        baseline_action_control = _build_controlled_comparison(
            args.baseline,
            args.candidate,
            baseline_trace,
            args.baseline_threshold,
            args.candidate_threshold,
        )
        controlled = {
            "candidate_trajectory": {
                "action_source": "candidate_final_executed_actions",
                "baseline_evaluation": candidate_action_control[
                    "baseline_evaluation"
                ],
                "candidate_evaluation": candidate_action_control[
                    "candidate_evaluation"
                ],
            },
            "baseline_trajectory": {
                "action_source": "baseline_final_executed_actions",
                "baseline_evaluation": baseline_action_control[
                    "baseline_evaluation"
                ],
                "candidate_evaluation": baseline_action_control[
                    "candidate_evaluation"
                ],
            },
        }

    trace_output = _resolve_output(
        args.trace_output,
        f"seed{args.seed}_baseline_vs_mh4_trace.json",
    )
    comparison = {
        "schema": "goal_motion_animation_comparison_v1",
        "seed": args.seed,
        "baseline": baseline_trace,
        "candidate": candidate_trace,
        "controlled_same_actions": controlled,
    }
    trace_output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    result = {
        "seed": args.seed,
        "baseline_summary": baseline_trace["summary"],
        "candidate_summary": candidate_trace["summary"],
        "trace": str(trace_output.relative_to(EXPERIMENT_DIR)),
    }
    if controlled is not None:
        result["controlled_candidate_trajectory"] = {
            "baseline": controlled["candidate_trajectory"][
                "baseline_evaluation"
            ]["summary"],
            "candidate": controlled["candidate_trajectory"][
                "candidate_evaluation"
            ]["summary"],
        }
        result["controlled_baseline_trajectory"] = {
            "baseline": controlled["baseline_trajectory"][
                "baseline_evaluation"
            ]["summary"],
            "candidate": controlled["baseline_trajectory"][
                "candidate_evaluation"
            ]["summary"],
        }

    if not args.trace_only:
        output = _resolve_output(
            args.output,
            f"seed{args.seed}_baseline_vs_mh4.gif",
        )
        render_comparison_gif(
            baseline_trace,
            candidate_trace,
            output,
            fps=args.fps,
            dpi=args.dpi,
        )
        result["animation"] = str(output.relative_to(EXPERIMENT_DIR))
        if controlled is not None:
            controlled_output = _resolve_output(
                args.controlled_output,
                f"seed{args.seed}_candidate_actions_baseline_vs_mh4.gif",
            )
            render_comparison_gif(
                candidate_action_control["baseline_trace"],
                candidate_action_control["candidate_trace"],
                controlled_output,
                fps=args.fps,
                dpi=args.dpi,
                baseline_title="Baseline scoring MH4 actions",
                candidate_title="MH4 scoring identical actions",
                comparison_title=(
                    "Controlled comparison: both models score the identical "
                    "state and executed action"
                ),
                audit_note=(
                    "Both panels replay the calibrated controller's exact trajectory; "
                    "only model scores differ. Endpoint labels are audit-only."
                ),
            )
            result["controlled_animation"] = str(
                controlled_output.relative_to(EXPERIMENT_DIR)
            )
            baseline_actions_output = _resolve_output(
                args.baseline_actions_output,
                f"seed{args.seed}_baseline_actions_baseline_vs_mh4.gif",
            )
            render_comparison_gif(
                baseline_action_control["baseline_trace"],
                baseline_action_control["candidate_trace"],
                baseline_actions_output,
                fps=args.fps,
                dpi=args.dpi,
                baseline_title="Baseline scoring its executed actions",
                candidate_title="MH4 scoring identical baseline actions",
                comparison_title=(
                    "Controlled comparison on baseline trajectory: both models "
                    "score the identical state and executed action"
                ),
                audit_note=(
                    "Both panels replay the baseline controller's exact trajectory; "
                    "only model scores differ. Endpoint labels are audit-only."
                ),
            )
            result["baseline_actions_controlled_animation"] = str(
                baseline_actions_output.relative_to(EXPERIMENT_DIR)
            )

            preview_index = _representative_frame_index(baseline_trace)
            preview_output = _resolve_output(
                args.preview_output,
                f"seed{args.seed}_baseline_actions_preview_step{preview_index + 1}.png",
            )
            preview = render_comparison_frame(
                baseline_action_control["baseline_trace"],
                baseline_action_control["candidate_trace"],
                preview_index,
                baseline_title="Baseline scoring its executed actions",
                candidate_title="MH4 scoring identical baseline actions",
                comparison_title=(
                    "Controlled comparison on baseline trajectory: both models "
                    "score the identical state and executed action"
                ),
                audit_note=(
                    "Both panels replay the baseline controller's exact trajectory; "
                    "only model scores differ. Endpoint labels are audit-only."
                ),
                dpi=args.dpi,
            )
            preview.save(preview_output)
            result["preview"] = str(preview_output.relative_to(EXPERIMENT_DIR))
            result["preview_timestep"] = preview_index + 1

    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
