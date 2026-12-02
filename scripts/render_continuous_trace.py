#!/usr/bin/env python3
"""Render an auditable continuous-benchmark trace as a GIF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PALETTE = (
    "#2478B5",
    "#F28E2B",
    "#59A14F",
    "#E15759",
    "#B07AA1",
    "#76B7B2",
    "#EDC948",
    "#FF9DA7",
    "#9C755F",
    "#4E79A7",
    "#86BCB6",
    "#D37295",
    "#FABFD2",
)


def _load(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _episode(manifest: dict[str, object], episode_id: str) -> dict[str, object]:
    for record in manifest["episodes"]:
        if record["episode_id"] == episode_id:
            return record
    raise ValueError(f"episode {episode_id!r} is absent from the manifest")


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(
    manifest_path: Path,
    result_path: Path,
    output_path: Path,
    *,
    frame_stride: int = 1,
    duration_ms: int = 110,
) -> None:
    manifest = _load(manifest_path)
    result = _load(result_path)
    episode_id = str(result["episode_id"])
    scenario = _episode(manifest, episode_id)
    frames = result.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("result does not contain retained animation frames")

    world_size = float(scenario["world_size"])
    width = 820
    title_height = 68
    footer_height = 50
    margin = 20
    map_size = width - 2 * margin
    height = title_height + map_size + footer_height
    scale = map_size / world_size
    title_font = _font(25, bold=True)
    body_font = _font(17)
    tiny_font = _font(13, bold=True)

    def xy(point: list[float] | tuple[float, float]) -> tuple[float, float]:
        return (
            margin + float(point[0]) * scale,
            title_height + float(point[1]) * scale,
        )

    background = Image.new("RGB", (width, height), "#F7F8FA")
    static = ImageDraw.Draw(background)
    static.rectangle(
        (margin, title_height, margin + map_size, title_height + map_size),
        fill="#FFFFFF",
        outline="#263238",
        width=2,
    )

    if "obstacle_cells" in scenario:
        for cell in scenario["obstacle_cells"]:
            x0, y0 = xy(cell)
            static.rectangle(
                (x0, y0, x0 + scale + 0.5, y0 + scale + 0.5),
                fill="#30343B",
            )
    else:
        for obstacle in scenario.get("obstacles", []):
            cx, cy = obstacle["center"]
            half = float(obstacle["half_size"])
            x0, y0 = xy((cx - half, cy - half))
            x1, y1 = xy((cx + half, cy + half))
            static.rectangle((x0, y0, x1, y1), fill="#3B4048")

    for agent_id, route in scenario["planned_waypoints"].items():
        color = PALETTE[int(agent_id) % len(PALETTE)]
        points = [xy(point) for point in route]
        if len(points) > 1:
            static.line(points, fill=color, width=2)

    for goal in scenario["goals"]:
        gx, gy = xy(goal)
        radius = max(5.0, scale * 0.28)
        static.ellipse(
            (gx - radius, gy - radius, gx + radius, gy + radius),
            fill="#B8E3B0",
            outline="#18863A",
            width=3,
        )
        static.line((gx - radius, gy, gx + radius, gy), fill="#18863A", width=2)
        static.line((gx, gy - radius, gx, gy + radius), fill="#18863A", width=2)

    positions_history: dict[int, list[list[float]]] = {
        index: [list(point)] for index, point in enumerate(scenario["starts"])
    }
    arrived: set[int] = set()
    selected_indices = list(range(0, len(frames), max(frame_stride, 1)))
    if selected_indices[-1] != len(frames) - 1:
        selected_indices.append(len(frames) - 1)
    rendered: list[Image.Image] = []

    for frame_index, frame in enumerate(frames):
        for key, point in frame["positions_after"].items():
            positions_history[int(key)].append(point)
        arrived.update(int(value) for value in frame.get("arrived_ids", []))
        if frame_index not in selected_indices:
            continue

        image = background.copy()
        draw = ImageDraw.Draw(image)
        timestep = int(frame["timestep"])
        held = {int(value) for value in frame.get("held_ids", [])}
        moved = {int(value) for value in frame.get("moved_ids", [])}
        active = {int(value) for value in frame.get("active_before", [])}

        draw.text(
            (margin, 14),
            "Continuous CollisionGAT guard",
            font=title_font,
            fill="#17212B",
        )
        status = (
            f"t={timestep:03d}   active={len(active)}   "
            f"moved={len(moved)}   held={len(held)}   arrived={len(arrived)}"
        )
        draw.text((margin, 43), status, font=body_font, fill="#48545F")

        for agent_id, trail in positions_history.items():
            color = PALETTE[agent_id % len(PALETTE)]
            points = [xy(point) for point in trail]
            if len(points) > 1:
                draw.line(points, fill=color, width=4)

        positions = {
            int(key): point for key, point in frame["positions_after"].items()
        }
        radii = scenario["agent_radii"]
        for agent_id, point in positions.items():
            px, py = xy(point)
            radius = max(7.0, float(radii[agent_id]) * scale)
            color = PALETTE[agent_id % len(PALETTE)]
            if agent_id in arrived and agent_id not in active:
                color = "#AAB2B9"
            draw.ellipse(
                (px - radius, py - radius, px + radius, py + radius),
                fill=color,
                outline="#FFFFFF",
                width=2,
            )
            if agent_id in held:
                draw.ellipse(
                    (
                        px - radius - 4,
                        py - radius - 4,
                        px + radius + 4,
                        py + radius + 4,
                    ),
                    outline="#D62728",
                    width=4,
                )
            label = str(agent_id)
            box = draw.textbbox((0, 0), label, font=tiny_font)
            draw.text(
                (px - (box[2] - box[0]) / 2, py - (box[3] - box[1]) / 2 - 1),
                label,
                font=tiny_font,
                fill="#FFFFFF",
            )

        legend_y = title_height + map_size + 13
        draw.ellipse((margin, legend_y, margin + 16, legend_y + 16), fill="#2478B5")
        draw.text((margin + 24, legend_y - 2), "agent / actual trail", font=body_font, fill="#263238")
        draw.ellipse((270, legend_y - 3, 294, legend_y + 21), outline="#D62728", width=4)
        draw.text((302, legend_y - 2), "held by GAT", font=body_font, fill="#263238")
        draw.text((510, legend_y - 2), "thin line: planned route", font=body_font, fill="#263238")
        rendered.append(image)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered[0].save(
        output_path,
        save_all=True,
        append_images=rendered[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )
    print(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--duration-ms", type=int, default=110)
    args = parser.parse_args()
    render(
        args.manifest,
        args.result,
        args.output,
        frame_stride=args.frame_stride,
        duration_ms=args.duration_ms,
    )


if __name__ == "__main__":
    main()
