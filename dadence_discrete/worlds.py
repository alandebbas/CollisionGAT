"""Strict immutable loading for the 300 supplied binary PNG worlds."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import DATA_ROOT, DIVISIONS, LOADER_VERSION, VALID_WORLD_SIZES
from .grid import Cell


PIXEL_VALUES = frozenset((0, 255))
_RANGE_PATTERN = re.compile(r"^(?P<start>\d+)-(?P<end>\d+)$")
_DUNGEON_PATTERN = re.compile(r"^dungeon_(?P<index>\d+)\.png$")


@dataclass(frozen=True, slots=True)
class WorldMetadata:
    world_id: str
    division: str
    division_index: int
    range_label: str
    range_start: int
    range_end: int
    dungeon_index: int
    size: int
    sha256: str
    file_size_bytes: int
    free_cell_count: int
    obstacle_cell_count: int
    loader_version: str = LOADER_VERSION
    coordinate_convention: str = "cell_xy_equals_png_column_row"
    pixel_contract: str = "black_0_blocked_white_255_free"

    @property
    def free_fraction(self) -> float:
        return self.free_cell_count / float(self.size * self.size)

    def as_dict(self) -> dict[str, object]:
        return {
            "world_id": self.world_id,
            "division": self.division,
            "division_index": self.division_index,
            "range_label": self.range_label,
            "range_start": self.range_start,
            "range_end": self.range_end,
            "dungeon_index": self.dungeon_index,
            "size": self.size,
            "sha256": self.sha256,
            "file_size_bytes": self.file_size_bytes,
            "free_cell_count": self.free_cell_count,
            "obstacle_cell_count": self.obstacle_cell_count,
            "free_fraction": self.free_fraction,
            "loader_version": self.loader_version,
            "coordinate_convention": self.coordinate_convention,
            "pixel_contract": self.pixel_contract,
        }


@dataclass(frozen=True, slots=True)
class TrueWorld:
    metadata: WorldMetadata
    free_cells: frozenset[Cell]
    obstacle_cells: frozenset[Cell]

    @property
    def world_id(self) -> str:
        return self.metadata.world_id

    @property
    def name(self) -> str:
        return self.world_id

    @property
    def size(self) -> int:
        return self.metadata.size

    @property
    def sha256(self) -> str:
        return self.metadata.sha256

    @property
    def source_sha256(self) -> str:
        return self.sha256

    @property
    def relative_path(self) -> str:
        return self.world_id

    @property
    def blocked_cells(self) -> frozenset[Cell]:
        return self.obstacle_cells

    def validate(self) -> None:
        if self.size not in VALID_WORLD_SIZES:
            raise ValueError(f"unsupported world size: {self.size}")
        if self.free_cells & self.obstacle_cells:
            raise ValueError("free and obstacle cells overlap")
        universe_size = self.size * self.size
        if len(self.free_cells) + len(self.obstacle_cells) != universe_size:
            raise ValueError("world cells do not cover the full square")
        if len(self.free_cells) != self.metadata.free_cell_count:
            raise ValueError("free-cell count differs from metadata")
        if len(self.obstacle_cells) != self.metadata.obstacle_cell_count:
            raise ValueError("obstacle-cell count differs from metadata")
        boundary = frozenset(
            {(x, 0) for x in range(self.size)}
            | {(x, self.size - 1) for x in range(self.size)}
            | {(0, y) for y in range(self.size)}
            | {(self.size - 1, y) for y in range(self.size)}
        )
        if not boundary <= self.obstacle_cells:
            raise ValueError("world boundary must be entirely blocked")
        graph = build_free_graph(self)
        if graph.number_of_nodes() != len(self.free_cells):
            raise ValueError("free graph lost one or more cells")
        if not nx.is_connected(graph):
            raise ValueError("free cells must form one connected component")


def _cell_order(cell: Cell) -> tuple[int, int]:
    return cell[1], cell[0]


def build_free_graph(world: TrueWorld) -> nx.Graph:
    graph = nx.Graph()
    ordered = sorted(world.free_cells, key=_cell_order)
    graph.add_nodes_from(ordered)
    for x, y in ordered:
        right = (x + 1, y)
        down = (x, y + 1)
        if right in world.free_cells:
            graph.add_edge((x, y), right)
        if down in world.free_cells:
            graph.add_edge((x, y), down)
    return graph


def _path_metadata(
    source: Path,
    root: Path,
) -> tuple[str, str, int, str, int, int, int]:
    try:
        relative = source.relative_to(root)
    except ValueError as error:
        raise ValueError("PNG must be contained by the dataset root") from error
    if len(relative.parts) != 3:
        raise ValueError(
            "expected <division>/<range>/dungeon_<integer>.png"
        )
    division, range_label, filename = relative.parts
    if division not in DIVISIONS:
        raise ValueError(f"unsupported division: {division}")
    range_match = _RANGE_PATTERN.fullmatch(range_label)
    dungeon_match = _DUNGEON_PATTERN.fullmatch(filename)
    if range_match is None or dungeon_match is None:
        raise ValueError(f"invalid true-world path: {relative.as_posix()}")
    start = int(range_match.group("start"))
    end = int(range_match.group("end"))
    if end < start:
        raise ValueError("range directory is descending")
    return (
        relative.as_posix(),
        division,
        int(division.rsplit("_", 1)[1]),
        range_label,
        start,
        end,
        int(dungeon_match.group("index")),
    )


def load_world(
    path: Path | str,
    *,
    dataset_root: Path | str = DATA_ROOT,
) -> TrueWorld:
    root = Path(dataset_root).expanduser().resolve(strict=True)
    candidate = Path(path).expanduser()
    source = (
        candidate.resolve(strict=True)
        if candidate.is_absolute()
        else (root / candidate).resolve(strict=True)
    )
    if not source.is_file():
        raise ValueError(f"world source is not a file: {source}")
    (
        world_id,
        division,
        division_index,
        range_label,
        range_start,
        range_end,
        dungeon_index,
    ) = _path_metadata(source, root)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"{world_id} must be a grayscale PNG")
            image.load()
            width, height = image.size
            pixels = np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"could not decode {world_id}") from error
    if width != height or width not in VALID_WORLD_SIZES:
        raise ValueError(
            f"{world_id} must have a supported square size, got "
            f"{width}x{height}"
        )
    values = frozenset(int(value) for value in np.unique(pixels))
    if values != PIXEL_VALUES:
        raise ValueError(
            f"{world_id} must use only black and white pixels"
        )
    if (
        np.any(pixels[0, :] != 0)
        or np.any(pixels[-1, :] != 0)
        or np.any(pixels[:, 0] != 0)
        or np.any(pixels[:, -1] != 0)
    ):
        raise ValueError(f"{world_id} has a non-black boundary")
    free = frozenset(
        (int(column), int(row))
        for row, column in np.argwhere(pixels == 255)
    )
    obstacles = frozenset(
        (int(column), int(row))
        for row, column in np.argwhere(pixels == 0)
    )
    world = TrueWorld(
        metadata=WorldMetadata(
            world_id=world_id,
            division=division,
            division_index=division_index,
            range_label=range_label,
            range_start=range_start,
            range_end=range_end,
            dungeon_index=dungeon_index,
            size=width,
            sha256=digest,
            file_size_bytes=len(raw),
            free_cell_count=len(free),
            obstacle_cell_count=len(obstacles),
        ),
        free_cells=free,
        obstacle_cells=obstacles,
    )
    world.validate()
    return world


def load_world_by_id(
    world_id: str,
    *,
    root: Path | str = DATA_ROOT,
) -> TrueWorld:
    identifier = Path(world_id)
    if (
        not world_id
        or identifier.is_absolute()
        or ".." in identifier.parts
    ):
        raise ValueError("world_id must be a safe nonempty relative path")
    return load_world(identifier, dataset_root=root)


def discover_world_paths(
    root: Path | str = DATA_ROOT,
) -> tuple[Path, ...]:
    source_root = Path(root).expanduser().resolve(strict=True)
    paths: list[Path] = []
    for division in DIVISIONS:
        directory = source_root / division
        if not directory.is_dir():
            raise FileNotFoundError(f"missing division: {directory}")
        paths.extend(directory.rglob("*.png"))
    paths.sort(
        key=lambda path: (
            _path_metadata(path, source_root)[2],
            _path_metadata(path, source_root)[4],
            _path_metadata(path, source_root)[6],
            path.as_posix(),
        )
    )
    if len(paths) != 180:
        raise ValueError(
            f"expected 180 PNGs in divisions 1–3, found {len(paths)}"
        )
    return tuple(paths)


def discover_worlds(
    root: Path | str = DATA_ROOT,
) -> tuple[TrueWorld, ...]:
    source_root = Path(root).expanduser().resolve(strict=True)
    worlds_list: list[TrueWorld] = []
    for path in discover_world_paths(source_root):
        with Image.open(path) as image:
            width, height = image.size
        # Division 3 contains eight 250x250 sources. They are deliberately
        # ineligible because the promoted GAT was trained through size 100.
        relative_parts = path.relative_to(source_root).parts
        if (
            relative_parts[0] == "divided_world_3"
            and width == height == 250
        ):
            continue
        worlds_list.append(load_world(path, dataset_root=source_root))
    worlds = tuple(worlds_list)
    if len(worlds) != 172:
        raise ValueError(
            f"expected 172 in-range sources in divisions 1–3, found "
            f"{len(worlds)}"
        )
    identifiers = [world.world_id for world in worlds]
    hashes = [world.sha256 for world in worlds]
    if len(set(identifiers)) != len(worlds):
        raise ValueError("world IDs are not unique")
    if len(set(hashes)) != len(worlds):
        raise ValueError("world source hashes are not unique")
    return worlds


__all__ = [
    "TrueWorld",
    "WorldMetadata",
    "build_free_graph",
    "discover_world_paths",
    "discover_worlds",
    "load_world",
    "load_world_by_id",
]
