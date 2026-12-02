"""Constants and paths for the isolated raw-five discrete experiment."""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = ROOT / "outputs" / "grid_pretraining"
CHECKPOINT_DIR = ARTIFACT_ROOT / "checkpoints"
TRAINING_DIR = ARTIFACT_ROOT / "training"
TRAINING_RUNS_DIR = TRAINING_DIR / "runs"
TRACE_DIR = ARTIFACT_ROOT / "traces"
ANIMATION_DIR = ARTIFACT_ROOT / "animations"
MPLCONFIG_DIR = ARTIFACT_ROOT / ".mplconfig"
BEST_CHECKPOINT = CHECKPOINT_DIR / "mh4_raw5_discrete_best.pt"
PRETRAINED_CHECKPOINT = ROOT / "checkpoints" / "discrete_pretrained.pt"
TUNING_REPORT = TRAINING_DIR / "hyperparameter_tuning.json"
TRAINING_REPORT = TRAINING_DIR / "final_training_report.json"
DEMO_SUMMARY = ARTIFACT_ROOT / "demo_summary.json"

INPUT_DIM = 5
HIDDEN_DIM = 64
NUM_HEADS = 4
DROPOUT = 0.10
NODE_FEATURES = (
    "current_x",
    "current_y",
    "future_x",
    "future_y",
    "is_obstacle",
)
COORDINATE_PREPROCESSING = "fixed_grid_center_origin_v1"
GRAPH_CONTRACT = "raw5_discrete_sender_typed_views_v2"
DEFAULT_SEED = 20_260_723
DEFAULT_THRESHOLD = 0.50
INF = float("inf")
EPS = 1e-9


def ensure_artifact_dirs() -> None:
    for path in (
        ARTIFACT_ROOT,
        CHECKPOINT_DIR,
        TRAINING_DIR,
        TRAINING_RUNS_DIR,
        TRACE_DIR,
        ANIMATION_DIR,
        MPLCONFIG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def portable_path(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be one of: auto, cpu, cuda, mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable")
        return torch.device("mps")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


__all__ = [
    "ANIMATION_DIR",
    "ARTIFACT_ROOT",
    "BEST_CHECKPOINT",
    "CHECKPOINT_DIR",
    "COORDINATE_PREPROCESSING",
    "DEFAULT_SEED",
    "DEFAULT_THRESHOLD",
    "DEMO_SUMMARY",
    "DROPOUT",
    "EPS",
    "GRAPH_CONTRACT",
    "HIDDEN_DIM",
    "INF",
    "INPUT_DIM",
    "MPLCONFIG_DIR",
    "NODE_FEATURES",
    "NUM_HEADS",
    "PACKAGE_ROOT",
    "ROOT",
    "TRACE_DIR",
    "TRAINING_DIR",
    "TRAINING_RUNS_DIR",
    "TRAINING_REPORT",
    "TUNING_REPORT",
    "ensure_artifact_dirs",
    "portable_path",
    "resolve_device",
    "seed_everything",
    "sha256_file",
]
