"""Run-scoped paths, atomic JSON writes, and source identity metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .config import (
    BEST_CHECKPOINT,
    PACKAGE_ROOT,
    TRAINING_REPORT,
    TRAINING_RUNS_DIR,
    TUNING_REPORT,
    portable_path,
    sha256_file,
)


@dataclass(frozen=True)
class RunArtifactPaths:
    run_id: str
    directory: Path
    tuning: Path
    training: Path
    manifest: Path
    canonical: bool


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-._")
    return cleaned or "run"


def run_artifact_paths(
    checkpoint: Path,
    *,
    profile: str,
    seed: int,
) -> RunArtifactPaths:
    """Derive stable report paths without aliasing distinct checkpoint paths."""

    checkpoint = Path(checkpoint)
    path_digest = hashlib.sha256(
        str(checkpoint.resolve()).encode("utf-8")
    ).hexdigest()[:10]
    run_id = "__".join(
        (
            _safe_component(checkpoint.stem),
            _safe_component(profile),
            f"seed{int(seed)}",
            path_digest,
        )
    )
    directory = TRAINING_RUNS_DIR / run_id
    return RunArtifactPaths(
        run_id=run_id,
        directory=directory,
        tuning=directory / "tuning.json",
        training=directory / "training.json",
        manifest=directory / "manifest.json",
        canonical=checkpoint.resolve() == BEST_CHECKPOINT.resolve(),
    )


def preflight_run_outputs(
    checkpoint: Path,
    paths: RunArtifactPaths,
    *,
    force: bool,
) -> None:
    existing = [
        path
        for path in (
            Path(checkpoint),
            paths.tuning,
            paths.training,
            paths.manifest,
        )
        if path.exists()
    ]
    if existing and not force:
        rendered = ", ".join(portable_path(path) or str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing run artifacts: {rendered}; "
            "pass --force"
        )
    paths.directory.mkdir(parents=True, exist_ok=True)


def write_json_atomic(payload: object, path: Path) -> Path:
    """Replace one JSON file atomically within its destination directory."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            json.dump(payload, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, output)
        temporary_name = None
        descriptor = os.open(str(output.parent), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return output


def publish_canonical_report_aliases(
    *,
    paths: RunArtifactPaths,
    tuning_payload: Mapping[str, object],
    training_payload: Mapping[str, object],
) -> None:
    """Publish aliases only for a successfully promoted default checkpoint."""

    if not paths.canonical:
        return
    if training_payload.get("promotion_status") != "promoted":
        raise ValueError(
            "Canonical report aliases require a promoted default checkpoint"
        )
    write_json_atomic(dict(tuning_payload), TUNING_REPORT)
    write_json_atomic(dict(training_payload), TRAINING_REPORT)


def source_identity() -> dict[str, object]:
    """Hash package source files so seeds remain meaningful after code changes."""

    files = sorted(PACKAGE_ROOT.glob("*.py"))
    return {
        "identity": "sha256_of_package_python_sources",
        "files": {
            portable_path(path) or str(path): sha256_file(path)
            for path in files
        },
    }


__all__ = [
    "RunArtifactPaths",
    "preflight_run_outputs",
    "publish_canonical_report_aliases",
    "run_artifact_paths",
    "source_identity",
    "write_json_atomic",
]
