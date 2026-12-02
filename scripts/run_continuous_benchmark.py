#!/usr/bin/env python3
"""Build and run the locked 50+50 continuous CollisionGAT benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dadence_collision_gat.continuous_benchmark.benchmark import (
    run_manifest,
    sha256_payload,
)
from dadence_collision_gat.continuous_benchmark.protocol import (
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    build_manifest,
    write_manifest,
)
from dadence_collision_gat.continuous_benchmark.simulation import (
    load_runtime_bundle,
)
from dadence_collision_gat.continuous_benchmark.swept_runtime import (
    LEGACY_PHYSICAL_EDGE_BROAD_PHASE,
    SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE,
    load_swept_runtime_bundle,
    load_swept_typed_runtime_bundle,
)
from dadence_collision_gat.deployment_swept_finetune.threshold_artifact import (
    load_typed_threshold_artifact,
)


DEFAULT_DATA_ROOT = Path(os.environ.get("TRUE_WORLD_DATA_ROOT", REPO_ROOT / "data"))
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "continuous_swept.pt"
DEFAULT_OUTPUT = (
    REPO_ROOT / "outputs" / "runs" / "continuous_waypoint_guard_100_v3"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze and run 50 waypoint-controlled synthetic-square and 50 "
            "Divided World 1 continuous episodes with the selective-hold guard."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="freeze and validate all scenarios without loading the model",
    )
    parser.add_argument(
        "--rebuild-manifest",
        action="store_true",
        help="recompute every frozen route and verify it matches an existing manifest",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=("synthetic_squares", "divided_world_1"),
        help="run only one suite; repeat to select both",
    )
    parser.add_argument(
        "--offset-per-suite",
        type=int,
        default=0,
        help="skip the first N locked episodes of each selected suite",
    )
    parser.add_argument(
        "--limit-per-suite",
        type=int,
        help="smoke-test only the first N locked episodes of each selected suite",
    )
    parser.add_argument(
        "--retain-trace-id",
        action="append",
        default=[],
        help="retain per-timestamp frames for this frozen episode ID",
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--typed-threshold-artifact",
        type=Path,
        help=(
            "calibration-only bounded-FN threshold artifact; valid only with "
            "--checkpoint-contract swept_typed_raw7"
        ),
    )
    parser.add_argument(
        "--checkpoint-contract",
        choices=("endpoint_raw7", "swept_raw7", "swept_typed_raw7"),
        default="swept_typed_raw7",
        help=(
            "runtime contract of --checkpoint; swept_raw7 uses the full sender "
            "view, while swept_typed_raw7 OR-fuses checkpoint-calibrated "
            "agent-only and obstacle-only views"
        ),
    )
    parser.add_argument(
        "--swept-aabb-broad-phase",
        action="store_true",
        help=(
            "opt into inclusive synchronous swept-AABB agent and obstacle "
            "edge filtering; valid only for swept checkpoints"
        ),
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="rerun episodes even when matching atomic result files exist",
    )
    args = parser.parse_args()
    if args.limit_per_suite is not None and args.limit_per_suite <= 0:
        parser.error("--limit-per-suite must be positive")
    if args.offset_per_suite < 0:
        parser.error("--offset-per-suite must be nonnegative")
    if args.checkpoint_contract == "swept_typed_raw7" and args.threshold is not None:
        parser.error(
            "--threshold cannot override the two checkpoint-calibrated typed "
            "view thresholds"
        )
    if (
        args.typed_threshold_artifact is not None
        and args.checkpoint_contract != "swept_typed_raw7"
    ):
        parser.error(
            "--typed-threshold-artifact requires --checkpoint-contract "
            "swept_typed_raw7"
        )
    if (
        args.swept_aabb_broad_phase
        and args.checkpoint_contract == "endpoint_raw7"
    ):
        parser.error(
            "--swept-aabb-broad-phase requires a swept checkpoint contract"
        )
    return args


def _freeze_manifest(args: argparse.Namespace) -> dict[str, object]:
    output = args.output_directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "selection_manifest.json"
    if destination.is_file() and not args.rebuild_manifest:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if str(existing.get("protocol_version")) not in SUPPORTED_PROTOCOL_VERSIONS:
            raise RuntimeError(
                "the output directory contains a different locked protocol; "
                "choose a new output directory"
            )
        recorded_contract = existing.get("checkpoint", {}).get(
            "runtime_contract"
        )
        if recorded_contract is None:
            if args.checkpoint_contract == "swept_typed_raw7":
                raise RuntimeError(
                    "the existing legacy manifest does not lock a typed runtime "
                    "contract; choose a new output directory"
                )
        elif str(recorded_contract) != args.checkpoint_contract:
            raise RuntimeError(
                "the selected checkpoint contract differs from the locked "
                "manifest; choose a new output directory"
            )
        recorded_aabb = bool(
            existing.get("checkpoint", {})
            .get("runtime_options", {})
            .get("swept_aabb_broad_phase", False)
        )
        selected_aabb = bool(
            getattr(args, "swept_aabb_broad_phase", False)
        )
        if recorded_aabb != selected_aabb:
            raise RuntimeError(
                "the selected swept-AABB broad phase differs from the "
                "locked manifest; choose a new output directory"
            )
        recorded_hash = str(existing["manifest_sha256"])
        unhashed = dict(existing)
        unhashed.pop("manifest_sha256", None)
        if sha256_payload(unhashed) != recorded_hash:
            raise RuntimeError(f"locked manifest hash is invalid: {destination}")
        digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        if digest != str(existing["checkpoint"]["sha256"]):
            raise RuntimeError(
                "the selected checkpoint differs from the locked manifest"
            )
        selected_artifact_path = getattr(
            args, "typed_threshold_artifact", None
        )
        recorded_artifact = existing["checkpoint"].get(
            "typed_threshold_artifact"
        )
        if (selected_artifact_path is None) != (recorded_artifact is None):
            raise RuntimeError(
                "the selected typed threshold artifact differs from the "
                "locked manifest"
            )
        if selected_artifact_path is not None:
            selected_artifact = load_typed_threshold_artifact(
                selected_artifact_path,
                expected_checkpoint_sha256=digest,
            ).manifest_lock()
            if selected_artifact != recorded_artifact:
                raise RuntimeError(
                    "the selected typed threshold artifact differs from the "
                    "locked manifest"
                )
        print(f"Verified existing locked manifest: {destination}", flush=True)
        return existing
    candidate = build_manifest(
        args.data_root,
        args.checkpoint,
        checkpoint_contract=args.checkpoint_contract,
        typed_threshold_artifact=getattr(
            args, "typed_threshold_artifact", None
        ),
        swept_aabb_broad_phase=bool(
            getattr(args, "swept_aabb_broad_phase", False)
        ),
    )
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing != candidate:
            raise RuntimeError(
                "selection_manifest.json already exists with different "
                "scenarios; choose a new output directory"
            )
        print(f"Verified existing locked manifest: {destination}", flush=True)
        return existing
    write_manifest(destination, candidate)
    print(
        f"Locked {len(candidate['episodes'])} scenarios before inference: "
        f"{destination}",
        flush=True,
    )
    print(f"Manifest SHA-256: {candidate['manifest_sha256']}", flush=True)
    return candidate


def _load_selected_runtime(args: argparse.Namespace):
    physical_edge_broad_phase = (
        SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
        if bool(getattr(args, "swept_aabb_broad_phase", False))
        else LEGACY_PHYSICAL_EDGE_BROAD_PHASE
    )
    if args.checkpoint_contract == "swept_typed_raw7":
        return load_swept_typed_runtime_bundle(
            args.checkpoint,
            threshold_artifact=getattr(
                args, "typed_threshold_artifact", None
            ),
            physical_edge_broad_phase=physical_edge_broad_phase,
        )
    if args.checkpoint_contract == "swept_raw7":
        return load_swept_runtime_bundle(
            args.checkpoint,
            threshold=args.threshold,
            physical_edge_broad_phase=physical_edge_broad_phase,
        )
    return load_runtime_bundle(
        args.checkpoint,
        threshold=args.threshold,
    )


def main() -> None:
    args = parse_args()
    manifest = _freeze_manifest(args)
    if args.manifest_only:
        return
    runtime_bundle = _load_selected_runtime(args)
    result = run_manifest(
        manifest,
        runtime_bundle,
        args.output_directory,
        suites=args.suite,
        offset_per_suite=args.offset_per_suite,
        limit_per_suite=args.limit_per_suite,
        retain_trace_ids=args.retain_trace_id,
        fail_fast=args.fail_fast,
        resume=not args.no_resume,
    )
    aggregate = result["aggregate"]
    print(
        "Finished: "
        f"safe complete={aggregate['completed_and_safe_episodes']}/"
        f"{aggregate['episodes']}, agents="
        f"{aggregate['agents_arrived']}/{aggregate['agents_total']}, "
        f"collision episodes={aggregate['collision_episodes']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
