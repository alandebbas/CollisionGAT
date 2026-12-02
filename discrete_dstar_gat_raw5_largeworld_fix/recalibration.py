"""Recalibrate a trained candidate without changing its learned weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch

from .checkpoint import load_scaled_checkpoint, save_scaled_checkpoint
from .config import (
    BEST_CHECKPOINT,
    OOD_INTERMEDIATE_SIZES,
    SAFETY_GATE_POLICY,
    TRAINING_REPORT,
)
from .dataset import scenario_fingerprint
from .training import (
    PROFILES,
    _atomic_json,
    _scenes,
    acceptance_gate,
    calibrate_thresholds,
    collect_predictions,
    evaluate_deployed_policy,
)


def _fingerprint_digest(scenes: Sequence[object]) -> tuple[str, set[str]]:
    fingerprints = {
        scenario_fingerprint(scene)  # type: ignore[arg-type]
        for scene in scenes
    }
    digest = hashlib.sha256(
        "\n".join(sorted(fingerprints)).encode("ascii")
    ).hexdigest()
    return digest, fingerprints


def recalibrate_existing_checkpoint(
    checkpoint: Path,
    *,
    report_path: Path = TRAINING_REPORT,
) -> dict[str, object]:
    """Freeze weights, refit thresholds, and repeat independent acceptance.

    The fixed logit safety margin was chosen after an engineering benchmark
    exposed false negatives from the former high thresholds.  The promotion
    decision below uses a new, independently seeded acceptance partition; the
    benchmark is not treated as a sealed test.  Learned weights never change.
    """

    device = torch.device("cpu")
    model, payload = load_scaled_checkpoint(
        checkpoint,
        device,
        require_promoted=False,
    )
    profile_payload = payload.get("training_profile")
    if not isinstance(profile_payload, dict):
        raise ValueError("candidate does not contain its training profile")
    profile_name = str(profile_payload.get("name"))
    if profile_name not in PROFILES:
        raise ValueError(f"unknown stored training profile: {profile_name}")
    profile = PROFILES[profile_name]
    seed = int(payload["training_seed"])

    calibration_scenes = _scenes(
        profile.calibration_scenarios,
        seed=seed + 1_003,
        split="calibration",
    )
    calibration_predictions = collect_predictions(
        model,
        calibration_scenes,
        device,
        batch_size=profile.batch_size,
    )
    thresholds, calibration = calibrate_thresholds(calibration_predictions)
    calibration_metrics = evaluate_deployed_policy(
        calibration_predictions,
        thresholds,
    )
    calibration_digest, calibration_fingerprints = _fingerprint_digest(
        calibration_scenes
    )

    postrepair_acceptance_count = profile.acceptance_scenarios * 2
    postrepair_test_count = profile.test_scenarios * 2
    postrepair_ood_count = profile.ood_scenarios * 2
    repair_revision = 2
    acceptance_seed = seed + 3_104
    test_seed = seed + 3_105
    intermediate_seed = seed + 3_106
    acceptance_scenes = _scenes(
        postrepair_acceptance_count,
        seed=acceptance_seed,
        split="acceptance",
    )
    acceptance_digest, acceptance_fingerprints = _fingerprint_digest(
        acceptance_scenes
    )
    overlap = calibration_fingerprints & acceptance_fingerprints
    if overlap:
        raise RuntimeError(
            "post-repair acceptance overlaps calibration scenarios"
        )
    acceptance_metrics = evaluate_deployed_policy(
        collect_predictions(
            model,
            acceptance_scenes,
            device,
            batch_size=profile.batch_size,
        ),
        thresholds,
    )
    acceptance = acceptance_gate(acceptance_metrics)
    safety_false_negatives = int(
        acceptance_metrics["deployed_policy"]["safety_gate"]["fn"]  # type: ignore[index]
    )
    zero_safety_false_negatives = safety_false_negatives == 0
    acceptance["postrepair_zero_safety_fn_check"] = {
        "required": 0,
        "observed": safety_false_negatives,
        "passed": zero_safety_false_negatives,
    }
    acceptance["passed"] = bool(
        acceptance["passed"] and zero_safety_false_negatives
    )
    promotion = {
        "passed": bool(calibration["passed"] and acceptance["passed"]),
        "calibration": calibration,
        "acceptance": acceptance,
        "acceptance_seed": acceptance_seed,
        "acceptance_scenarios": postrepair_acceptance_count,
        "acceptance_fingerprint_digest": acceptance_digest,
        "sealed_test_used_for_decision": False,
    }

    test_scenes = _scenes(
        postrepair_test_count,
        seed=test_seed,
        split="test",
    )
    test_metrics = evaluate_deployed_policy(
        collect_predictions(
            model,
            test_scenes,
            device,
            batch_size=profile.batch_size,
        ),
        thresholds,
    )
    intermediate_scenes = _scenes(
        postrepair_ood_count,
        seed=intermediate_seed,
        split="ood",
        sizes=OOD_INTERMEDIATE_SIZES,
    )
    intermediate_metrics = evaluate_deployed_policy(
        collect_predictions(
            model,
            intermediate_scenes,
            device,
            batch_size=profile.batch_size,
        ),
        thresholds,
    )

    metadata = dict(payload)
    metadata.pop("model_state_dict", None)
    metadata.update(
        {
            "decision_threshold": thresholds["full"],
            "threshold": thresholds["full"],
            "cause_thresholds": thresholds,
            "safety_gate_policy": SAFETY_GATE_POLICY,
            "promotion_gate": promotion,
            "threshold_calibration": calibration,
            "calibration_metrics": calibration_metrics,
            "acceptance_metrics": acceptance_metrics,
            "test_metrics": test_metrics,
            "ood_metrics": intermediate_metrics,
            "recalibration": {
                "weights_changed": False,
                "reason": (
                    "zero-FN anchors plus a fixed 3-logit margin and an "
                    "obstacle-only safety veto for mixed-attention suppression"
                ),
                "repair_revision": repair_revision,
                "engineering_benchmark_feedback_used_to_choose_policy": True,
                "benchmark_used_for_weight_training": False,
                "benchmark_used_as_acceptance_or_sealed_test": False,
                "calibration_seed": seed + 1_003,
                "calibration_scenarios": profile.calibration_scenarios,
                "calibration_fingerprint_digest": calibration_digest,
                "postrepair_acceptance_seed": acceptance_seed,
                "postrepair_acceptance_scenarios": (
                    postrepair_acceptance_count
                ),
                "postrepair_acceptance_fingerprint_digest": (
                    acceptance_digest
                ),
                "descriptive_test_seed": test_seed,
                "descriptive_test_scenarios": postrepair_test_count,
                "intermediate_ood_seed": intermediate_seed,
                "intermediate_ood_scenarios": postrepair_ood_count,
            },
        }
    )
    save_scaled_checkpoint(checkpoint, model, metadata)

    report: dict[str, object]
    if report_path.is_file():
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("training report must be a JSON object")
        report = loaded
    else:
        report = {}
    report.update(
        {
            "status": "promoted" if promotion["passed"] else "rejected",
            "thresholds": thresholds,
            "calibration": calibration,
            "calibration_metrics": calibration_metrics,
            "acceptance_metrics": acceptance_metrics,
            "promotion_gate": promotion,
            "sealed_test_metrics": test_metrics,
            "ood_intermediate_metrics": intermediate_metrics,
            "recalibration": metadata["recalibration"],
            "postrepair_split_seeds": {
                "acceptance": acceptance_seed,
                "descriptive_test": test_seed,
                "intermediate_ood": intermediate_seed,
            },
            "postrepair_split_counts": {
                "acceptance": postrepair_acceptance_count,
                "descriptive_test": postrepair_test_count,
                "intermediate_ood": postrepair_ood_count,
            },
        }
    )
    _atomic_json(report_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stratum-aware recalibration of frozen large-world weights."
    )
    parser.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=TRAINING_REPORT)
    args = parser.parse_args(argv)
    report = recalibrate_existing_checkpoint(
        args.checkpoint,
        report_path=args.report,
    )
    passed = bool(report["promotion_gate"]["passed"])  # type: ignore[index]
    print(
        f"promotion_passed={passed} checkpoint={args.checkpoint} "
        f"report={args.report}",
        flush=True,
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["recalibrate_existing_checkpoint"]
