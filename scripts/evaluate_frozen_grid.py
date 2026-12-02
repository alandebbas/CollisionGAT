"""Evaluate the frozen grid classifier on its independently seeded acceptance split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from dadence_discrete.config import CHECKPOINT_PATH, RUNTIME_CAUSE_THRESHOLDS
from discrete_dstar_gat_raw5_largeworld_fix.checkpoint import load_scaled_checkpoint
from discrete_dstar_gat_raw5_largeworld_fix.dataset import scenario_fingerprint
from discrete_dstar_gat_raw5_largeworld_fix.training import (
    _scenes,
    collect_predictions,
    evaluate_deployed_policy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cpu")
    model, checkpoint = load_scaled_checkpoint(CHECKPOINT_PATH, device)
    acceptance = checkpoint["promotion_gate"]
    scenarios = _scenes(
        acceptance["acceptance_scenarios"], seed=acceptance["acceptance_seed"],
        split="acceptance",
    )
    fingerprints = sorted({scenario_fingerprint(scene) for scene in scenarios})
    digest = hashlib.sha256("\n".join(fingerprints).encode("ascii")).hexdigest()
    if digest != acceptance["acceptance_fingerprint_digest"]:
        raise RuntimeError("The acceptance split differs from the frozen split")

    scores = collect_predictions(
        model, scenarios, device, batch_size=checkpoint["training_profile"]["batch_size"],
    )
    metrics = evaluate_deployed_policy(scores, RUNTIME_CAUSE_THRESHOLDS)
    report = {
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest(),
        "acceptance_seed": acceptance["acceptance_seed"],
        "scenario_fingerprint_sha256": digest,
        "joint_proposals": len(scenarios),
        "thresholds": RUNTIME_CAUSE_THRESHOLDS,
        "metrics": metrics["deployed_policy"]["safety_gate"],
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
