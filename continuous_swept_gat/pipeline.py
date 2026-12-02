"""End-to-end reproducible training, calibration, and sealed-test pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import VIEWS
from .data import DatasetBundle, build_two_stage_datasets, summarize_graphs
from .metrics import highest_zero_false_negative_threshold
from .model import SweptCollisionGAT, count_parameters
from .training import TrainingConfig, collect_outputs, evaluate, train_two_stage


@dataclass(frozen=True)
class ExperimentConfig:
    primitive_groups: int = 4000
    controller_groups: int = 2100
    proposals_per_controller_group: int = 3
    data_seed: int = 20260731
    split_seed: int = 41041
    num_threads: int = 4
    device: str = "cpu"
    run_kind: str = "full"
    allow_failed_recall_guard: bool = False


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _dataset_summary(
    bundle: DatasetBundle,
    splits: tuple[str, ...],
) -> dict[str, object]:
    return {
        stage_name: {
            split: summarize_graphs(stage[split]) for split in splits
        }
        for stage_name, stage in (
            ("primitive", bundle.primitive),
            ("controller", bundle.controller),
        )
    }


def _combined(bundle: DatasetBundle, split: str) -> list:
    return list(bundle.primitive[split]) + list(bundle.controller[split])


def _require_calibration_support(calibration_report: dict[str, object]) -> None:
    unsupported = [
        view
        for view in VIEWS
        if int(calibration_report[view].get("positives", 0)) == 0
        or calibration_report[view].get("status")
        == "no_positive_calibration_examples"
    ]
    if unsupported:
        raise RuntimeError(
            "Refusing checkpoint promotion: calibration has no positive "
            f"examples for view(s) {unsupported}. Generate more grouped data."
        )


def run_experiment(
    output_dir: Path,
    experiment: ExperimentConfig,
    training: TrainingConfig,
) -> dict[str, object]:
    """Run both training stages, calibrate, then access the test split once."""

    run_started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(experiment.num_threads)
    random.seed(training.training_seed)
    np.random.seed(training.training_seed)
    torch.manual_seed(training.training_seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(experiment.device)

    bundle = build_two_stage_datasets(
        primitive_groups=experiment.primitive_groups,
        controller_groups=experiment.controller_groups,
        proposals_per_controller_group=experiment.proposals_per_controller_group,
        data_seed=experiment.data_seed,
        split_seed=experiment.split_seed,
    )
    prelock_dataset_summary = _dataset_summary(
        bundle, ("train", "validation", "calibration")
    )
    _write_json(
        output_dir / "dataset_manifest.json",
        {
            "run_kind": experiment.run_kind,
            "research_result": experiment.run_kind == "full",
            **bundle.manifest,
            "prelock_summary": prelock_dataset_summary,
            "test_label_summary_deferred_until_after_model_lock": True,
        },
    )

    model = SweptCollisionGAT()
    parameter_count = count_parameters(model)
    if parameter_count != 29_381:
        raise RuntimeError(f"Architecture drift: expected 29381 parameters, got {parameter_count}")
    history = train_two_stage(
        model=model,
        primitive_train=bundle.primitive["train"],
        primitive_validation=bundle.primitive["validation"],
        controller_train=bundle.controller["train"],
        controller_validation=bundle.controller["validation"],
        config=training,
        device=device,
    )
    _write_json(
        output_dir / "training_history.json",
        {
            "run_kind": experiment.run_kind,
            "research_result": experiment.run_kind == "full",
            **history,
        },
    )
    selected_stage2 = history["stage2_selection"]
    if (
        not bool(selected_stage2["recall_guard_passed"])
        and not experiment.allow_failed_recall_guard
    ):
        raise RuntimeError(
            "Refusing checkpoint promotion: no selected stage-2 epoch passed "
            "the recall guard. Increase data/training or use an explicitly "
            "non-final development run."
        )

    calibration_graphs = _combined(bundle, "calibration")
    calibration_outputs = collect_outputs(
        model, calibration_graphs, training.batch_size, device
    )
    thresholds: dict[str, float] = {}
    calibration_report: dict[str, object] = {}
    for view in VIEWS:
        probabilities, labels = calibration_outputs[view]
        threshold, report = highest_zero_false_negative_threshold(
            probabilities, labels
        )
        thresholds[view] = threshold
        calibration_report[view] = report
    _write_json(
        output_dir / "calibration.json",
        {
            "run_kind": experiment.run_kind,
            "research_result": experiment.run_kind == "full",
            "thresholds": thresholds,
            "views": calibration_report,
        },
    )
    _require_calibration_support(calibration_report)

    checkpoint_path = output_dir / "swept_collision_gat_raw7_mh4.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        thresholds,
        metadata={
            "experiment_config": asdict(experiment),
            "training_config": training.to_dict(),
            "parameter_count": parameter_count,
            "dataset_manifest": "dataset_manifest.json",
            "calibration": "calibration.json",
            "calibration_positive_counts": {
                view: int(calibration_report[view]["positives"])
                for view in VIEWS
            },
            "test_split_used_for_selection": False,
            "run_kind": experiment.run_kind,
            "research_result": experiment.run_kind == "full",
            "selected_stage2": selected_stage2,
        },
    )

    # The test split is deliberately untouched until the model and thresholds
    # have both been fixed above.
    test_reports = {
        "primitive": evaluate(
            model,
            bundle.primitive["test"],
            training.batch_size,
            device,
            thresholds,
        ),
        "controller": evaluate(
            model,
            bundle.controller["test"],
            training.batch_size,
            device,
            thresholds,
        ),
        "combined": evaluate(
            model,
            _combined(bundle, "test"),
            training.batch_size,
            device,
            thresholds,
        ),
    }
    test_dataset_summary = _dataset_summary(bundle, ("test",))
    _write_json(
        output_dir / "sealed_test_metrics.json",
        {
            "run_kind": experiment.run_kind,
            "research_result": experiment.run_kind == "full",
            "dataset_summary": test_dataset_summary,
            "metrics": test_reports,
        },
    )

    # Strict-load the written artifact as part of every run.
    loaded_model, loaded_payload = load_checkpoint(checkpoint_path, device)
    if count_parameters(loaded_model) != parameter_count:
        raise RuntimeError("Reloaded checkpoint architecture changed")
    summary = {
        "status": (
            "smoke_complete" if experiment.run_kind == "smoke" else "complete"
        ),
        "run_kind": experiment.run_kind,
        "research_result": experiment.run_kind == "full",
        "output_dir": str(output_dir.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "parameter_count": parameter_count,
        "thresholds": thresholds,
        "dataset_prelock": prelock_dataset_summary,
        "dataset_test_after_lock": test_dataset_summary,
        "sealed_test": test_reports,
        "checkpoint_contract": loaded_payload["model_contract_id"],
        "selected_stage2": selected_stage2,
        "runtime_seconds": time.perf_counter() - run_started,
    }
    _write_json(output_dir / "run_summary.json", summary)
    return summary
