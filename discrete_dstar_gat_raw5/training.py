"""Hyperparameter tuning, final training, calibration, and sealed evaluation."""

from __future__ import annotations

import copy
import hashlib
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as functional
import torch_geometric
from torch_geometric.loader import DataLoader

from .checkpoint import (
    serialize_raw5_checkpoint,
    write_raw5_checkpoint_bytes,
)
from .config import (
    BEST_CHECKPOINT,
    DEFAULT_SEED,
    EPS,
    GRAPH_CONTRACT,
    ensure_artifact_dirs,
    portable_path,
    resolve_device,
    seed_everything,
    sha256_file,
)
from .dataset import (
    CASE_KINDS,
    DATASET_SCHEMA_VERSION,
    IN_DISTRIBUTION_SIZES,
    LAYOUT_KINDS,
    MESSAGE_MODES,
    OOD_SIZES,
    ProceduralRaw5Dataset,
    generate_dataset,
    generate_scenario,
    scenario_fingerprint,
)
from .metrics import (
    calibrate_thresholds_from_predictions,
    collect_predictions,
    evaluate_dataset,
    evaluate_predictions,
)
from .model import (
    MultiHeadPairwiseAttentionGAT,
    count_trainable_parameters,
)
from .provenance import (
    preflight_run_outputs,
    publish_canonical_report_aliases,
    run_artifact_paths,
    source_identity,
    write_json_atomic,
)


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float
    weight_decay: float
    positive_weight: float
    focus_weight: float = 1.25
    dropout: float = 0.10


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    tuning_scenarios: int
    tuning_validation_scenarios: int
    tuning_epochs: int
    tuning_patience: int
    final_train_scenarios: int
    final_validation_scenarios: int
    calibration_scenarios: int
    test_scenarios: int
    ood_scenarios: int
    final_epochs: int
    final_patience: int
    batch_size: int
    acceptance_scenarios: int = 0


PROFILES = {
    "smoke": TrainingProfile(
        name="smoke",
        tuning_scenarios=140,
        tuning_validation_scenarios=100,
        tuning_epochs=1,
        tuning_patience=1,
        final_train_scenarios=700,
        final_validation_scenarios=280,
        calibration_scenarios=350,
        test_scenarios=500,
        ood_scenarios=280,
        final_epochs=4,
        final_patience=2,
        batch_size=64,
        acceptance_scenarios=350,
    ),
    "standard": TrainingProfile(
        name="standard",
        tuning_scenarios=5_000,
        tuning_validation_scenarios=2_000,
        tuning_epochs=4,
        tuning_patience=2,
        final_train_scenarios=40_000,
        final_validation_scenarios=8_000,
        calibration_scenarios=10_000,
        test_scenarios=15_000,
        ood_scenarios=5_000,
        final_epochs=18,
        final_patience=5,
        batch_size=128,
        acceptance_scenarios=8_000,
    ),
    "large": TrainingProfile(
        name="large",
        tuning_scenarios=10_000,
        tuning_validation_scenarios=4_000,
        tuning_epochs=6,
        tuning_patience=3,
        final_train_scenarios=75_000,
        final_validation_scenarios=15_000,
        calibration_scenarios=20_000,
        test_scenarios=30_000,
        ood_scenarios=10_000,
        final_epochs=28,
        final_patience=7,
        batch_size=128,
        acceptance_scenarios=15_000,
    ),
}

DEFAULT_TRIALS = (
    OptimizerConfig(learning_rate=1e-3, weight_decay=1e-5, positive_weight=2.0),
    OptimizerConfig(learning_rate=1e-3, weight_decay=1e-5, positive_weight=3.0),
    OptimizerConfig(learning_rate=3e-4, weight_decay=1e-5, positive_weight=2.0),
    OptimizerConfig(learning_rate=3e-4, weight_decay=1e-4, positive_weight=3.0),
    OptimizerConfig(learning_rate=1e-4, weight_decay=1e-5, positive_weight=2.0),
)

# These are promotion requirements, not claims about unseen-world performance.
# Full and agent-caused false negatives are the safety-critical failure mode.
# Obstacle false positives are also guarded because they create permanent shared
# map changes, whereas full/agent false positives only trigger reversible waits.
CALIBRATION_FLOORS = {
    "full_minimum_recall": 0.999,
    "agent_minimum_recall": 0.995,
    "obstacle_minimum_precision": 0.995,
    "obstacle_minimum_recall": 0.980,
}
# These constraints apply to the composed controller policy, not to isolated
# graph views.  In particular, an obstacles-only hit cannot become permanent
# unless the full safety gate also fires, so its deployed recall can be lower
# than the standalone view recall.
CALIBRATION_DEPLOYED_FLOORS = {
    "safety_gate": {"recall": 0.999},
    "joint_action_safety_gate": {"recall": 0.999},
    "permanent_obstacle": {"precision": 0.995, "recall": 0.980},
}
ACCEPTANCE_FLOORS = {
    "safety_gate": {
        "recall": 0.990,
        "precision": 0.900,
        "specificity": 0.900,
        "pr_auc": 0.950,
    },
    "joint_action_safety_gate": {
        "recall": 0.990,
        "precision": 0.900,
    },
    "permanent_obstacle": {"precision": 0.980, "recall": 0.950},
    # Private blocks are reversible, but preserving this recall check retains
    # the intent of the former agents-only acceptance requirement.
    "private_agent": {"recall": 0.980},
}
ACCEPTANCE_PER_CASE_POSITIVE_RECALL = 0.900
ACCEPTANCE_PER_CASE_SAFE_SPECIFICITY = 0.950
CONFIRMATION_RUNS = 3


class PromotionGateError(RuntimeError):
    """Raised when a trained candidate is not eligible to become ``best``."""


def _dataset_contract_identity() -> Dict[str, object]:
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "case_kinds": list(CASE_KINDS),
        "layout_kinds": list(LAYOUT_KINDS),
        "message_modes": list(MESSAGE_MODES),
        "in_distribution_sizes": list(IN_DISTRIBUTION_SIZES),
        "ood_sizes": list(OOD_SIZES),
        "named_controller_maps_used_for_training": [],
    }


def _representative_fingerprints(
    split: str,
    seed: int,
    *,
    count: int = 16,
) -> List[str]:
    return [
        scenario_fingerprint(
            generate_scenario(index, seed=seed, split=split)
        )
        for index in range(count)
    ]


def _split_protocol(seed: int) -> Dict[str, object]:
    return {
        "master_seed": seed,
        "hyper_stage1_train": seed + 1,
        "hyper_stage1_validation": seed + 2,
        "hyper_confirmation_train": seed + 3,
        "hyper_confirmation_validation": seed + 4,
        "hyper_stage1_common_run_seed": seed + 100,
        "hyper_confirmation_run_seeds": [
            seed + 10_101 + 10_000 * repeat
            for repeat in range(CONFIRMATION_RUNS)
        ],
        "final_train": seed + 1_001,
        "final_validation": seed + 1_002,
        "final_model_shuffle_dropout_seed": seed + 2_000,
        "final_epoch_shuffle_seed_formula": (
            f"{seed + 2_000} + epoch * 10007"
        ),
        "calibration": seed + 1_003,
        "acceptance_validation": seed + 1_004,
        "sealed_test": seed + 1_005,
        "ood": seed + 1_006,
        "named_controller_maps_used_for_training": [],
    }


def _validation_score(metrics: Mapping[str, object]) -> float:
    by_mode = metrics["by_mode"]
    pr_aucs = [
        float(by_mode[mode]["pr_auc"])  # type: ignore[index]
        for mode in MESSAGE_MODES
    ]
    return 0.5 * min(pr_aucs) + 0.5 * float(np.mean(pr_aucs))


def _calibration_gate(
    calibration_report: Mapping[str, object],
) -> Dict[str, object]:
    by_mode = calibration_report["by_mode"]
    mode_checks = {
        mode: bool(by_mode[mode]["constraint_satisfied"])  # type: ignore[index]
        for mode in MESSAGE_MODES
    }
    deployed_policy = calibration_report["deployed_policy"]
    deployed_checks: List[Dict[str, object]] = []
    for decision, floors in CALIBRATION_DEPLOYED_FLOORS.items():
        for metric_name, minimum in floors.items():
            observed = float(
                deployed_policy[decision][metric_name]  # type: ignore[index]
            )
            deployed_checks.append(
                {
                    "decision": decision,
                    "metric": metric_name,
                    "minimum": float(minimum),
                    "observed": observed,
                    "passed": bool(observed + EPS >= minimum),
                }
            )
    return {
        "passed": bool(
            all(mode_checks.values())
            and all(
                bool(check["passed"])
                for check in deployed_checks
            )
        ),
        "required": (
            "every standalone calibration threshold policy must be feasible "
            "and the composed safety/permanent decisions must satisfy their "
            "calibration floors"
        ),
        "standalone_floors": copy.deepcopy(CALIBRATION_FLOORS),
        "deployed_policy_floors": copy.deepcopy(
            CALIBRATION_DEPLOYED_FLOORS
        ),
        "constraint_satisfied_by_mode": mode_checks,
        "deployed_policy_checks": deployed_checks,
    }


def _acceptance_gate(
    acceptance_metrics: Mapping[str, object],
) -> Dict[str, object]:
    deployed_policy = acceptance_metrics["deployed_policy"]
    checks: List[Dict[str, object]] = []
    for decision, floors in ACCEPTANCE_FLOORS.items():
        for metric_name, minimum in floors.items():
            observed = float(
                deployed_policy[decision][metric_name]  # type: ignore[index]
            )
            checks.append(
                {
                    "decision": decision,
                    "metric": metric_name,
                    "minimum": float(minimum),
                    "observed": observed,
                    "passed": bool(observed + EPS >= minimum),
                }
            )
    per_case_checks: List[Dict[str, object]] = []
    for case, values in deployed_policy["by_case"].items():  # type: ignore[union-attr]
        safety = values["safety_gate"]
        if int(safety["count"]) == 0:
            continue
        if int(safety["positives"]):
            observed = float(safety["recall"])
            metric = "safety_gate_recall"
            minimum = ACCEPTANCE_PER_CASE_POSITIVE_RECALL
        else:
            observed = float(safety["specificity"])
            metric = "safety_gate_specificity"
            minimum = ACCEPTANCE_PER_CASE_SAFE_SPECIFICITY
        per_case_checks.append(
            {
                "case": case,
                "metric": metric,
                "minimum": minimum,
                "observed": observed,
                "passed": bool(observed + EPS >= minimum),
            }
        )
        permanent = values["permanent_obstacle"]
        if int(permanent["positives"]):
            observed = float(permanent["recall"])
            per_case_checks.append(
                {
                    "case": case,
                    "metric": "permanent_obstacle_recall",
                    "minimum": ACCEPTANCE_PER_CASE_POSITIVE_RECALL,
                    "observed": observed,
                    "passed": bool(
                        observed + EPS
                        >= ACCEPTANCE_PER_CASE_POSITIVE_RECALL
                    ),
                }
            )
    return {
        "passed": bool(
            all(bool(check["passed"]) for check in checks)
            and all(bool(check["passed"]) for check in per_case_checks)
        ),
        "partition": "acceptance_validation",
        "floors": copy.deepcopy(ACCEPTANCE_FLOORS),
        "checks": checks,
        "per_case_checks": per_case_checks,
        "policy": (
            "thresholds are frozen on calibration before this independently "
            "seeded validation sample evaluates the exact deployed full-gate "
            "and cause-attribution conjunctions"
        ),
    }


def _train_epoch(
    model: MultiHeadPairwiseAttentionGAT,
    dataset: ProceduralRaw5Dataset,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    batch_size: int,
    positive_weight: float,
    focus_weight: float,
    shuffle_seed: int,
) -> Dict[str, float | int]:
    model.train()
    generator = torch.Generator().manual_seed(shuffle_seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    weighted_loss_sum = 0.0
    supervised_nodes = 0
    batches = 0
    for batch in loader:
        batches += 1
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x, batch.edge_index)
        mask = batch.moving_mask
        labels = batch.y[mask].float()
        losses = functional.binary_cross_entropy_with_logits(
            logits[mask],
            labels,
            reduction="none",
        )
        weights = torch.where(
            labels >= 0.5,
            torch.full_like(labels, positive_weight),
            torch.ones_like(labels),
        )
        if hasattr(batch, "focus_mask"):
            focus = batch.focus_mask[mask]
            weights = weights * torch.where(
                focus,
                torch.full_like(weights, focus_weight),
                torch.ones_like(weights),
            )
        loss = (losses * weights).sum() / weights.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        count = int(labels.numel())
        weighted_loss_sum += float(loss.item()) * count
        supervised_nodes += count
    return {
        "loss": weighted_loss_sum / max(supervised_nodes, 1),
        "supervised_nodes": supervised_nodes,
        "batches": batches,
    }


def train_candidate(
    config: OptimizerConfig,
    train_dataset: ProceduralRaw5Dataset,
    validation_dataset: ProceduralRaw5Dataset,
    *,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    label: str,
) -> Dict[str, object]:
    seed_everything(seed, deterministic=device.type == "cpu")
    model = MultiHeadPairwiseAttentionGAT(dropout=config.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, patience // 2),
        min_lr=1e-6,
    )
    best_score = -float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_validation: Dict[str, object] = {}
    history: List[Dict[str, object]] = []
    stale_epochs = 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        train_result = _train_epoch(
            model,
            train_dataset,
            optimizer,
            device,
            batch_size=batch_size,
            positive_weight=config.positive_weight,
            focus_weight=config.focus_weight,
            shuffle_seed=seed + epoch * 10_007,
        )
        validation = evaluate_dataset(
            model,
            validation_dataset,
            device,
            0.50,
            batch_size=batch_size,
        )
        score = _validation_score(validation)
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train": train_result,
            "validation_score": score,
            "validation": validation,
        }
        history.append(record)
        mode_pr = {
            mode: float(validation["by_mode"][mode]["pr_auc"])
            for mode in MESSAGE_MODES
        }
        print(
            f"{label} epoch {epoch:02d}/{epochs}: "
            f"loss={float(train_result['loss']):.5f} "
            f"score={score:.5f} "
            f"PR(full/agent/obstacle)="
            f"{mode_pr['full']:.4f}/"
            f"{mode_pr['agents_only']:.4f}/"
            f"{mode_pr['obstacles_only']:.4f}",
            flush=True,
        )
        if score > best_score + EPS:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_validation = copy.deepcopy(validation)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"{label}: early stop after epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_validation": best_validation,
        "history": history,
        "elapsed_seconds": time.time() - started,
    }


def _trial_summary(result: Mapping[str, object]) -> Dict[str, object]:
    compact_history = []
    for record in result["history"]:  # type: ignore[union-attr]
        validation = record["validation"]
        compact_history.append(
            {
                "epoch": record["epoch"],
                "learning_rate": record["learning_rate"],
                "train": record["train"],
                "validation_score": record["validation_score"],
                "mode_pr_auc": {
                    mode: validation["by_mode"][mode]["pr_auc"]
                    for mode in MESSAGE_MODES
                },
            }
        )
    return {
        "config": result["config"],
        "best_epoch": result["best_epoch"],
        "best_score": result["best_score"],
        "best_validation": result["best_validation"],
        "history": compact_history,
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _confirmation_aggregate(scores: Sequence[float]) -> Dict[str, float | int]:
    if not scores:
        raise ValueError("At least one confirmation score is required")
    values = np.asarray(scores, dtype=np.float64)
    mean_score = float(values.mean())
    worst_score = float(values.min())
    return {
        "runs": int(values.size),
        "mean_validation_score": mean_score,
        "worst_validation_score": worst_score,
        "standard_deviation": float(values.std(ddof=0)),
        "selection_score": 0.5 * mean_score + 0.5 * worst_score,
    }


def tune_hyperparameters(
    profile: TrainingProfile,
    *,
    seed: int,
    device: torch.device,
    trials: Sequence[OptimizerConfig] = DEFAULT_TRIALS,
) -> Tuple[OptimizerConfig, Dict[str, object]]:
    if len(trials) < 2:
        raise ValueError(
            "At least two optimizer configurations are required for top-two "
            "confirmation"
        )

    # Stage 1 is a paired comparison: every configuration sees the same graphs,
    # initial parameter draw, batch permutations, and dropout RNG stream.
    stage1_train_seed = seed + 1
    stage1_validation_seed = seed + 2
    stage1_run_seed = seed + 100
    train_dataset = generate_dataset(
        profile.tuning_scenarios,
        stage1_train_seed,
        "train",
    )
    validation_dataset = generate_dataset(
        profile.tuning_validation_scenarios,
        stage1_validation_seed,
        "validation",
    )
    stage1_results: List[Dict[str, object]] = []
    for index, config in enumerate(trials):
        print(
            f"stage-1 trial {index + 1}/{len(trials)}: {asdict(config)}",
            flush=True,
        )
        result = train_candidate(
            config,
            train_dataset,
            validation_dataset,
            epochs=profile.tuning_epochs,
            patience=profile.tuning_patience,
            batch_size=profile.batch_size,
            seed=stage1_run_seed,
            device=device,
            label=f"stage1-trial-{index + 1}",
        )
        stage1_results.append(
            {
                "trial_index": index,
                "comparison_seed": stage1_run_seed,
                **_trial_summary(result),
            }
        )

    stage1_ranking = sorted(
        range(len(stage1_results)),
        key=lambda index: (
            -float(stage1_results[index]["best_score"]),
            index,
        ),
    )
    finalist_indices = stage1_ranking[:2]

    # Confirmation uses a new fixed train/validation sample. For each repeat
    # seed, both finalists again receive the same initialization/shuffle/dropout
    # seed, so optimizer settings remain the intended varying factor.
    confirmation_train_seed = seed + 3
    confirmation_validation_seed = seed + 4
    confirmation_run_seeds = [
        seed + 10_101 + 10_000 * repeat
        for repeat in range(CONFIRMATION_RUNS)
    ]
    confirmation_train_dataset = generate_dataset(
        profile.tuning_scenarios,
        confirmation_train_seed,
        "train",
    )
    confirmation_validation_dataset = generate_dataset(
        profile.tuning_validation_scenarios,
        confirmation_validation_seed,
        "validation",
    )
    confirmation_results: List[Dict[str, object]] = []
    for finalist_rank, trial_index in enumerate(finalist_indices, start=1):
        config = trials[trial_index]
        run_summaries = []
        run_scores = []
        for repeat_index, run_seed in enumerate(confirmation_run_seeds):
            print(
                f"confirmation finalist {finalist_rank}/2, "
                f"repeat {repeat_index + 1}/{CONFIRMATION_RUNS}: "
                f"{asdict(config)}",
                flush=True,
            )
            result = train_candidate(
                config,
                confirmation_train_dataset,
                confirmation_validation_dataset,
                epochs=profile.tuning_epochs,
                patience=profile.tuning_patience,
                batch_size=profile.batch_size,
                seed=run_seed,
                device=device,
                label=(
                    f"confirm-trial-{trial_index + 1}-"
                    f"seed-{repeat_index + 1}"
                ),
            )
            run_scores.append(float(result["best_score"]))
            run_summaries.append(
                {
                    "repeat_index": repeat_index,
                    "run_seed": run_seed,
                    **_trial_summary(result),
                }
            )
        confirmation_results.append(
            {
                "trial_index": trial_index,
                "config": asdict(config),
                "aggregate": _confirmation_aggregate(run_scores),
                "runs": run_summaries,
            }
        )

    winner = max(
        confirmation_results,
        key=lambda candidate: (
            float(candidate["aggregate"]["selection_score"]),  # type: ignore[index]
            float(candidate["aggregate"]["worst_validation_score"]),  # type: ignore[index]
            float(candidate["aggregate"]["mean_validation_score"]),  # type: ignore[index]
            -int(candidate["trial_index"]),
        ),
    )
    winner_index = int(winner["trial_index"])
    best_config = trials[winner_index]
    winner_aggregate = winner["aggregate"]
    report = {
        "format_version": 2,
        "profile": asdict(profile),
        "master_seed": seed,
        "protocol": (
            "paired_single-seed_stage1_then_top2_three-seed_confirmation"
        ),
        "selection_partition": "confirmation_validation",
        "selection_metric": (
            "0.5 * mean_validation_score + "
            "0.5 * worst_validation_score"
        ),
        "stage1_selection_partition": "validation",
        "stage1_selection_metric": (
            "0.5 * worst_mode_PR_AUC + 0.5 * mean_mode_PR_AUC"
        ),
        "stage1_common_randomness": {
            "train_dataset_seed": stage1_train_seed,
            "validation_dataset_seed": stage1_validation_seed,
            "model_shuffle_dropout_seed": stage1_run_seed,
            "epoch_shuffle_seed_formula": (
                f"{stage1_run_seed} + epoch * 10007"
            ),
            "policy": (
                "identical initialization, epoch shuffles, and dropout RNG "
                "stream for every stage-1 configuration"
            ),
        },
        # Keep ``trials`` as a compatibility alias for existing report readers.
        "trials": stage1_results,
        "stage1_trials": stage1_results,
        "train_seed": stage1_train_seed,
        "validation_seed": stage1_validation_seed,
        "stage1_ranking": stage1_ranking,
        "finalist_indices": finalist_indices,
        "confirmation": {
            "selection_partition": "validation",
            "train_dataset_seed": confirmation_train_seed,
            "validation_dataset_seed": confirmation_validation_seed,
            "repeat_seeds": confirmation_run_seeds,
            "epoch_shuffle_seed_formula": "repeat_seed + epoch * 10007",
            "repeat_seed_policy": (
                "three optimization repeats; the two finalists share the "
                "same seed within each paired repeat"
            ),
            "aggregate_selection": (
                "0.5 * mean_validation_score + "
                "0.5 * worst_validation_score"
            ),
            "results": confirmation_results,
        },
        "winner_index": winner_index,
        "winner_config": asdict(best_config),
        "winner_score": float(winner_aggregate["selection_score"]),  # type: ignore[index]
        "winner_mean_validation_score": float(
            winner_aggregate["mean_validation_score"]  # type: ignore[index]
        ),
        "winner_worst_validation_score": float(
            winner_aggregate["worst_validation_score"]  # type: ignore[index]
        ),
        "interpretation": (
            "The selected setting was more stable on these generated "
            "validation samples; this protocol does not establish universal "
            "superiority."
        ),
    }
    return best_config, report


def run_training_pipeline(
    *,
    profile_name: str = "standard",
    seed: int = DEFAULT_SEED,
    output_checkpoint: Path = BEST_CHECKPOINT,
    device_name: str = "auto",
    force: bool = False,
) -> Dict[str, object]:
    """Train and promote only after calibration and acceptance gates pass.

    The sealed test partition is not instantiated or evaluated until the
    promotion decision is already fixed. Its metrics are descriptive and
    cannot change that decision.
    """

    if profile_name not in PROFILES:
        raise ValueError(
            f"Unknown profile {profile_name!r}; choose from {tuple(PROFILES)}"
        )
    profile = PROFILES[profile_name]
    ensure_artifact_dirs()
    output_checkpoint = Path(output_checkpoint)
    run_paths = run_artifact_paths(
        output_checkpoint,
        profile=profile.name,
        seed=seed,
    )
    preflight_run_outputs(output_checkpoint, run_paths, force=force)
    device = resolve_device(device_name)
    started = time.time()
    source = source_identity()
    dataset_contract = _dataset_contract_identity()
    split_protocol = _split_protocol(seed)
    write_json_atomic(
        {
            "format_version": 1,
            "run_id": run_paths.run_id,
            "status": "running",
            "profile": asdict(profile),
            "seed": seed,
            "master_seed": seed,
            "split_protocol": split_protocol,
            "requested_checkpoint": portable_path(output_checkpoint),
            "tuning_report": portable_path(run_paths.tuning),
            "training_report": portable_path(run_paths.training),
            "source": source,
            "dataset": dataset_contract,
        },
        run_paths.manifest,
    )
    print(
        f"raw5 pipeline profile={profile.name} device={device} seed={seed}",
        flush=True,
    )

    best_config, tuning_report = tune_hyperparameters(
        profile,
        seed=seed,
        device=device,
    )
    tuning_report["run_id"] = run_paths.run_id
    tuning_report["source"] = source
    tuning_report["dataset"] = dataset_contract
    tuning_report["split_protocol"] = split_protocol
    write_json_atomic(tuning_report, run_paths.tuning)

    train_dataset = generate_dataset(
        profile.final_train_scenarios,
        seed + 1_001,
        "train",
    )
    validation_dataset = generate_dataset(
        profile.final_validation_scenarios,
        seed + 1_002,
        "validation",
    )
    calibration_dataset = generate_dataset(
        profile.calibration_scenarios,
        seed + 1_003,
        "calibration",
    )

    final_result = train_candidate(
        best_config,
        train_dataset,
        validation_dataset,
        epochs=profile.final_epochs,
        patience=profile.final_patience,
        batch_size=profile.batch_size,
        seed=seed + 2_000,
        device=device,
        label="final",
    )
    model = final_result["model"]
    if not isinstance(model, MultiHeadPairwiseAttentionGAT):
        raise TypeError("train_candidate returned an unexpected model type")
    calibration_bundle = collect_predictions(
        model,
        calibration_dataset,
        device,
        batch_size=profile.batch_size,
    )
    thresholds, calibration_report = calibrate_thresholds_from_predictions(
        calibration_bundle,
        **CALIBRATION_FLOORS,
    )
    calibration_metrics = evaluate_predictions(
        calibration_bundle,
        thresholds,
    )

    # This is a fresh validation sample and is deliberately created only after
    # the calibration thresholds have been frozen.
    acceptance_seed = seed + 1_004
    acceptance_scenarios = (
        profile.acceptance_scenarios
        if profile.acceptance_scenarios > 0
        else profile.final_validation_scenarios
    )
    acceptance_dataset = generate_dataset(
        acceptance_scenarios,
        acceptance_seed,
        "validation",
    )
    acceptance_metrics = evaluate_dataset(
        model,
        acceptance_dataset,
        device,
        thresholds,
        batch_size=profile.batch_size,
    )
    calibration_gate = _calibration_gate(calibration_report)
    acceptance_gate = _acceptance_gate(acceptance_metrics)
    promotion_gate = {
        "passed": bool(
            calibration_gate["passed"] and acceptance_gate["passed"]
        ),
        "calibration": calibration_gate,
        "acceptance": acceptance_gate,
        "sealed_test_used_for_decision": False,
    }

    report_common = {
        "format_version": 2,
        "run_id": run_paths.run_id,
        "profile": asdict(profile),
        "master_seed": seed,
        "split_protocol": split_protocol,
        "architecture": model.architecture_metadata(),
        "trainable_parameters": count_trainable_parameters(model),
        "source": source,
        "dataset": dataset_contract,
        "hyperparameter_tuning": {
            "report": portable_path(run_paths.tuning),
            "protocol": tuning_report["protocol"],
            "winner_config": asdict(best_config),
            "winner_score": tuning_report["winner_score"],
            "winner_mean_validation_score": tuning_report[
                "winner_mean_validation_score"
            ],
            "winner_worst_validation_score": tuning_report[
                "winner_worst_validation_score"
            ],
        },
        "final_training": _trial_summary(final_result),
        "thresholds": thresholds,
        "threshold_calibration": calibration_report,
        "calibration_metrics": calibration_metrics,
        "acceptance_metrics": acceptance_metrics,
        "promotion_gate": promotion_gate,
    }
    if not bool(promotion_gate["passed"]):
        # Write a complete audit trail, but do not create/replace a checkpoint
        # and do not even construct the sealed test dataset.
        refusal_report = {
            **report_common,
            "promotion_status": "refused",
            "checkpoint": None,
            "requested_checkpoint": portable_path(output_checkpoint),
            "preexisting_requested_checkpoint_left_untouched": bool(
                output_checkpoint.exists()
            ),
            "sealed_test_metrics": {
                "status": "not_evaluated_before_failed_promotion_gate"
            },
            "ood_metrics": {
                "status": "not_evaluated_before_failed_promotion_gate"
            },
            "elapsed_seconds": time.time() - started,
            "report_path": portable_path(run_paths.training),
        }
        write_json_atomic(refusal_report, run_paths.training)
        write_json_atomic(
            {
                "format_version": 1,
                "run_id": run_paths.run_id,
                "status": "refused",
                "master_seed": seed,
                "split_protocol": split_protocol,
                "requested_checkpoint": portable_path(output_checkpoint),
                "tuning_report": portable_path(run_paths.tuning),
                "training_report": portable_path(run_paths.training),
                "training_report_sha256": sha256_file(run_paths.training),
                "source": source,
                "dataset": dataset_contract,
            },
            run_paths.manifest,
        )
        raise PromotionGateError(
            "Candidate failed the calibration/acceptance promotion gate; "
            f"no checkpoint was promoted. Audit: {run_paths.training}"
        )

    # Promotion eligibility is fixed now. The sealed partitions are touched
    # exactly once for descriptive reporting and never feed back into choices.
    test_dataset = generate_dataset(
        profile.test_scenarios,
        seed + 1_005,
        "test",
    )
    ood_dataset = generate_dataset(
        profile.ood_scenarios,
        seed + 1_006,
        "ood",
    )
    test_metrics = evaluate_dataset(
        model,
        test_dataset,
        device,
        thresholds,
        batch_size=profile.batch_size,
    )
    ood_metrics = evaluate_dataset(
        model,
        ood_dataset,
        device,
        thresholds,
        batch_size=profile.batch_size,
    )
    split_fingerprints = {
        "final_train": _representative_fingerprints(
            "train", seed + 1_001
        ),
        "final_validation": _representative_fingerprints(
            "validation", seed + 1_002
        ),
        "calibration": _representative_fingerprints(
            "calibration", seed + 1_003
        ),
        "acceptance_validation": _representative_fingerprints(
            "validation", acceptance_seed
        ),
        "sealed_test": _representative_fingerprints(
            "test", seed + 1_005
        ),
        "ood": _representative_fingerprints(
            "ood", seed + 1_006
        ),
    }
    metadata = {
        "label_semantics": (
            "full=obstacle_entry_or_same_destination_or_head_on_swap; "
            "agents_only=agent_causes; obstacles_only=obstacle_entry"
        ),
        "graph_contract": GRAPH_CONTRACT,
        "dataset_contract": dataset_contract,
        "source_identity": source,
        "representative_split_fingerprints": split_fingerprints,
        "run_id": run_paths.run_id,
        "run_artifacts": {
            "tuning_report": portable_path(run_paths.tuning),
            "training_report": portable_path(run_paths.training),
            "manifest": portable_path(run_paths.manifest),
        },
        "message_modes": list(MESSAGE_MODES),
        "threshold": thresholds["full"],
        "decision_threshold": thresholds["full"],
        "cause_thresholds": thresholds,
        "threshold_calibration": calibration_report,
        "promotion_gate": promotion_gate,
        "training_profile": asdict(profile),
        "optimizer_config": asdict(best_config),
        "training_seed": seed,
        "split_protocol": split_protocol,
        "selection": (
            "hyperparameters selected by paired stage-1 and three-seed "
            "top-two confirmation; weights selected on final validation; "
            "thresholds selected only on calibration; promotion gated on a "
            "fresh acceptance-validation sample; sealed test evaluated once "
            "after the gate and not used for selection"
        ),
        "best_epoch": final_result["best_epoch"],
        "best_validation_score": final_result["best_score"],
        "validation_metrics": final_result["best_validation"],
        "calibration_metrics": calibration_metrics,
        "acceptance_metrics": acceptance_metrics,
        "test_metrics": test_metrics,
        "ood_metrics": ood_metrics,
        "trainable_parameters": count_trainable_parameters(model),
        "library_versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torch_geometric": str(torch_geometric.__version__),
            "numpy": str(np.__version__),
        },
    }

    # Serialize the exact checkpoint in memory. No promoted payload is exposed
    # at any filesystem path before its complete provenance is durable.
    _, checkpoint_bytes = serialize_raw5_checkpoint(model, metadata)
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    report = {
        **report_common,
        "promotion_status": "promoted",
        "checkpoint": portable_path(output_checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_publication": {
            "method": (
                "in-memory serialization followed by same-directory atomic "
                "write after run-scoped report and manifest publication"
            ),
            "requested_path_exposure_is_final_critical_release_step": True,
        },
        "representative_split_fingerprints": split_fingerprints,
        "sealed_test_metrics": test_metrics,
        "ood_metrics": ood_metrics,
        "elapsed_seconds": time.time() - started,
        "report_path": portable_path(run_paths.training),
    }
    write_json_atomic(report, run_paths.training)
    write_json_atomic(
        {
            "format_version": 1,
            "run_id": run_paths.run_id,
            "status": "promoted",
            "master_seed": seed,
            "split_protocol": split_protocol,
            "checkpoint": portable_path(output_checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_publication": {
                "method": (
                    "in-memory serialization followed by same-directory "
                    "atomic write after this manifest and the training "
                    "report are durable"
                ),
                "requested_path_exposure_is_final_critical_release_step": True,
            },
            "tuning_report": portable_path(run_paths.tuning),
            "tuning_report_sha256": sha256_file(run_paths.tuning),
            "training_report": portable_path(run_paths.training),
            "training_report_sha256": sha256_file(run_paths.training),
            "source": source,
            "dataset": dataset_contract,
            "representative_split_fingerprints": split_fingerprints,
        },
        run_paths.manifest,
    )

    # This is the final critical release mutation.  A process interruption
    # before this line leaves no controller-loadable new checkpoint; after it,
    # all run-scoped provenance referenced by the checkpoint already exists.
    write_raw5_checkpoint_bytes(output_checkpoint, checkpoint_bytes)
    if sha256_file(output_checkpoint) != checkpoint_sha256:
        raise RuntimeError(
            "Published checkpoint hash differs from its in-memory serialization"
        )

    # Canonical aliases are convenience copies; the durable run-scoped files
    # above remain the authoritative provenance.
    publish_canonical_report_aliases(
        paths=run_paths,
        tuning_payload=tuning_report,
        training_payload=report,
    )
    return report


__all__ = [
    "ACCEPTANCE_FLOORS",
    "ACCEPTANCE_PER_CASE_POSITIVE_RECALL",
    "ACCEPTANCE_PER_CASE_SAFE_SPECIFICITY",
    "CALIBRATION_DEPLOYED_FLOORS",
    "CALIBRATION_FLOORS",
    "CONFIRMATION_RUNS",
    "DEFAULT_TRIALS",
    "PROFILES",
    "OptimizerConfig",
    "PromotionGateError",
    "TrainingProfile",
    "run_training_pipeline",
    "train_candidate",
    "tune_hyperparameters",
]
