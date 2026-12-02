from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as functional
from torch_geometric.loader import DataLoader

from .checkpoint import build_multihead_from_legacy_checkpoint, save_multihead_checkpoint
from .config import (
    BOUNDARY_TRAIN_PATH,
    BOUNDARY_VAL_PATH,
    FRESH_GOAL_TRAIN_PATH,
    GOAL_TRAIN_PATH,
    GOAL_VAL_PATH,
    LEGACY_GOAL_VAL_PATH,
    RANDOM_TRAIN_PATH,
    RANDOM_VAL_PATH,
    SOURCE_CHECKPOINT,
    THRESHOLD,
    ensure_artifact_dirs,
    safe_run_directory,
)
from .metrics import BinaryMetricAccumulator
from .model import MultiHeadPairwiseAttentionGAT, count_trainable_parameters


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supervised_mask(batch) -> torch.Tensor:
    if hasattr(batch, "moving_mask"):
        return batch.moving_mask
    if hasattr(batch, "loss_mask"):
        return batch.loss_mask
    raise AttributeError("Batch has no moving_mask or loss_mask")


@torch.no_grad()
def evaluate_graphs(
    model: MultiHeadPairwiseAttentionGAT,
    graphs: List[object],
    device: torch.device,
    threshold: float,
    batch_size: int,
) -> Dict[str, object]:
    model.eval()
    loader = DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    overall = BinaryMetricAccumulator()
    focus = BinaryMetricAccumulator()
    total_loss = 0.0
    total_nodes = 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        mask = supervised_mask(batch)
        labels = batch.y[mask].float()
        probabilities = torch.sigmoid(logits[mask])
        loss = functional.binary_cross_entropy_with_logits(
            logits[mask],
            labels,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_nodes += int(labels.numel())
        overall.add(probabilities, labels)

        if hasattr(batch, "focus_mask") and bool(batch.focus_mask.any()):
            focus.add(
                torch.sigmoid(logits[batch.focus_mask]),
                batch.y[batch.focus_mask],
            )

    result: Dict[str, object] = overall.compute(threshold)
    result["loss"] = total_loss / max(total_nodes, 1)
    result["supervised_nodes"] = total_nodes
    if focus.probabilities:
        result["focus"] = focus.compute(threshold)
    return result


def train_batch(
    model: MultiHeadPairwiseAttentionGAT,
    batch,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    focus_multiplier: float,
) -> Tuple[float, int]:
    batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch.x, batch.edge_index)
    mask = supervised_mask(batch)
    node_losses = functional.binary_cross_entropy_with_logits(
        logits[mask],
        batch.y[mask].float(),
        reduction="none",
    )

    weights = torch.ones_like(node_losses)
    if (
        focus_multiplier != 1.0
        and hasattr(batch, "focus_mask")
        and bool(batch.focus_mask.any())
    ):
        weights[batch.focus_mask[mask]] = focus_multiplier

    loss = (node_losses * weights).sum() / weights.sum().clamp_min(1.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item()), int(mask.sum().item())


def selection_scores(metrics: Dict[str, object]) -> Tuple[float, float]:
    goal_metrics = metrics["goal_val"]
    target_metrics = metrics["target_val"]
    random_metrics = metrics["random_val"]
    target_focus = target_metrics["focus"]
    random_focus = random_metrics.get("focus", random_metrics)
    balanced_score = (
        float(goal_metrics["f1"])
        + float(target_focus["f2"])
        + float(random_focus["f2"])
    ) / 3.0
    recall_score = (
        0.25 * float(goal_metrics["recall"])
        + 0.50 * float(target_focus["recall"])
        + 0.25 * float(random_focus["recall"])
    )
    return balanced_score, recall_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune raw-seven single/multi-head models on mixed endpoint data."
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--training-seed", type=int, default=20_260_715)
    parser.add_argument("--head-noise-std", type=float, default=0.0)
    parser.add_argument("--goal-f1-guard", type=float, default=0.974)
    parser.add_argument("--target-focus-weight", type=float, default=4.0)
    parser.add_argument("--random-focus-weight", type=float, default=2.0)
    parser.add_argument("--source-checkpoint", type=Path, default=SOURCE_CHECKPOINT)
    parser.add_argument("--goal-train", type=Path, default=GOAL_TRAIN_PATH)
    parser.add_argument("--goal-val", type=Path, default=GOAL_VAL_PATH)
    parser.add_argument(
        "--fresh-goal-train",
        action="store_true",
        help=(
            "Use rollout-disjoint generated goal training data. This is the "
            "recommended new protocol, but does not exactly reproduce the "
            "published checkpoint."
        ),
    )
    parser.add_argument(
        "--legacy-goal-val",
        action="store_true",
        help="Use the original snapshot-shuffled goal validation split for compatibility.",
    )
    parser.add_argument("--target-train", type=Path, default=BOUNDARY_TRAIN_PATH)
    parser.add_argument("--target-val", type=Path, default=BOUNDARY_VAL_PATH)
    parser.add_argument("--random-train", type=Path, default=RANDOM_TRAIN_PATH)
    parser.add_argument("--random-val", type=Path, default=RANDOM_VAL_PATH)
    args = parser.parse_args()
    if args.fresh_goal_train:
        args.goal_train = FRESH_GOAL_TRAIN_PATH
    if args.legacy_goal_val:
        args.goal_val = LEGACY_GOAL_VAL_PATH
    return args


def main() -> None:
    args = parse_args()
    ensure_artifact_dirs()
    run_dir = safe_run_directory(args.run_name)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty training run: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    best_balanced_path = run_dir / "best_balanced.pt"
    best_recall_path = run_dir / "best_recall.pt"
    final_path = run_dir / "final.pt"
    history_path = run_dir / "history.json"

    torch.manual_seed(args.training_seed)
    torch.use_deterministic_algorithms(True)
    random.seed(args.training_seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    required_paths = (
        args.source_checkpoint,
        args.goal_train,
        args.goal_val,
        args.target_train,
        args.target_val,
        args.random_train,
        args.random_val,
    )
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading datasets...", flush=True)
    goal_train = torch.load(args.goal_train, weights_only=False)
    goal_val = torch.load(args.goal_val, weights_only=False)
    target_train = torch.load(args.target_train, weights_only=False)
    target_val = torch.load(args.target_val, weights_only=False)
    random_train = torch.load(args.random_train, weights_only=False)
    random_val = torch.load(args.random_val, weights_only=False)
    print(
        f"train graphs | goal={len(goal_train)} target={len(target_train)} "
        f"random={len(random_train)}",
        flush=True,
    )

    model, source_payload = build_multihead_from_legacy_checkpoint(
        args.source_checkpoint,
        device=device,
        num_heads=args.heads,
        head_noise_std=args.head_noise_std,
        noise_seed=args.training_seed,
    )
    print(
        f"model heads={args.heads} parameters={count_trainable_parameters(model)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    generator_goal = torch.Generator().manual_seed(args.training_seed + 1)
    generator_target = torch.Generator().manual_seed(args.training_seed + 2)
    generator_random = torch.Generator().manual_seed(args.training_seed + 3)

    loaders = {
        "goal": DataLoader(
            goal_train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator_goal,
            num_workers=0,
        ),
        "target": DataLoader(
            target_train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator_target,
            num_workers=0,
        ),
        "random": DataLoader(
            random_train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator_random,
            num_workers=0,
        ),
    }
    focus_weights = {
        "goal": 1.0,
        "target": args.target_focus_weight,
        "random": args.random_focus_weight,
    }

    path_hashes = {str(path): sha256(path) for path in required_paths}
    history = []
    best_balanced_score = -1.0
    best_recall_score = -1.0
    best_recall_tiebreak_score = -1.0
    best_balanced_epoch = -1
    best_recall_epoch = -1
    epochs_without_balanced_improvement = 0
    training_started = time.perf_counter()

    def evaluate_all(epoch: int) -> Dict[str, object]:
        metrics = {
            "epoch": epoch,
            "goal_val": evaluate_graphs(
                model, goal_val, device, args.threshold, args.batch_size
            ),
            "target_val": evaluate_graphs(
                model, target_val, device, args.threshold, args.batch_size
            ),
            "random_val": evaluate_graphs(
                model, random_val, device, args.threshold, args.batch_size
            ),
        }
        return metrics

    initial_metrics = evaluate_all(0)
    history.append({**initial_metrics, "train_loss": None, "epoch_seconds": 0.0})
    print("initial validation:", flush=True)
    print(json.dumps(initial_metrics, indent=2), flush=True)

    checkpoint_base = {
        "format_version": 1,
        "label_semantics": "simultaneous_post_execution_endpoint_overlap",
        "threshold": args.threshold,
        "source_checkpoint": str(args.source_checkpoint),
        "source_checkpoint_sha256": path_hashes[str(args.source_checkpoint)],
        "source_checkpoint_metadata": {
            key: value
            for key, value in source_payload.items()
            if key != "model_state_dict"
        },
        "dataset_sha256": path_hashes,
        "training_config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }

    initial_balanced_score, initial_recall_score = selection_scores(initial_metrics)
    initial_guard_passed = (
        float(initial_metrics["goal_val"]["f1"]) >= args.goal_f1_guard
    )
    if initial_guard_passed:
        best_balanced_score = initial_balanced_score
        best_recall_score = initial_recall_score
        best_recall_tiebreak_score = initial_balanced_score
        best_balanced_epoch = 0
        best_recall_epoch = 0
        save_multihead_checkpoint(
            best_balanced_path,
            model,
            {
                **checkpoint_base,
                "selection": "balanced_goal_f1_target_f2_random_f2",
                "selection_score": initial_balanced_score,
                "epoch": 0,
                "val_metrics": initial_metrics,
            },
        )
        save_multihead_checkpoint(
            best_recall_path,
            model,
            {
                **checkpoint_base,
                "selection": "safety_recall_under_goal_f1_guard",
                "selection_score": initial_recall_score,
                "selection_tiebreak_score": initial_balanced_score,
                "epoch": 0,
                "val_metrics": initial_metrics,
            },
        )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        iterators = {name: iter(loader) for name, loader in loaders.items()}
        schedule = [
            name
            for name, loader in loaders.items()
            for _ in range(len(loader))
        ]
        random.Random(args.training_seed + epoch).shuffle(schedule)

        weighted_loss = 0.0
        trained_nodes = 0
        for source_name in schedule:
            batch = next(iterators[source_name])
            batch_loss, node_count = train_batch(
                model,
                batch,
                optimizer,
                device,
                focus_multiplier=focus_weights[source_name],
            )
            weighted_loss += batch_loss * node_count
            trained_nodes += node_count

        train_loss = weighted_loss / max(trained_nodes, 1)
        metrics = evaluate_all(epoch)
        epoch_seconds = time.perf_counter() - epoch_started
        record = {
            **metrics,
            "train_loss": train_loss,
            "epoch_seconds": epoch_seconds,
        }
        history.append(record)

        goal_metrics = metrics["goal_val"]
        target_metrics = metrics["target_val"]
        random_metrics = metrics["random_val"]
        target_focus = target_metrics["focus"]
        random_focus = random_metrics.get("focus", random_metrics)

        balanced_score, recall_score = selection_scores(metrics)
        guard_passed = float(goal_metrics["f1"]) >= args.goal_f1_guard

        print(
            f"epoch={epoch:03d} loss={train_loss:.6f} time={epoch_seconds:.1f}s | "
            f"goal f1={goal_metrics['f1']:.6f} r={goal_metrics['recall']:.6f} | "
            f"target-focus f2={target_focus['f2']:.6f} "
            f"r={target_focus['recall']:.6f} fn={target_focus['fn']} | "
            f"random-focus f2={random_focus['f2']:.6f} "
            f"r={random_focus['recall']:.6f} | guard={guard_passed}",
            flush=True,
        )

        if guard_passed and balanced_score > best_balanced_score:
            best_balanced_score = balanced_score
            best_balanced_epoch = epoch
            epochs_without_balanced_improvement = 0
            save_multihead_checkpoint(
                best_balanced_path,
                model,
                {
                    **checkpoint_base,
                    "selection": "balanced_goal_f1_target_f2_random_f2",
                    "selection_score": balanced_score,
                    "epoch": epoch,
                    "val_metrics": metrics,
                },
            )
        else:
            epochs_without_balanced_improvement += 1

        recall_better = recall_score > best_recall_score + 1e-12
        recall_tie_better = (
            abs(recall_score - best_recall_score) <= 1e-12
            and balanced_score > best_recall_tiebreak_score
        )
        if guard_passed and (recall_better or recall_tie_better):
            best_recall_score = recall_score
            best_recall_tiebreak_score = balanced_score
            best_recall_epoch = epoch
            save_multihead_checkpoint(
                best_recall_path,
                model,
                {
                    **checkpoint_base,
                    "selection": "safety_recall_under_goal_f1_guard",
                    "selection_score": recall_score,
                    "selection_tiebreak_score": balanced_score,
                    "epoch": epoch,
                    "val_metrics": metrics,
                },
            )

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if epochs_without_balanced_improvement >= args.patience:
            print(f"Early stopping after {args.patience} non-improving epochs.", flush=True)
            break

    final_metrics = evaluate_all(history[-1]["epoch"])
    save_multihead_checkpoint(
        final_path,
        model,
        {
            **checkpoint_base,
            "selection": "final",
            "epoch": history[-1]["epoch"],
            "val_metrics": final_metrics,
        },
    )
    summary = {
        "run_name": args.run_name,
        "best_balanced_epoch": best_balanced_epoch,
        "best_balanced_score": best_balanced_score,
        "best_recall_epoch": best_recall_epoch,
        "best_recall_score": best_recall_score,
        "elapsed_seconds": time.perf_counter() - training_started,
        "checkpoints": {
            "best_balanced": str(best_balanced_path),
            "best_recall": str(best_recall_path),
            "final": str(final_path),
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
