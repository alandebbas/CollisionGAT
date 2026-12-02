import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch_geometric.loader import DataLoader

from .config import (
    BOUNDARY_TEST_PATH,
    EVALUATION_DIR,
    GOAL_TEST_PATH,
    LEGACY_GOAL_TEST_PATH,
    RANDOM_TEST_PATH,
    ensure_artifact_dirs,
    resolve_experiment_output,
)
from .metrics import BinaryMetricAccumulator
from .runtime import load_runtime_model
from .training import evaluate_graphs


@torch.no_grad()
def targeted_breakdown(
    model,
    graphs: List[object],
    device: torch.device,
    threshold: float,
    batch_size: int,
) -> Dict[str, object]:
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    accumulators: Dict[Tuple[int, int], BinaryMetricAccumulator] = defaultdict(
        BinaryMetricAccumulator
    )
    interaction_accumulators: Dict[int, BinaryMetricAccumulator] = defaultdict(
        BinaryMetricAccumulator
    )

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        focus_nodes = torch.where(batch.focus_mask)[0]
        graph_indices = batch.batch[focus_nodes]
        probabilities = torch.sigmoid(logits[focus_nodes])
        labels = batch.y[focus_nodes]
        interaction_codes = batch.interaction_code[graph_indices]
        case_codes = batch.case_code[graph_indices]

        for interaction in torch.unique(interaction_codes).tolist():
            interaction_mask = interaction_codes == interaction
            interaction_accumulators[int(interaction)].add(
                probabilities[interaction_mask],
                labels[interaction_mask],
            )
            for case in torch.unique(case_codes[interaction_mask]).tolist():
                case_mask = interaction_mask & (case_codes == case)
                accumulators[(int(interaction), int(case))].add(
                    probabilities[case_mask],
                    labels[case_mask],
                )

    return {
        "by_interaction": {
            str(interaction): accumulator.compute(threshold)
            for interaction, accumulator in sorted(interaction_accumulators.items())
        },
        "by_interaction_and_case": {
            f"{interaction}:{case}": accumulator.compute(threshold)
            for (interaction, case), accumulator in sorted(accumulators.items())
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an isolated raw-seven checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--goal-test", type=Path, default=GOAL_TEST_PATH)
    parser.add_argument(
        "--legacy-goal-test",
        action="store_true",
        help="Use the original snapshot-shuffled goal test split for compatibility.",
    )
    parser.add_argument("--target-test", type=Path, default=BOUNDARY_TEST_PATH)
    parser.add_argument("--random-test", type=Path, default=RANDOM_TEST_PATH)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.legacy_goal_test:
        args.goal_test = LEGACY_GOAL_TEST_PATH
    return args


def main():
    args = parse_args()
    ensure_artifact_dirs()
    device = torch.device("cpu")
    # Accept the frozen legacy checkpoint as a read-only baseline as well as
    # native experiment checkpoints. Legacy weights are converted in memory.
    model, payload = load_runtime_model(args.checkpoint, device)
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(payload.get("threshold", 0.5))
    )

    goal_graphs = torch.load(args.goal_test, weights_only=False)
    target_graphs = torch.load(args.target_test, weights_only=False)
    random_graphs = torch.load(args.random_test, weights_only=False)

    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_selection": payload.get("selection"),
        "threshold": threshold,
        "goal_test_path": str(args.goal_test),
        "goal_test": evaluate_graphs(
            model, goal_graphs, device, threshold, args.batch_size
        ),
        "target_test": evaluate_graphs(
            model, target_graphs, device, threshold, args.batch_size
        ),
        "target_breakdown": targeted_breakdown(
            model, target_graphs, device, threshold, args.batch_size
        ),
        "random_test": evaluate_graphs(
            model, random_graphs, device, threshold, args.batch_size
        ),
    }

    output = args.output
    if output is None:
        output = EVALUATION_DIR / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}.json"
    output = resolve_experiment_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
