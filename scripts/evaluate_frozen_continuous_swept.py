#!/usr/bin/env python3
"""Sealed stand-alone evaluation of the frozen continuous CollisionGAT.

The evaluator deliberately performs no training and no threshold selection.
It creates a new grouped synthetic test set, audits exact-hash overlap against
the recorded development data, and only then loads the locked checkpoint.  Its
primary decision is the deployed logical OR of the agent-only and
obstacle-only views under the relative swept-AABB edge broad phase.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "continuous_swept.pt"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs/runs/frozen_continuous_swept_test_seed20260808_n100"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "2c47b9106d1d1c60775999f164f61dbb229ec4eeba39f03bcca2aa36e135298f"
)
EXPECTED_THRESHOLDS = {
    "agent": 0.012037742882966995,
    "all": 0.012037742882966995,
    "obstacle": 0.378108948469162,
}
SCHEMA_VERSION = "frozen_continuous_swept_standalone_test_v1"
EDGE_POLICY = "typed_relative_swept_aabb_edges_v1__analytical_empty_safe"
SEALED_WORLD_GROUPS = 100
SEALED_PROPOSALS_PER_GROUP = 10
SEALED_DATA_SEED = 20_260_808
SEALED_SPLIT_SEED = 88_051
SEALED_BOOTSTRAP_REPLICATES = 5_000
SEALED_BOOTSTRAP_SEED = 20_260_808
SEALED_BATCH_SIZE = 64
SEALED_NUM_THREADS = 4


from dadence_collision_gat.continuous_benchmark.swept_runtime import (  # noqa: E402
    analytical_empty_view_safe_logits,
    swept_aabb_agent_edge_mask,
    swept_aabb_obstacle_edge_mask,
)
from dadence_collision_gat.deployment_swept_finetune.contracts import (  # noqa: E402
    GRAPH_CONTRACT_ID,
    PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
    VIEW_AGENT,
    VIEW_ALL,
    VIEW_OBSTACLE,
    VIEWS,
)
from dadence_collision_gat.deployment_swept_finetune.data import (  # noqa: E402
    DatasetConfig,
    SplitFractions,
    build_dataset,
)
from dadence_collision_gat.deployment_swept_finetune.graph import (  # noqa: E402
    GraphSample,
    collate_graphs,
)
from dadence_collision_gat.deployment_swept_finetune.training import (  # noqa: E402
    load_source_checkpoint,
)


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256_payload(payload: object) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_payload(payload: Mapping[str, object], key: str) -> dict[str, object]:
    locked = dict(payload)
    if key in locked:
        raise ValueError(f"payload already contains reserved hash field {key}")
    locked[key] = _sha256_payload(locked)
    return locked


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(
            json.dumps(
                payload,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
            + b"\n"
        )
        handle.flush()
    temporary.replace(path)


def _atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(_canonical_bytes(dict(row)) + b"\n")
        handle.flush()
    temporary.replace(path)


def _threshold_logit(threshold: float) -> float:
    value = float(threshold)
    if not 0.0 < value < 1.0:
        raise ValueError("locked typed thresholds must lie strictly inside (0,1)")
    return math.log(value / (1.0 - value))


def _json_finite_or_none(value: float | torch.Tensor) -> float | None:
    """Encode analytical infinite margins without emitting invalid JSON."""

    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _implementation_lock() -> dict[str, object]:
    """Hash the evaluator and the source files that define its semantics."""

    sources = {
        "evaluator": Path(__file__).resolve(),
        "dataset_generator": PROJECT_ROOT
        / "dadence_collision_gat/deployment_swept_finetune/data.py",
        "graph_builder": PROJECT_ROOT
        / "dadence_collision_gat/deployment_swept_finetune/graph.py",
        "contracts": PROJECT_ROOT
        / "dadence_collision_gat/deployment_swept_finetune/contracts.py",
        "checkpoint_loader": PROJECT_ROOT
        / "dadence_collision_gat/deployment_swept_finetune/training.py",
        "runtime_edge_policy": PROJECT_ROOT
        / "dadence_collision_gat/continuous_benchmark/swept_runtime.py",
        "model": PROJECT_ROOT
        / "dadence_collision_gat/collision_gnn/model.py",
    }
    return {
        "source_files": {
            name: {
                "path": str(path),
                "sha256": _sha256_file(path),
            }
            for name, path in sources.items()
        },
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }


def _prepare_runtime_graph(graph: GraphSample) -> GraphSample:
    """Apply the exact edge broad phase used by the deployed typed runtime."""

    agent_edges = graph.edges[VIEW_AGENT]
    obstacle_edges = graph.edges[VIEW_OBSTACLE]
    agent_edges = agent_edges[
        :,
        swept_aabb_agent_edge_mask(graph.x, agent_edges),
    ]
    obstacle_edges = obstacle_edges[
        :,
        swept_aabb_obstacle_edge_mask(graph.x, obstacle_edges),
    ]

    all_edges = graph.edges[VIEW_ALL]
    all_mask = swept_aabb_agent_edge_mask(graph.x, all_edges)
    all_mask &= swept_aabb_obstacle_edge_mask(graph.x, all_edges)
    prepared = GraphSample(
        x=graph.x,
        edges={
            VIEW_ALL: all_edges[:, all_mask],
            VIEW_AGENT: agent_edges,
            VIEW_OBSTACLE: obstacle_edges,
        },
        receiver_mask=graph.receiver_mask,
        obstacle_mask=graph.obstacle_mask,
        labels=graph.labels,
        group_id=graph.group_id,
        variant=graph.variant,
        world_size=graph.world_size,
        selected_obstacle_ids=graph.selected_obstacle_ids,
        graph_contract_id=graph.graph_contract_id,
    )
    prepared.validate()
    return prepared


def _source_major_edges(
    graph: GraphSample,
    *,
    local_agent_edges: bool,
) -> dict[str, list[list[int]]]:
    """Recreate the edge ordering used by recorded runtime proposal hashes."""

    mover_count = int(graph.receiver_mask.sum())
    node_count = int(graph.x.size(0))
    allowed_agent_pairs = set(map(tuple, graph.edges[VIEW_AGENT].T.tolist()))
    allowed_obstacle_pairs = set(
        map(tuple, graph.edges[VIEW_OBSTACLE].T.tolist())
    )
    pairs: dict[str, list[tuple[int, int]]] = {view: [] for view in VIEWS}
    for source in range(node_count):
        for target in range(mover_count):
            if source == target:
                continue
            pair = source, target
            if source < mover_count:
                if local_agent_edges and pair not in allowed_agent_pairs:
                    continue
                pairs[VIEW_AGENT].append(pair)
                pairs[VIEW_ALL].append(pair)
            elif pair in allowed_obstacle_pairs:
                pairs[VIEW_OBSTACLE].append(pair)
                pairs[VIEW_ALL].append(pair)
    return {
        view: [
            [pair[0] for pair in pairs[view]],
            [pair[1] for pair in pairs[view]],
        ]
        for view in VIEWS
    }


def _proposal_hash_for_contract(graph: GraphSample, contract: str) -> str:
    if contract == PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID:
        local_agent_edges = False
    elif contract == GRAPH_CONTRACT_ID:
        local_agent_edges = True
    else:
        raise ValueError(f"unsupported proposal-hash graph contract: {contract}")
    return _sha256_payload(
        {
            "graph_contract_id": contract,
            "features": graph.x.tolist(),
            "edges": _source_major_edges(
                graph, local_agent_edges=local_agent_edges
            ),
        }
    )


def _read_source_manifest(path: Path) -> dict[str, object]:
    """Read a full source manifest or the hash-only export bundled here."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def _scene_hash_overlap_report(
    new_scene_hashes: Sequence[str],
    manifest_paths: Sequence[Path],
) -> dict[str, object]:
    new = set(map(str, new_scene_hashes))
    sources: list[dict[str, object]] = []
    all_recorded: set[str] = set()
    for path in manifest_paths:
        payload = _read_source_manifest(path)
        recorded = {
            str(scene_hash)
            for group in payload.get("groups", [])
            for scene_hash in group.get("scene_sha256", [])
        }
        all_recorded.update(recorded)
        sources.append(
            {
                "path": str(path.resolve()),
                "file_sha256": _sha256_file(path),
                "original_file_sha256": payload.get("original_file_sha256"),
                "dataset_contract_id": payload.get("dataset_contract_id"),
                "generator_version": payload.get("generator_version"),
                "recorded_scene_hashes": len(recorded),
            }
        )
    overlap = sorted(new & all_recorded)
    return {
        "status": "pass" if not overlap else "fail",
        "new_scene_hashes": len(new),
        "recorded_scene_hashes": len(all_recorded),
        "overlap_count": len(overlap),
        "overlap_sha256": overlap,
        "source_manifests": sources,
        "scope": (
            "Exact serialized scene-record hashes from recorded v4/v5/v6 "
            "deployment-generator manifests. These hashes include generator "
            "metadata and do not establish universal physical-geometry "
            "non-overlap with older or external data."
        ),
    }


def _proposal_overlap_report(
    graphs: Sequence[GraphSample],
    mining_manifest_paths: Sequence[Path],
) -> dict[str, object]:
    test_hashes_by_contract = {
        contract: {
            _proposal_hash_for_contract(graph, contract) for graph in graphs
        }
        for contract in (
            PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
            GRAPH_CONTRACT_ID,
        )
    }
    comparisons: list[dict[str, object]] = []
    total_overlap = 0
    for path in mining_manifest_paths:
        payload = _read_source_manifest(path)
        contract = str(payload.get("runtime_graph_contract_id", ""))
        records = payload.get("proposal_records", [])
        recorded = {
            str(record.get("proposal_sha256"))
            for record in records
            if isinstance(record, Mapping) and record.get("proposal_sha256")
        }
        if contract not in test_hashes_by_contract:
            comparisons.append(
                {
                    "path": str(path.resolve()),
                    "file_sha256": _sha256_file(path),
                    "original_file_sha256": payload.get("original_file_sha256"),
                    "runtime_graph_contract_id": contract,
                    "status": "not_comparable_graph_contract",
                    "recorded_proposal_hashes": len(recorded),
                }
            )
            continue
        overlap = sorted(recorded & test_hashes_by_contract[contract])
        total_overlap += len(overlap)
        comparisons.append(
            {
                "path": str(path.resolve()),
                "file_sha256": _sha256_file(path),
                "original_file_sha256": payload.get("original_file_sha256"),
                "runtime_graph_contract_id": contract,
                "status": "pass" if not overlap else "fail",
                "recorded_proposal_hashes": len(recorded),
                "new_proposal_hashes": len(test_hashes_by_contract[contract]),
                "overlap_count": len(overlap),
                "overlap_sha256": overlap,
            }
        )
    return {
        "status": "pass" if total_overlap == 0 else "fail",
        "comparisons": comparisons,
        "total_overlap_count": total_overlap,
        "scope": (
            "Exact feature-and-edge proposal hashes are compared only after "
            "reconstructing the recorded v2 or v3 graph contract and its "
            "source-major edge ordering. This cannot prove semantic "
            "non-overlap across other graph contracts, node orderings, or "
            "floating-point serializations; the independent data seed and "
            "scene-hash audit cover the generated-world identity."
        ),
    }


def _confusion_counts(
    records: Sequence[Mapping[str, object]],
    *,
    prediction_key: str,
    label_key: str,
) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for record in records:
        prediction = bool(record[prediction_key])
        label = bool(record[label_key])
        tp += int(prediction and label)
        fp += int(prediction and not label)
        tn += int(not prediction and not label)
        fn += int(not prediction and label)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def _metrics_from_counts(counts: Mapping[str, int | float]) -> dict[str, object]:
    tp = float(counts["tp"])
    fp = float(counts["fp"])
    tn = float(counts["tn"])
    fn = float(counts["fn"])
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0.0
        else None
    )
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "nodes": int(tp + fp + tn + fn),
        "positives": int(tp + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": _safe_ratio(tp + tn, tp + fp + tn + fn),
    }


def _derived_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF


def _bootstrap_metric(values: np.ndarray, metric: str) -> np.ndarray:
    tp, fp, tn, fn = (values[:, index] for index in range(4))
    if metric == "precision":
        numerator, denominator = tp, tp + fp
    elif metric == "recall":
        numerator, denominator = tp, tp + fn
    elif metric == "f1":
        numerator, denominator = 2.0 * tp, 2.0 * tp + fp + fn
    else:
        raise KeyError(metric)
    output = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def _cluster_bootstrap_ci(
    records: Sequence[Mapping[str, object]],
    *,
    prediction_key: str,
    label_key: str,
    replicates: int,
    seed: int,
    stratify_key: str | None = None,
) -> dict[str, object]:
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for record in records:
        grouped.setdefault(str(record["group_uid"]), []).append(record)
    if not grouped:
        raise ValueError("cluster bootstrap requires at least one world group")

    strata: dict[str, list[np.ndarray]] = {}
    for group_uid, group_records in sorted(grouped.items()):
        counts = _confusion_counts(
            group_records,
            prediction_key=prediction_key,
            label_key=label_key,
        )
        values = np.asarray(
            [counts["tp"], counts["fp"], counts["tn"], counts["fn"]],
            dtype=np.int64,
        )
        stratum = (
            str(group_records[0][stratify_key])
            if stratify_key is not None
            else "all"
        )
        if stratify_key is not None and any(
            str(record.get(stratify_key)) != stratum
            for record in group_records
        ):
            raise ValueError(f"group {group_uid} crosses bootstrap strata")
        strata.setdefault(stratum, []).append(values)

    rng = np.random.default_rng(seed)
    sampled_totals = np.zeros((replicates, 4), dtype=np.int64)
    stratum_counts: dict[str, int] = {}
    for stratum, rows in sorted(strata.items()):
        matrix = np.stack(rows, axis=0)
        stratum_counts[stratum] = int(matrix.shape[0])
        selections = rng.integers(
            0,
            matrix.shape[0],
            size=(replicates, matrix.shape[0]),
        )
        sampled_totals += matrix[selections].sum(axis=1)

    intervals: dict[str, object] = {}
    for metric in ("precision", "recall", "f1"):
        values = _bootstrap_metric(sampled_totals, metric)
        finite = values[np.isfinite(values)]
        intervals[metric] = {
            "lower": float(np.quantile(finite, 0.025)) if finite.size else None,
            "upper": float(np.quantile(finite, 0.975)) if finite.size else None,
            "valid_replicates": int(finite.size),
        }
    return {
        "method": "percentile_cluster_bootstrap_over_whole_world_groups",
        "confidence_level": 0.95,
        "replicates": int(replicates),
        "seed": int(seed),
        "stratify_key": stratify_key,
        "world_groups": len(grouped),
        "world_groups_by_stratum": stratum_counts,
        "intervals": intervals,
        "zero_error_note": (
            "A zero-error sample can produce a degenerate empirical cluster "
            "interval; raw confusion counts and support remain authoritative."
        ),
    }


TARGETS = {
    "deployed_typed_or": ("prediction_deployed_or", "label_all"),
    "agent_attribution": ("prediction_agent", "label_agent"),
    "obstacle_attribution": ("prediction_obstacle", "label_obstacle"),
    "all_view_diagnostic": ("prediction_all", "label_all"),
}


def _point_metrics(
    records: Sequence[Mapping[str, object]],
    prediction_key: str,
    label_key: str,
) -> dict[str, object]:
    return _metrics_from_counts(
        _confusion_counts(
            records,
            prediction_key=prediction_key,
            label_key=label_key,
        )
    )


def _breakdowns(
    records: Sequence[Mapping[str, object]],
    prediction_key: str,
    label_key: str,
) -> dict[str, object]:
    output: dict[str, object] = {}
    for field in (
        "world_size",
        "layout_type",
        "variant",
        "agent_count",
        "goal_count",
    ):
        values = sorted({str(record[field]) for record in records})
        output[field] = {
            value: _point_metrics(
                [record for record in records if str(record[field]) == value],
                prediction_key,
                label_key,
            )
            for value in values
        }
    return output


@torch.no_grad()
def _evaluate_graphs(
    model: torch.nn.Module,
    graphs: Sequence[GraphSample],
    group_metadata: Mapping[str, Mapping[str, object]],
    thresholds: Mapping[str, float],
    *,
    batch_size: int,
    device: torch.device,
    dataset_uid: str,
) -> list[dict[str, object]]:
    prepared = [_prepare_runtime_graph(graph) for graph in graphs]
    threshold_logits = {
        view: _threshold_logit(float(thresholds[view])) for view in VIEWS
    }
    records: list[dict[str, object]] = []
    model.eval()
    for start in range(0, len(prepared), batch_size):
        samples = prepared[start : start + batch_size]
        batch = collate_graphs(samples).to(device)
        logits: dict[str, torch.Tensor] = {}
        probabilities: dict[str, torch.Tensor] = {}
        predictions: dict[str, torch.Tensor] = {}
        for view in VIEWS:
            view_logits = model(batch.x, batch.edges[view])
            view_logits = analytical_empty_view_safe_logits(
                view_logits,
                batch.edges[view],
                batch.x,
            )[batch.receiver_mask]
            logits[view] = view_logits.cpu()
            probabilities[view] = torch.sigmoid(view_logits).cpu()
            predictions[view] = (
                view_logits >= threshold_logits[view]
            ).cpu()

        cursor = 0
        for sample in samples:
            receiver_count = int(sample.receiver_mask.sum())
            metadata = group_metadata[sample.group_id]
            group_uid = _sha256_payload(
                {
                    "dataset_uid": dataset_uid,
                    "internal_group_id": sample.group_id,
                }
            )
            for receiver_id in range(receiver_count):
                index = cursor + receiver_id
                prediction_agent = bool(predictions[VIEW_AGENT][index])
                prediction_obstacle = bool(predictions[VIEW_OBSTACLE][index])
                records.append(
                    {
                        "group_uid": group_uid,
                        "internal_group_id": sample.group_id,
                        "variant": sample.variant,
                        "world_size": int(sample.world_size),
                        "layout_type": str(metadata["layout_type"]),
                        "agent_count": int(metadata["agent_count"]),
                        "goal_count": int(metadata["goal_count"]),
                        "receiver_id": receiver_id,
                        "label_agent": bool(
                            sample.labels[VIEW_AGENT][receiver_id]
                        ),
                        "label_obstacle": bool(
                            sample.labels[VIEW_OBSTACLE][receiver_id]
                        ),
                        "label_all": bool(sample.labels[VIEW_ALL][receiver_id]),
                        "probability_agent": float(
                            probabilities[VIEW_AGENT][index]
                        ),
                        "probability_obstacle": float(
                            probabilities[VIEW_OBSTACLE][index]
                        ),
                        "probability_all": float(
                            probabilities[VIEW_ALL][index]
                        ),
                        "margin_logit_agent": _json_finite_or_none(
                            logits[VIEW_AGENT][index]
                            - threshold_logits[VIEW_AGENT]
                        ),
                        "margin_logit_obstacle": _json_finite_or_none(
                            logits[VIEW_OBSTACLE][index]
                            - threshold_logits[VIEW_OBSTACLE]
                        ),
                        "prediction_agent": prediction_agent,
                        "prediction_obstacle": prediction_obstacle,
                        "prediction_deployed_or": (
                            prediction_agent or prediction_obstacle
                        ),
                        "prediction_all": bool(predictions[VIEW_ALL][index]),
                    }
                )
            cursor += receiver_count
    return records


def _discover_scene_manifests() -> list[Path]:
    return sorted((PROJECT_ROOT / "evidence/continuous/overlap_sources").glob("*.scenes.json.gz"))


def _discover_mining_manifests() -> list[Path]:
    return sorted((PROJECT_ROOT / "evidence/continuous/overlap_sources").glob("*.proposals.json.gz"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.set_defaults(
        world_groups=SEALED_WORLD_GROUPS,
        proposals_per_group=SEALED_PROPOSALS_PER_GROUP,
        data_seed=SEALED_DATA_SEED,
        split_seed=SEALED_SPLIT_SEED,
        bootstrap_replicates=SEALED_BOOTSTRAP_REPLICATES,
        bootstrap_seed=SEALED_BOOTSTRAP_SEED,
        batch_size=SEALED_BATCH_SIZE,
        num_threads=SEALED_NUM_THREADS,
        device="cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    output = args.output.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"evaluation output exists and is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_sha256 = _sha256_file(checkpoint)
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            "checkpoint SHA-256 mismatch: expected "
            f"{EXPECTED_CHECKPOINT_SHA256}, got {checkpoint_sha256}"
        )
    protocol = _locked_payload(
        {
            "schema_version": SCHEMA_VERSION,
            "locked_before_dataset_generation_and_model_load": True,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "expected_embedded_thresholds": EXPECTED_THRESHOLDS,
            "edge_policy": EDGE_POLICY,
            "decision": "agent_threshold_warning_OR_obstacle_threshold_warning",
            "weights_frozen": True,
            "training_performed": False,
            "calibration_performed": False,
            "model_selection_performed": False,
            "dataset": {
                "world_groups": int(args.world_groups),
                "proposals_per_group": int(args.proposals_per_group),
                "data_seed": int(args.data_seed),
                "split_seed": int(args.split_seed),
                "split": "all_test_no_train_validation_or_calibration",
            },
            "bootstrap": {
                "replicates": int(args.bootstrap_replicates),
                "seed": int(args.bootstrap_seed),
                "cluster": "whole_world_group",
                "aggregate_stratification": "world_size",
            },
            "device": args.device,
            "num_threads": int(args.num_threads),
            "batch_size": int(args.batch_size),
            "implementation": _implementation_lock(),
        },
        "protocol_sha256",
    )
    _atomic_write_json(output / "protocol_lock.json", protocol)

    # Generate and exact-label every graph before loading any model weights.
    fractions = SplitFractions(train=0.0, validation=0.0, calibration=0.0, test=1.0)
    dataset_config = DatasetConfig(
        world_groups=args.world_groups,
        proposals_per_group=args.proposals_per_group,
        data_seed=args.data_seed,
        split_seed=args.split_seed,
        fractions=fractions,
    )
    bundle = build_dataset(dataset_config, progress=True)
    bundle.assert_group_disjoint()
    if any(bundle.graphs[split] for split in ("train", "validation", "calibration")):
        raise AssertionError("sealed evaluation generated a non-test split")
    graphs = bundle.graphs["test"]
    expected_graphs = args.world_groups * args.proposals_per_group
    if len(graphs) != expected_graphs:
        raise AssertionError(
            f"expected {expected_graphs} test graphs, generated {len(graphs)}"
        )
    group_records = bundle.manifest["groups"]
    if len(group_records) != args.world_groups:
        raise AssertionError("generated world-group count drifted")
    group_metadata = {
        str(record["group_id"]): record for record in group_records
    }
    scene_hashes = [
        str(scene_hash)
        for record in group_records
        for scene_hash in record["scene_sha256"]
    ]
    if len(scene_hashes) != len(set(scene_hashes)):
        raise RuntimeError(
            "new sealed test contains duplicate serialized scene records"
        )
    dataset_uid = _sha256_payload(
        {
            "generator_manifest_sha256": bundle.manifest["manifest_sha256"],
            "protocol_sha256": protocol["protocol_sha256"],
        }
    )
    dataset_artifact = _locked_payload(
        {
            "schema_version": SCHEMA_VERSION,
            "dataset_uid": dataset_uid,
            "protocol_sha256": protocol["protocol_sha256"],
            "all_test_split_verified": True,
            "generator_manifest": bundle.manifest,
        },
        "artifact_sha256",
    )
    _atomic_write_json(output / "dataset_manifest.json", dataset_artifact)

    scene_manifests = _discover_scene_manifests()
    if not scene_manifests:
        raise FileNotFoundError("no recorded v4/v5/v6 source scene manifests found")
    scene_audit = _scene_hash_overlap_report(scene_hashes, scene_manifests)
    mining_manifests = _discover_mining_manifests()
    if not mining_manifests:
        raise FileNotFoundError("no recorded development proposal hashes found")
    proposal_audit = _proposal_overlap_report(graphs, mining_manifests)
    overlap_audit = _locked_payload(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol["protocol_sha256"],
            "dataset_uid": dataset_uid,
            "seed_namespace": {
                "new_data_seed": int(args.data_seed),
                "recorded_data_seeds": [20_260_731, 20_260_804],
                "is_distinct_from_recorded_generator_seeds": (
                    args.data_seed not in (20_260_731, 20_260_804)
                ),
            },
            "scene_hash_audit": scene_audit,
            "proposal_hash_audit": proposal_audit,
            "claim_scope": (
                "Fresh seed-disjoint generator records with zero exact "
                "serialized-scene overlap against recorded v4/v5/v6 "
                "manifests and zero exact proposal overlap against comparable "
                "v2/v3 mining manifests. Universal physical-scene "
                "independence is not claimed."
            ),
        },
        "artifact_sha256",
    )
    _atomic_write_json(output / "overlap_audit.json", overlap_audit)
    if (
        scene_audit["status"] != "pass"
        or proposal_audit["status"] != "pass"
        or not overlap_audit["seed_namespace"][
            "is_distinct_from_recorded_generator_seeds"
        ]
    ):
        raise RuntimeError("sealed-test overlap audit failed before model load")

    # Only now may the frozen model be loaded.
    torch.set_num_threads(args.num_threads)
    random.seed(args.bootstrap_seed)
    np.random.seed(args.bootstrap_seed)
    torch.manual_seed(args.bootstrap_seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    model, checkpoint_payload = load_source_checkpoint(checkpoint, device)
    if _sha256_file(checkpoint) != checkpoint_sha256:
        raise RuntimeError("checkpoint changed between protocol lock and model load")
    embedded_thresholds = checkpoint_payload.get("thresholds")
    if not isinstance(embedded_thresholds, Mapping):
        raise ValueError("checkpoint has no embedded typed thresholds")
    thresholds = {view: float(embedded_thresholds[view]) for view in VIEWS}
    if any(
        not math.isclose(
            thresholds[view], EXPECTED_THRESHOLDS[view], rel_tol=0.0, abs_tol=1.0e-15
        )
        for view in VIEWS
    ):
        raise ValueError(
            f"checkpoint threshold lock mismatch: {thresholds!r}"
        )

    records = _evaluate_graphs(
        model,
        graphs,
        group_metadata,
        thresholds,
        batch_size=args.batch_size,
        device=device,
        dataset_uid=dataset_uid,
    )
    expected_receivers = int(
        bundle.manifest["summaries"]["test"]["receiver_nodes"]
    )
    if len(records) != expected_receivers:
        raise AssertionError("receiver prediction count drifted")
    _atomic_write_jsonl(output / "receiver_predictions.jsonl", records)

    target_metrics: dict[str, object] = {}
    for target, (prediction_key, label_key) in TARGETS.items():
        overall = _point_metrics(records, prediction_key, label_key)
        overall["confidence_interval"] = _cluster_bootstrap_ci(
            records,
            prediction_key=prediction_key,
            label_key=label_key,
            replicates=args.bootstrap_replicates,
            seed=_derived_seed(args.bootstrap_seed, f"overall:{target}"),
            stratify_key="world_size",
        )
        target_metrics[target] = {
            "overall": overall,
            "breakdowns": _breakdowns(records, prediction_key, label_key),
        }

    # Add cluster intervals to the primary deployed decision's stratified rows.
    primary = target_metrics["deployed_typed_or"]
    prediction_key, label_key = TARGETS["deployed_typed_or"]
    for field, rows in primary["breakdowns"].items():
        for value, point in rows.items():
            subset = [
                record for record in records if str(record[field]) == value
            ]
            point["confidence_interval"] = _cluster_bootstrap_ci(
                subset,
                prediction_key=prediction_key,
                label_key=label_key,
                replicates=args.bootstrap_replicates,
                seed=_derived_seed(
                    args.bootstrap_seed, f"primary:{field}:{value}"
                ),
            )

    metrics_artifact = _locked_payload(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol["protocol_sha256"],
            "dataset_uid": dataset_uid,
            "checkpoint_sha256": checkpoint_sha256,
            "thresholds": thresholds,
            "edge_policy": EDGE_POLICY,
            "primary_result": "deployed_typed_or",
            "all_view_role": "diagnostic_only_not_deployed",
            "targets": target_metrics,
        },
        "artifact_sha256",
    )
    _atomic_write_json(output / "metrics.json", metrics_artifact)

    artifact_names = (
        "protocol_lock.json",
        "dataset_manifest.json",
        "overlap_audit.json",
        "receiver_predictions.jsonl",
        "metrics.json",
    )
    summary = _locked_payload(
        {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "output_dir": str(output),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "protocol_sha256": protocol["protocol_sha256"],
            "dataset_uid": dataset_uid,
            "world_groups": int(args.world_groups),
            "graphs": len(graphs),
            "receiver_decisions": len(records),
            "primary_metrics": target_metrics["deployed_typed_or"]["overall"],
            "runtime_seconds": time.perf_counter() - started,
            "artifacts": {
                name: {
                    "path": str((output / name).resolve()),
                    "file_sha256": _sha256_file(output / name),
                }
                for name in artifact_names
            },
        },
        "run_summary_sha256",
    )
    _atomic_write_json(output / "run_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
