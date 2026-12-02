"""Mine exact-labelled proposals from locked development controller runs.

The observer wraps the frozen swept runtime and delegates every forward call
unchanged.  It records the raw graph presented by the controller, computes
exact synchronous swept labels offline, and scores the same proposal under
the full, agent-only, and obstacle-only sender views.  Consequently repair
candidates and selective mixed move/wait proposals are collected without
altering controller decisions.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..continuous_benchmark.benchmark import (
    selective_warning_policy_for_protocol,
)
from ..continuous_benchmark.protocol import SUPPORTED_PROTOCOL_VERSIONS
from ..continuous_benchmark.simulation import run_episode
from ..continuous_benchmark.swept_runtime import (
    SweptFeatureAdapter,
    SweptTypedFeatureAdapter,
    analytical_empty_view_safe_logits,
    load_swept_runtime_bundle,
    load_swept_typed_runtime_bundle,
    swept_attainable_agent_edge_mask,
    swept_attainable_obstacle_edge_mask,
    to_declared_position_features,
)
from ..deployment_swept_finetune.contracts import (
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
    VIEWS,
)
from ..deployment_swept_finetune.graph import (
    GraphSample,
    Mover,
    SquareSender,
    exact_swept_labels,
)
from ..deployment_swept_finetune.training import sha256_file
from .contracts import (
    DEVELOPMENT_EPISODE_INDICES,
    DEVELOPMENT_SUITES,
    MINING_CONTRACT_ID,
    MINING_SCHEMA_VERSION,
)


_EPS = 1.0e-8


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


def _threshold_logit(threshold: float) -> float:
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError("typed mining thresholds must lie inside [0, 1]")
    if value == 0.0:
        return -math.inf
    if value == 1.0:
        return math.inf
    return math.log(value / (1.0 - value))


def _write_json_atomic(path: Path, payload: object) -> None:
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


def _save_torch_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_embedded_hash(
    payload: Mapping[str, object],
    *,
    hash_key: str,
    description: str,
) -> None:
    recorded = str(payload.get(hash_key, ""))
    unhashed = dict(payload)
    unhashed.pop(hash_key, None)
    computed = _sha256_payload(unhashed)
    if not recorded or recorded != computed:
        raise ValueError(f"invalid {description} SHA-256 lock")


def select_locked_development_scenarios(
    manifest: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Return exactly indices 0--4 from both locked benchmark suites.

    The function fails closed if a requested scene is missing, duplicated, or
    hash-invalid.  It never accepts episode index 5 or above.
    """

    _validate_embedded_hash(
        manifest,
        hash_key="manifest_sha256",
        description="benchmark manifest",
    )
    if str(manifest.get("protocol_version")) not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ValueError("unsupported continuous benchmark protocol")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, Sequence):
        raise ValueError("benchmark manifest episodes must be a sequence")

    selected: dict[tuple[str, int], dict[str, object]] = {}
    required = {
        (suite, index)
        for suite in DEVELOPMENT_SUITES
        for index in DEVELOPMENT_EPISODE_INDICES
    }
    for raw in episodes:
        if not isinstance(raw, Mapping):
            raise ValueError("each benchmark episode must be a mapping")
        suite = str(raw.get("suite"))
        index = int(raw.get("episode_index", -1))
        key = (suite, index)
        if key not in required:
            continue
        if key in selected:
            raise ValueError(f"duplicate locked development episode {key}")
        scenario = dict(raw)
        _validate_embedded_hash(
            scenario,
            hash_key="scenario_sha256",
            description=f"scenario {suite}:{index}",
        )
        selected[key] = scenario
    missing = sorted(required - set(selected))
    if missing:
        raise ValueError(f"missing locked development episodes: {missing}")
    ordered = tuple(
        selected[(suite, index)]
        for suite in DEVELOPMENT_SUITES
        for index in DEVELOPMENT_EPISODE_INDICES
    )
    if any(int(scene["episode_index"]) >= 5 for scene in ordered):
        raise AssertionError("held-out episode leaked into development mining")
    return ordered


def _proposal_hash(graph: GraphSample) -> str:
    payload = {
        "graph_contract_id": graph.graph_contract_id,
        "features": graph.x.tolist(),
        "edges": {view: graph.edges[view].tolist() for view in VIEWS},
    }
    return _sha256_payload(payload)


def _label_hash(graph: GraphSample) -> str:
    return _sha256_payload(
        {
            view: graph.labels[view][graph.receiver_mask].tolist()
            for view in VIEWS
        }
    )


def _serialize_graph(graph: GraphSample) -> dict[str, object]:
    return {
        "x": graph.x.cpu(),
        "edges": {view: graph.edges[view].cpu() for view in VIEWS},
        "receiver_mask": graph.receiver_mask.cpu(),
        "obstacle_mask": graph.obstacle_mask.cpu(),
        "labels": {view: graph.labels[view].cpu() for view in VIEWS},
        "group_id": graph.group_id,
        "variant": graph.variant,
        "world_size": graph.world_size,
        "selected_obstacle_ids": graph.selected_obstacle_ids,
        "graph_contract_id": graph.graph_contract_id,
    }


def deserialize_graph(payload: Mapping[str, object]) -> GraphSample:
    graph = GraphSample(
        x=payload["x"].clone(),  # type: ignore[union-attr]
        edges={
            view: payload["edges"][view].clone()  # type: ignore[index,union-attr]
            for view in VIEWS
        },
        receiver_mask=payload["receiver_mask"].clone(),  # type: ignore[union-attr]
        obstacle_mask=payload["obstacle_mask"].clone(),  # type: ignore[union-attr]
        labels={
            view: payload["labels"][view].clone()  # type: ignore[index,union-attr]
            for view in VIEWS
        },
        group_id=str(payload["group_id"]),
        variant=str(payload["variant"]),
        world_size=float(payload["world_size"]),
        selected_obstacle_ids=tuple(
            int(value) for value in payload["selected_obstacle_ids"]  # type: ignore[union-attr]
        ),
        graph_contract_id=str(payload["graph_contract_id"]),
    )
    graph.validate()
    return graph


class ClosedLoopProposalObserver(nn.Module):
    """Transparent swept-runtime wrapper with offline exact labelling.

    The observer sits outside either runtime adapter, so the typed adapter's
    two internal view forwards are captured as one joint proposal.
    """

    def __init__(
        self,
        runtime_adapter: SweptFeatureAdapter | SweptTypedFeatureAdapter,
        *,
        thresholds: Mapping[str, float],
    ) -> None:
        super().__init__()
        if not isinstance(
            runtime_adapter, (SweptFeatureAdapter, SweptTypedFeatureAdapter)
        ):
            raise TypeError("closed-loop mining requires a swept runtime adapter")
        if set(thresholds) != set(VIEWS):
            raise ValueError("source checkpoint must provide all three thresholds")
        self.runtime_adapter = runtime_adapter
        self.thresholds = {view: float(thresholds[view]) for view in VIEWS}
        self._scenario: dict[str, object] | None = None
        self._call_index = 0
        self._records: dict[tuple[str, str], dict[str, object]] = {}

    @property
    def runtime_inference_mode(self) -> str:
        if isinstance(self.runtime_adapter, SweptTypedFeatureAdapter):
            return "typed_agent_or_obstacle"
        return "single_full_view"

    def begin_episode(self, scenario: Mapping[str, object]) -> None:
        self._scenario = dict(scenario)
        self._call_index = 0

    @property
    def records(self) -> tuple[dict[str, object], ...]:
        return tuple(
            self._records[key]
            for key in sorted(self._records)
        )

    def _build_exact_graph(
        self,
        runtime_x: torch.Tensor,
        runtime_edges: torch.Tensor,
    ) -> GraphSample:
        if self._scenario is None:
            raise RuntimeError("begin_episode must precede model inference")
        swept_x = to_declared_position_features(runtime_x).detach().cpu()
        obstacle_mask = swept_x[:, 6] >= 0.5
        mover_indices = torch.nonzero(~obstacle_mask, as_tuple=False).view(-1)
        obstacle_indices = torch.nonzero(obstacle_mask, as_tuple=False).view(-1)
        if mover_indices.numel() == 0:
            raise ValueError("observed graph has no receiving agents")
        movers = tuple(
            Mover(
                agent_id=int(local_id),
                current=tuple(float(v) for v in swept_x[node, :2]),
                declared=tuple(float(v) for v in swept_x[node, 2:4]),
                radius=float(swept_x[node, 5]),
            )
            for local_id, node in enumerate(mover_indices.tolist())
        )
        obstacles = tuple(
            SquareSender(
                obstacle_id=1000 + local_id,
                center=tuple(float(v) for v in swept_x[node, :2]),
                half_size=float(swept_x[node, 5]),
            )
            for local_id, node in enumerate(obstacle_indices.tolist())
        )
        exact = exact_swept_labels(movers, obstacles)
        receiver_mask = ~obstacle_mask
        if runtime_edges.ndim != 2 or runtime_edges.size(0) != 2:
            raise ValueError("observed runtime edges must have shape [2, edges]")
        edges = runtime_edges.detach().cpu()
        obstacle_sources = obstacle_mask[edges[0]]
        obstacle_attainable = swept_attainable_obstacle_edge_mask(
            swept_x, edges
        )
        agent_edge_mask = ~obstacle_sources
        if self.runtime_adapter.local_agent_edges:
            agent_edge_mask &= swept_attainable_agent_edge_mask(
                swept_x, edges
            )
        obstacle_edge_mask = obstacle_sources & obstacle_attainable
        labels: dict[str, torch.Tensor] = {}
        for view in VIEWS:
            values = torch.zeros(swept_x.size(0), dtype=torch.float32)
            values[receiver_mask] = torch.as_tensor(
                exact[view], dtype=torch.float32
            )
            labels[view] = values
        graph = GraphSample(
            # Preserve the exact adapter input. Re-centering a second time can
            # move float32 values by ~1e-5 and is unnecessary because the
            # runtime adapter has already centered on receiving agents.
            x=swept_x,
            edges={
                "all": edges[:, agent_edge_mask | obstacle_edge_mask],
                "agent": edges[:, agent_edge_mask],
                "obstacle": edges[:, obstacle_edge_mask],
            },
            receiver_mask=receiver_mask,
            obstacle_mask=obstacle_mask,
            labels=labels,
            group_id=str(self._scenario["episode_id"]),
            variant="closed_loop_controller_state",
            world_size=float(self._scenario["world_size"]),
            selected_obstacle_ids=tuple(
                1000 + index for index in range(len(obstacles))
            ),
            graph_contract_id=(
                GRAPH_CONTRACT_ID
                if self.runtime_adapter.local_agent_edges
                else PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID
            ),
        )
        graph.validate()
        return graph

    @torch.no_grad()
    def _capture(
        self,
        runtime_x: torch.Tensor,
        runtime_edges: torch.Tensor,
        runtime_output: object,
    ) -> None:
        if self._scenario is None:
            raise RuntimeError("begin_episode must precede model inference")
        graph = self._build_exact_graph(runtime_x, runtime_edges)
        device = next(self.runtime_adapter.model.parameters()).device
        source_probabilities: dict[str, torch.Tensor] = {}
        source_logits: dict[str, torch.Tensor] = {}
        physical_edges: dict[str, torch.Tensor] = {
            "agent": graph.edges["agent"][:,
                swept_attainable_agent_edge_mask(
                    graph.x, graph.edges["agent"]
                )
            ],
            "obstacle": graph.edges["obstacle"],
        }
        physical_all_mask = swept_attainable_agent_edge_mask(
            graph.x, graph.edges["all"]
        ) & swept_attainable_obstacle_edge_mask(
            graph.x, graph.edges["all"]
        )
        physical_edges["all"] = graph.edges["all"][:, physical_all_mask]
        for view in VIEWS:
            logits = self.runtime_adapter.model(
                graph.x.to(device),
                graph.edges[view].to(device),
                return_attention=False,
            )
            logits = analytical_empty_view_safe_logits(
                logits,
                physical_edges[view].to(device),
                graph.x.to(device),
            )
            receiver_logits = logits[graph.receiver_mask.to(device)]
            source_logits[view] = receiver_logits.detach().cpu()
            source_probabilities[view] = torch.sigmoid(
                receiver_logits
            ).detach().cpu()

        runtime_logits = (
            runtime_output[0]
            if isinstance(runtime_output, tuple)
            else runtime_output
        )
        mover_count = int(graph.receiver_mask.sum())
        runtime_logits = runtime_logits[:mover_count].detach().cpu()
        if isinstance(self.runtime_adapter, SweptTypedFeatureAdapter):
            expected_runtime_logits = torch.maximum(
                source_logits["agent"]
                - torch.tensor(
                    _threshold_logit(self.thresholds["agent"]),
                    dtype=source_logits["agent"].dtype,
                ),
                source_logits["obstacle"]
                - torch.tensor(
                    _threshold_logit(self.thresholds["obstacle"]),
                    dtype=source_logits["obstacle"].dtype,
                ),
            )
        else:
            expected_runtime_logits = source_logits["all"]
        if not torch.allclose(
            runtime_logits,
            expected_runtime_logits,
            atol=3.0e-5,
            rtol=2.0e-6,
        ):
            maximum_error = float(
                torch.max(torch.abs(runtime_logits - expected_runtime_logits))
            )
            edge_counts = {
                view: int(graph.edges[view].size(1)) for view in VIEWS
            }
            raise AssertionError(
                "offline scores do not match runtime decision logits: "
                f"mode={self.runtime_inference_mode}, "
                f"nodes={graph.x.size(0)}, movers={mover_count}, "
                f"edges={edge_counts}, "
                f"max_abs_error={maximum_error:.9g}, "
                f"runtime={runtime_logits.tolist()}, "
                f"expected={expected_runtime_logits.tolist()}"
            )

        false_positive_ids: dict[str, list[int]] = {}
        false_negative_ids: dict[str, list[int]] = {}
        positive_ids: dict[str, list[int]] = {}
        informative = False
        for view in VIEWS:
            labels = graph.labels[view][graph.receiver_mask].bool()
            predictions = source_probabilities[view] >= self.thresholds[view]
            false_positive_ids[view] = torch.nonzero(
                predictions & ~labels, as_tuple=False
            ).view(-1).tolist()
            false_negative_ids[view] = torch.nonzero(
                ~predictions & labels, as_tuple=False
            ).view(-1).tolist()
            positive_ids[view] = torch.nonzero(
                labels, as_tuple=False
            ).view(-1).tolist()
            informative = informative or bool(false_positive_ids[view]) or bool(
                positive_ids[view]
            )
        if isinstance(self.runtime_adapter, SweptTypedFeatureAdapter):
            runtime_predictions = (
                source_probabilities["agent"] >= self.thresholds["agent"]
            ) | (
                source_probabilities["obstacle"]
                >= self.thresholds["obstacle"]
            )
        else:
            runtime_predictions = (
                source_probabilities["all"] >= self.thresholds["all"]
            )
        exact_all = graph.labels["all"][graph.receiver_mask].bool()
        runtime_false_positive_ids = torch.nonzero(
            runtime_predictions & ~exact_all, as_tuple=False
        ).view(-1).tolist()
        runtime_false_negative_ids = torch.nonzero(
            ~runtime_predictions & exact_all, as_tuple=False
        ).view(-1).tolist()
        informative = informative or bool(runtime_false_positive_ids)
        self._call_index += 1
        if not informative:
            return

        proposal_sha256 = _proposal_hash(graph)
        scenario_sha256 = str(self._scenario["scenario_sha256"])
        key = scenario_sha256, proposal_sha256
        steps = graph.x[graph.receiver_mask, 4]
        mixed_move_wait = bool((steps <= _EPS).any() and (steps > _EPS).any())
        if key in self._records:
            record = self._records[key]
            record["occurrence_count"] = int(record["occurrence_count"]) + 1
            record["forward_call_indices"].append(self._call_index)  # type: ignore[union-attr]
            return

        record = {
            "episode_id": str(self._scenario["episode_id"]),
            "suite": str(self._scenario["suite"]),
            "episode_index": int(self._scenario["episode_index"]),
            "scenario_sha256": scenario_sha256,
            "map_sha256": str(self._scenario["source_sha256"]),
            "proposal_sha256": proposal_sha256,
            "exact_label_sha256": _label_hash(graph),
            "occurrence_count": 1,
            "forward_call_indices": [self._call_index],
            "mixed_move_wait": mixed_move_wait,
            "runtime_inference_mode": self.runtime_inference_mode,
            "runtime_false_positive_ids": runtime_false_positive_ids,
            "runtime_false_negative_ids": runtime_false_negative_ids,
            "false_positive_ids": false_positive_ids,
            "false_negative_ids": false_negative_ids,
            "exact_positive_ids": positive_ids,
            "source_probabilities": {
                view: source_probabilities[view].clone() for view in VIEWS
            },
            "graph": _serialize_graph(graph),
        }
        self._records[key] = record

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        output = self.runtime_adapter(
            x,
            edge_index,
            return_attention=return_attention,
        )
        self._capture(x, edge_index, output)
        return output


def _json_record(record: Mapping[str, object]) -> dict[str, object]:
    return {
        key: (
            {
                view: [float(value) for value in values]
                for view, values in value.items()  # type: ignore[union-attr]
            }
            if key == "source_probabilities"
            else value
        )
        for key, value in record.items()
        if key != "graph"
    }


def mine_locked_development_proposals(
    *,
    benchmark_manifest: Path,
    source_checkpoint: Path,
    output_directory: Path,
    runtime_contract: str = "swept_typed_raw7",
    typed_threshold_artifact: Path | None = None,
) -> dict[str, object]:
    """Run only the ten locked dev episodes and save informative proposals."""

    output = output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = benchmark_manifest.expanduser().resolve(strict=True)
    source_path = source_checkpoint.expanduser().resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenarios = select_locked_development_scenarios(manifest)

    if runtime_contract == "swept_typed_raw7":
        runtime_adapter, runtime_payload, device, threshold = (
            load_swept_typed_runtime_bundle(
                source_path,
                threshold_artifact=typed_threshold_artifact,
            )
        )
    elif runtime_contract == "swept_raw7":
        if typed_threshold_artifact is not None:
            raise ValueError(
                "typed_threshold_artifact requires swept_typed_raw7"
            )
        runtime_adapter, runtime_payload, device, threshold = (
            load_swept_runtime_bundle(source_path)
        )
    else:
        raise ValueError(
            "runtime_contract must be swept_raw7 or swept_typed_raw7"
        )
    checkpoint_thresholds = runtime_payload.get("thresholds")
    if not isinstance(checkpoint_thresholds, Mapping):
        raise ValueError("source checkpoint has no typed threshold mapping")
    thresholds = {
        view: float(checkpoint_thresholds[view]) for view in VIEWS
    }
    if runtime_contract == "swept_typed_raw7":
        effective_typed = runtime_payload.get("typed_view_thresholds")
        if not isinstance(effective_typed, Mapping):
            raise ValueError("typed runtime effective thresholds are missing")
        thresholds["agent"] = float(effective_typed["agent"])
        thresholds["obstacle"] = float(effective_typed["obstacle"])
    observer = ClosedLoopProposalObserver(
        runtime_adapter,
        thresholds=thresholds,
    )
    observed_bundle = observer, runtime_payload, device, threshold
    episode_summaries: list[dict[str, object]] = []
    for scenario in scenarios:
        observer.begin_episode(scenario)
        warning_policy = selective_warning_policy_for_protocol(
            scenario["protocol_version"]
        )
        result = run_episode(
            scenario,
            observed_bundle,
            retain_trace=False,
            selective_warning_policy=warning_policy,
        )
        controller_summary = dict(result["summary"])
        # Wall-clock timing is machine-dependent and is not part of the data
        # identity. Every decision-relevant counter remains hash-locked.
        controller_summary.pop("wall_seconds", None)
        episode_summaries.append(
            {
                "episode_id": str(scenario["episode_id"]),
                "suite": str(scenario["suite"]),
                "episode_index": int(scenario["episode_index"]),
                "scenario_sha256": str(scenario["scenario_sha256"]),
                "map_sha256": str(scenario["source_sha256"]),
                "controller_summary": controller_summary,
            }
        )

    records = list(observer.records)
    if not records:
        raise RuntimeError("no informative closed-loop proposals were mined")
    dataset_path = output / "mined_proposals.pt"
    dataset_payload = {
        "mining_contract_id": MINING_CONTRACT_ID,
        "model_contract_id": MODEL_CONTRACT_ID,
        "graph_contract_id": GRAPH_CONTRACT_ID,
        "geometry_contract_id": GEOMETRY_CONTRACT_ID,
        "feature_names": list(FEATURE_NAMES),
        "source_thresholds": {
            view: float(thresholds[view]) for view in VIEWS
        },
        "observed_runtime_contract": runtime_contract,
        "observed_runtime_inference_mode": runtime_payload.get(
            "runtime_inference_mode", "single_full_view"
        ),
        "typed_threshold_source": runtime_payload.get("typed_threshold_source"),
        "typed_threshold_artifact": runtime_payload.get(
            "typed_threshold_artifact"
        ),
        "records": records,
    }
    _save_torch_atomic(dataset_path, dataset_payload)

    view_counts: dict[str, Counter[str]] = {
        view: Counter() for view in VIEWS
    }
    for record in records:
        for view in VIEWS:
            view_counts[view]["false_positive_nodes"] += len(
                record["false_positive_ids"][view]  # type: ignore[index]
            )
            view_counts[view]["false_negative_nodes"] += len(
                record["false_negative_ids"][view]  # type: ignore[index]
            )
            view_counts[view]["exact_positive_nodes"] += len(
                record["exact_positive_ids"][view]  # type: ignore[index]
            )
    proposal_records = [_json_record(record) for record in records]
    dataset_identity = {
        "proposal_records": proposal_records,
        "episode_summaries": episode_summaries,
    }
    mining_manifest: dict[str, object] = {
        "schema_version": MINING_SCHEMA_VERSION,
        "mining_contract_id": MINING_CONTRACT_ID,
        "source_checkpoint_sha256": sha256_file(source_path),
        "source_checkpoint_path_recorded_for_provenance_only": str(source_path),
        "source_benchmark_manifest_sha256": str(
            manifest["manifest_sha256"]
        ),
        "source_benchmark_manifest_file_sha256": sha256_file(manifest_path),
        "source_benchmark_manifest_path_recorded_for_provenance_only": str(
            manifest_path
        ),
        "scenario_manifest_checkpoint_is_not_a_data_selector": True,
        "data_usage": {
            "purpose": "development_only_closed_loop_fine_tuning",
            "suites": list(DEVELOPMENT_SUITES),
            "episode_indices_per_suite": list(DEVELOPMENT_EPISODE_INDICES),
            "held_out_episode_indices_used": [],
            "maximum_allowed_episode_index": 4,
            "controller_states": (
                "every actual model forward, including repair candidates and "
                "mixed move/wait selective revalidation"
            ),
            "selection_rule": (
                "retain a unique proposal when any view has a source false "
                "positive or any exact positive recall anchor"
            ),
            "runtime_decisions_modified_by_observer": False,
            "typed_internal_forwards_collapsed_to_one_proposal": (
                runtime_contract == "swept_typed_raw7"
            ),
        },
        "exact_label_contract": (
            "synchronous swept disc-disc and Euclidean swept disc-square"
        ),
        "source_thresholds": {
            view: float(thresholds[view]) for view in VIEWS
        },
        "observed_runtime_contract": runtime_contract,
        "observed_runtime_inference_mode": observer.runtime_inference_mode,
        "runtime_model_contract_id": runtime_payload.get("model_contract_id"),
        "runtime_graph_contract_id": runtime_payload.get("graph_contract_id"),
        "runtime_feature_adapter": runtime_payload.get(
            "runtime_feature_adapter"
        ),
        "runtime_typed_fusion": runtime_payload.get("typed_fusion"),
        "typed_threshold_source": runtime_payload.get(
            "typed_threshold_source"
        ),
        "typed_threshold_artifact": runtime_payload.get(
            "typed_threshold_artifact"
        ),
        "episode_summaries": episode_summaries,
        "unique_proposals": len(records),
        "proposal_occurrences": sum(
            int(record["occurrence_count"]) for record in records
        ),
        "mixed_move_wait_unique_proposals": sum(
            bool(record["mixed_move_wait"]) for record in records
        ),
        "runtime_false_positive_nodes": sum(
            len(record["runtime_false_positive_ids"]) for record in records
        ),
        "runtime_false_negative_nodes": sum(
            len(record["runtime_false_negative_ids"]) for record in records
        ),
        "view_counts": {
            view: dict(sorted(view_counts[view].items())) for view in VIEWS
        },
        "proposal_records": proposal_records,
        "dataset_identity_sha256": _sha256_payload(dataset_identity),
        "mined_proposals_file": dataset_path.name,
        "mined_proposals_file_sha256": sha256_file(dataset_path),
    }
    mining_manifest["manifest_sha256"] = _sha256_payload(mining_manifest)
    manifest_output = output / "mining_manifest.json"
    _write_json_atomic(manifest_output, mining_manifest)
    return mining_manifest


def load_mined_dataset(
    mining_manifest: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    manifest_path = mining_manifest.expanduser().resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_embedded_hash(
        manifest,
        hash_key="manifest_sha256",
        description="mining manifest",
    )
    if manifest.get("mining_contract_id") != MINING_CONTRACT_ID:
        raise ValueError("mining contract mismatch")
    usage = manifest.get("data_usage")
    if not isinstance(usage, Mapping):
        raise ValueError("mining manifest has no data-usage lock")
    if list(usage.get("held_out_episode_indices_used", [])):
        raise ValueError("held-out episode use is forbidden")
    if int(usage.get("maximum_allowed_episode_index", -1)) != 4:
        raise ValueError("development episode ceiling must be four")
    dataset_path = manifest_path.parent / str(manifest["mined_proposals_file"])
    if sha256_file(dataset_path) != str(
        manifest["mined_proposals_file_sha256"]
    ):
        raise ValueError("mined proposal tensor file hash mismatch")
    payload = torch.load(dataset_path, map_location="cpu", weights_only=False)
    if payload.get("mining_contract_id") != MINING_CONTRACT_ID:
        raise ValueError("mined tensor payload contract mismatch")
    records = list(payload["records"])
    if any(int(record["episode_index"]) >= 5 for record in records):
        raise ValueError("held-out proposal leaked into mined tensor payload")
    for record in records:
        graph = deserialize_graph(record["graph"])
        if _proposal_hash(graph) != str(record["proposal_sha256"]):
            raise ValueError("stored proposal SHA-256 does not match graph")
        if _label_hash(graph) != str(record["exact_label_sha256"]):
            raise ValueError("stored exact-label SHA-256 does not match graph")
        if str(record["scenario_sha256"]) not in {
            str(item["scenario_sha256"])
            for item in manifest["episode_summaries"]
        }:
            raise ValueError("proposal references an unrecorded scenario")
    return manifest, records


__all__ = [
    "ClosedLoopProposalObserver",
    "deserialize_graph",
    "load_mined_dataset",
    "mine_locked_development_proposals",
    "select_locked_development_scenarios",
]
