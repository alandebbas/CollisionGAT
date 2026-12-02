from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch

from dadence_collision_gat.closed_loop_finetune.contracts import (
    DEVELOPMENT_EPISODE_INDICES,
    DEVELOPMENT_SUITES,
)
from dadence_collision_gat.closed_loop_finetune.mining import (
    ClosedLoopProposalObserver,
    selective_warning_policy_for_protocol,
    _label_hash,
    _proposal_hash,
    _serialize_graph,
    _sha256_payload,
    deserialize_graph,
    select_locked_development_scenarios,
)
from dadence_collision_gat.closed_loop_finetune.training import (
    ClosedLoopFineTuneConfig,
    _MinedSample,
    _positive_support_by_view,
    _positive_supported_closed_loop_views,
    _positive_stratified_batches,
    _selection_key,
    class_normalized_binary_loss,
    fixed_node_weights,
    run_closed_loop_finetune,
    source_positive_logit_retention_loss,
)
from dadence_collision_gat.collision_gnn.model import (
    MultiHeadPairwiseAttentionGAT,
)
from dadence_collision_gat.collision_gnn.runtime import (
    SELECTIVE_WARNING_POLICY_MOVING_ONLY,
    SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
)
from dadence_collision_gat.continuous_benchmark.protocol import (
    MOVING_ONLY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
)
from dadence_collision_gat.continuous_benchmark.swept_runtime import (
    SweptTypedFeatureAdapter,
    to_declared_position_features,
)
from dadence_collision_gat.deployment_swept_finetune.contracts import (
    CANONICAL_ARCHITECTURE,
    DATASET_CONTRACT_ID,
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    VIEWS,
)
from dadence_collision_gat.deployment_swept_finetune.data import (
    DatasetConfig,
    build_dataset,
)
from dadence_collision_gat.deployment_swept_finetune.graph import GraphSample
from dadence_collision_gat.deployment_swept_finetune.training import (
    collect_outputs,
    sha256_file,
    zero_false_negative_threshold,
)


def _hash(payload: object) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _locked_manifest() -> dict[str, object]:
    episodes = []
    for suite in DEVELOPMENT_SUITES:
        for index in DEVELOPMENT_EPISODE_INDICES:
            scenario = {
                "protocol_version": PROTOCOL_VERSION,
                "suite": suite,
                "episode_index": index,
                "episode_id": f"{suite}-{index}",
                "source_sha256": f"map-{suite}-{index}",
            }
            scenario["scenario_sha256"] = _hash(scenario)
            episodes.append(scenario)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "episodes": episodes,
    }
    manifest["manifest_sha256"] = _hash(manifest)
    return manifest


def _tiny_mined_sample(
    sample_id: int,
    *,
    agent_positive: bool = False,
    obstacle_positive: bool = False,
) -> _MinedSample:
    agent = float(agent_positive)
    obstacle = float(obstacle_positive)
    agent_edges = (
        torch.tensor([[1, 0], [0, 1]], dtype=torch.long)
        if agent_positive
        else torch.empty((2, 0), dtype=torch.long)
    )
    obstacle_edges = (
        torch.tensor([[2], [0]], dtype=torch.long)
        if obstacle_positive
        else torch.empty((2, 0), dtype=torch.long)
    )
    all_edges = torch.cat((agent_edges, obstacle_edges), dim=1)
    graph = GraphSample(
        x=torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.0],
                [0.4 if agent_positive else 2.0, 0.0,
                 0.4 if agent_positive else 2.0, 0.0, 0.0, 0.22, 0.0],
                [0.0 if obstacle_positive else 4.0, 0.0,
                 0.0 if obstacle_positive else 4.0, 0.0, 0.0, 0.50, 1.0],
            ],
            dtype=torch.float32,
        ),
        edges={
            "all": all_edges,
            "agent": agent_edges,
            "obstacle": obstacle_edges,
        },
        receiver_mask=torch.tensor([True, True, False]),
        obstacle_mask=torch.tensor([False, False, True]),
        labels={
            "all": torch.tensor(
                [float(agent_positive or obstacle_positive), agent, 0.0]
            ),
            "agent": torch.tensor([agent, agent, 0.0]),
            "obstacle": torch.tensor([obstacle, 0.0, 0.0]),
        },
        group_id=f"tiny-{sample_id}",
        variant="batching-test",
        world_size=10.0,
        selected_obstacle_ids=(),
    )
    graph.validate()
    return _MinedSample(
        graph=graph,
        source_probabilities={
            view: torch.tensor([0.1, 0.1], dtype=torch.float32)
            for view in VIEWS
        },
        occurrence_count=1,
        episode_index=0,
        suite="batching-test",
        proposal_sha256=f"proposal-{sample_id}",
    )


class ClosedLoopFineTuneTests(unittest.TestCase):
    def test_mining_uses_protocol_locked_selective_warning_policy(self) -> None:
        self.assertEqual(
            selective_warning_policy_for_protocol(
                MOVING_ONLY_PROTOCOL_VERSION
            ),
            SELECTIVE_WARNING_POLICY_MOVING_ONLY,
        )
        self.assertEqual(
            selective_warning_policy_for_protocol(PROTOCOL_VERSION),
            SELECTIVE_WARNING_POLICY_REACHABLE_HELD_RECEIVER,
        )

    def test_dev_selector_accepts_only_zero_through_four(self) -> None:
        manifest = _locked_manifest()
        # A held-out record may exist in the full benchmark manifest, but the
        # mining selector must never return it.
        held_out = {
            "protocol_version": PROTOCOL_VERSION,
            "suite": "divided_world_1",
            "episode_index": 5,
            "episode_id": "held-out",
            "source_sha256": "held-out-map",
        }
        held_out["scenario_sha256"] = _hash(held_out)
        manifest["episodes"].append(held_out)
        manifest.pop("manifest_sha256")
        manifest["manifest_sha256"] = _hash(manifest)

        selected = select_locked_development_scenarios(manifest)

        self.assertEqual(len(selected), 10)
        self.assertEqual(
            {int(scene["episode_index"]) for scene in selected},
            set(DEVELOPMENT_EPISODE_INDICES),
        )
        self.assertTrue(all(int(scene["episode_index"]) < 5 for scene in selected))

    def test_dev_selector_fails_closed_on_missing_scene(self) -> None:
        manifest = _locked_manifest()
        manifest["episodes"] = manifest["episodes"][:-1]
        manifest.pop("manifest_sha256")
        manifest["manifest_sha256"] = _hash(manifest)
        with self.assertRaisesRegex(ValueError, "missing locked development"):
            select_locked_development_scenarios(manifest)

    def test_typed_observer_is_transparent_and_records_one_mixed_proposal(self) -> None:
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7,
            hidden_dim=64,
            num_heads=4,
            dropout=0.10,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias.fill_(4.0)
        model.eval()
        adapter = SweptTypedFeatureAdapter(
            model,
            agent_threshold=0.5,
            obstacle_threshold=0.5,
        ).eval()
        observer = ClosedLoopProposalObserver(
            adapter,
            thresholds={"all": 0.5, "agent": 0.5, "obstacle": 0.5},
        ).eval()
        observer.begin_episode(
            {
                "episode_id": "dev-scene",
                "suite": "divided_world_1",
                "episode_index": 0,
                "scenario_sha256": "scene-sha",
                "source_sha256": "map-sha",
                "world_size": 50.0,
                "goal_count": 1,
            }
        )
        # One agent moves safely and one waits: an actual mixed proposal type.
        runtime_x = torch.tensor(
            [
                [-0.45, 0.0, -1.0, 0.0, 0.50, 0.22, 0.0],
                [0.45, 0.0, 0.0, 0.0, 0.00, 0.22, 0.0],
            ],
            dtype=torch.float32,
        )
        edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        expected_logits, expected_attention = adapter(
            runtime_x, edges, return_attention=True
        )
        logits, attention = observer(runtime_x, edges, return_attention=True)

        self.assertTrue(torch.equal(logits, expected_logits))
        self.assertTrue(torch.equal(attention, expected_attention))
        self.assertEqual(len(observer.records), 1)
        record = observer.records[0]
        self.assertTrue(record["mixed_move_wait"])
        self.assertEqual(record["map_sha256"], "map-sha")
        self.assertEqual(record["scenario_sha256"], "scene-sha")
        self.assertEqual(record["runtime_inference_mode"], "typed_agent_or_obstacle")
        self.assertEqual(record["runtime_false_positive_ids"], [0, 1])
        self.assertEqual(record["false_positive_ids"]["all"], [0, 1])
        graph = deserialize_graph(record["graph"])
        self.assertEqual(
            graph.labels["all"][graph.receiver_mask].tolist(),
            [0.0, 0.0],
        )

    def test_observer_preserves_exact_runtime_nodes_and_centering(self) -> None:
        """Prevent double-centering and loss of edge-isolated obstacles."""

        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7,
            hidden_dim=64,
            num_heads=4,
            dropout=0.10,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias.fill_(4.0)
        adapter = SweptTypedFeatureAdapter(
            model.eval(),
            agent_threshold=0.5,
            obstacle_threshold=0.5,
        ).eval()
        observer = ClosedLoopProposalObserver(
            adapter,
            thresholds={"all": 0.5, "agent": 0.5, "obstacle": 0.5},
        ).eval()
        observer.begin_episode(
            {
                "episode_id": "nonzero-centroid",
                "suite": "synthetic_squares",
                "episode_index": 0,
                "scenario_sha256": "scene-centroid-sha",
                "source_sha256": "map-centroid-sha",
                "world_size": 50.0,
                "goal_count": 1,
            }
        )
        runtime_x = torch.tensor(
            [
                [6.3, 7.1, 1.0, 0.0, 0.5, 0.22, 0.0],
                [7.2, 7.1, 0.0, 1.0, 0.5, 0.22, 0.0],
                [11.7, 6.8, -1.0, 0.0, 0.5, 0.22, 0.0],
                [40.0, 42.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        # Every agent sends to the other agents, while the far obstacle is
        # present in the runtime graph but removed by the attainable-edge mask.
        edges = torch.tensor(
            [
                [0, 0, 1, 1, 2, 2, 3, 3, 3],
                [1, 2, 0, 2, 0, 1, 0, 1, 2],
            ],
            dtype=torch.long,
        )
        expected = adapter(runtime_x, edges)
        observed = observer(runtime_x, edges)

        self.assertTrue(torch.equal(observed, expected))
        self.assertEqual(len(observer.records), 1)
        graph = deserialize_graph(observer.records[0]["graph"])
        self.assertEqual(graph.x.size(0), runtime_x.size(0))
        self.assertTrue(
            torch.equal(graph.x, to_declared_position_features(runtime_x))
        )
        self.assertEqual(int(graph.obstacle_mask.sum()), 1)
        self.assertEqual(graph.edges["obstacle"].size(1), 0)

    def test_fixed_weights_give_hard_negatives_uncancelled_pressure(self) -> None:
        config = ClosedLoopFineTuneConfig()
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
        source = torch.tensor([0.95, 0.10, 0.90, 0.10])
        weights = fixed_node_weights(
            labels,
            source,
            threshold=0.5,
            config=config,
        )
        self.assertEqual(
            weights.tolist(),
            [
                config.hard_false_positive_weight,
                config.ordinary_negative_weight,
                config.positive_weight,
                config.false_negative_weight,
            ],
        )
        # Adding a second hard negative adds its full fixed weight; it does not
        # change or inflate the weights of the existing positive examples.
        extended = fixed_node_weights(
            torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]),
            torch.tensor([0.95, 0.90, 0.10, 0.90, 0.10]),
            threshold=0.5,
            config=config,
        )
        self.assertEqual(float(extended[3]), float(weights[2]))
        self.assertEqual(float(extended[4]), float(weights[3]))
        self.assertEqual(
            float(extended[:3].sum() - weights[:2].sum()),
            config.hard_false_positive_weight,
        )

    def test_class_normalization_is_invariant_to_duplicate_hard_negatives(
        self,
    ) -> None:
        logits = torch.tensor([0.25, 1.0], requires_grad=True)
        labels = torch.tensor([1.0, 0.0])
        weights = torch.tensor([4.0, 8.0])
        base = class_normalized_binary_loss(
            logits,
            labels,
            weights,
            positive_class_weight=2.0,
            negative_class_weight=1.0,
        )
        duplicate_count = 200
        duplicated = class_normalized_binary_loss(
            torch.cat((logits[:1], logits[1:].repeat(duplicate_count))),
            torch.cat((labels[:1], labels[1:].repeat(duplicate_count))),
            torch.cat((weights[:1], weights[1:].repeat(duplicate_count))),
            positive_class_weight=2.0,
            negative_class_weight=1.0,
        )
        self.assertTrue(torch.allclose(base, duplicated, atol=2.0e-7, rtol=0.0))

    def test_zero_fn_recalibration_absorbs_a_global_score_shift(self) -> None:
        calibration_labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
        shifted_calibration = torch.tensor([0.35, 0.30, 0.10, 0.05])
        fixed_source_threshold = 0.60
        fixed_recall = float(
            (
                (shifted_calibration >= fixed_source_threshold)
                & calibration_labels.bool()
            ).sum()
        ) / int(calibration_labels.sum())
        threshold, report = zero_false_negative_threshold(
            shifted_calibration,
            calibration_labels,
        )
        shifted_dev = torch.tensor([0.45, 0.34, 0.20, 0.08])
        dev_labels = torch.tensor([1.0, 1.0, 0.0, 0.0]).bool()
        calibrated_recall = float(
            ((shifted_dev >= threshold) & dev_labels).sum()
        ) / int(dev_labels.sum())

        self.assertEqual(fixed_recall, 0.0)
        self.assertEqual(report["fn"], 0)
        self.assertAlmostEqual(threshold, 0.30, places=6)
        self.assertEqual(calibrated_recall, 1.0)

    def test_source_positive_retention_is_one_sided_and_worst_case(self) -> None:
        logits = torch.logit(
            torch.tensor([0.80, 0.95, 0.01], requires_grad=True)
        )
        logits.retain_grad()
        labels = torch.tensor([1.0, 1.0, 0.0])
        source = torch.tensor([0.90, 0.90, 0.999])
        loss = source_positive_logit_retention_loss(
            logits,
            labels,
            source,
            threshold=0.50,
            logit_margin=0.0,
        )
        loss.backward()

        self.assertGreater(float(loss.detach()), 0.0)
        self.assertLess(float(logits.grad[0]), 0.0)
        self.assertEqual(float(logits.grad[1]), 0.0)
        self.assertEqual(float(logits.grad[2]), 0.0)

        safe_logits = torch.logit(torch.tensor([0.91, 0.95, 0.01]))
        zero = source_positive_logit_retention_loss(
            safe_logits,
            labels,
            source,
            threshold=0.50,
            logit_margin=0.0,
        )
        self.assertEqual(float(zero), 0.0)

        duplicated = source_positive_logit_retention_loss(
            torch.cat((logits.detach(), safe_logits[1:2].repeat(200))),
            torch.cat((labels, torch.ones(200))),
            torch.cat((source, torch.full((200,), 0.90))),
            threshold=0.50,
            logit_margin=0.0,
        )
        self.assertTrue(torch.allclose(loss.detach(), duplicated, rtol=0.0, atol=1e-7))

    def test_source_retention_keeps_absolute_threshold_floor(self) -> None:
        loss = source_positive_logit_retention_loss(
            torch.logit(torch.tensor([0.51])),
            torch.tensor([1.0]),
            torch.tensor([0.40]),
            threshold=0.50,
            logit_margin=0.15,
        )
        self.assertGreater(float(loss), 0.0)

    def test_original_source_threshold_fn_makes_epoch_ineligible(self) -> None:
        def report(*, fp: int, fn: int = 0) -> dict[str, dict[str, float | int]]:
            return {
                view: {
                    "recall": 1.0,
                    "fp": fp,
                    "fn": fn if view == "obstacle" else 0,
                    "mean_probability_on_exact_safe": 0.1,
                }
                for view in VIEWS
            }

        source = report(fp=10)
        improved = report(fp=1)
        eligible_key = _selection_key(source, source, source, source, source, 0.0)
        ineligible_key = _selection_key(
            improved,
            source,
            improved,
            source,
            report(fp=1, fn=1),
            0.0,
        )

        self.assertEqual(eligible_key[0], 1)
        self.assertEqual(ineligible_key[0], 0)
        self.assertGreater(eligible_key, ineligible_key)

    def test_closed_loop_batches_all_have_agent_or_all_positive_graph(self) -> None:
        samples = [
            _tiny_mined_sample(index, agent_positive=index in (0, 1))
            for index in range(15)
        ]
        first = _positive_stratified_batches(
            samples,
            4,
            seed=91,
            mode="closed_loop_agent_or_all",
        )
        second = _positive_stratified_batches(
            samples,
            4,
            seed=91,
            mode="closed_loop_agent_or_all",
        )

        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(
            [[item.proposal_sha256 for item in batch] for batch in first.batches],
            [[item.proposal_sha256 for item in batch] for batch in second.batches],
        )
        self.assertTrue(
            all(
                any(
                    _positive_views.intersection(("agent", "all"))
                    for _positive_views in (
                        {
                            view
                            for view in VIEWS
                            if bool(
                                item.graph.labels[view][
                                    item.graph.receiver_mask
                                ].any()
                            )
                        }
                        for item in batch
                    )
                )
                for batch in first.batches
            )
        )
        self.assertEqual(
            {item.proposal_sha256 for batch in first.batches for item in batch},
            {item.proposal_sha256 for item in samples},
        )

    def test_replay_batches_cover_every_positive_bearing_view(self) -> None:
        samples = [
            _tiny_mined_sample(0, agent_positive=True),
            _tiny_mined_sample(1, obstacle_positive=True),
            *[_tiny_mined_sample(index) for index in range(2, 11)],
        ]
        plan = _positive_stratified_batches(
            samples,
            4,
            seed=123,
            mode="every_positive_replay_view",
        )

        self.assertEqual(
            plan.metrics["required_positive_strata"],
            ["agent", "all", "obstacle"],
        )
        for batch in plan.batches:
            covered = {
                view
                for view in VIEWS
                if any(
                    bool(item.graph.labels[view][item.graph.receiver_mask].any())
                    for item in batch
                )
            }
            self.assertEqual(covered, set(VIEWS))
        self.assertEqual(
            {item.proposal_sha256 for batch in plan.batches for item in batch},
            {item.proposal_sha256 for item in samples},
        )

    def test_negative_only_closed_loop_view_is_identified(self) -> None:
        closed_loop = [
            _tiny_mined_sample(0, agent_positive=True),
            _tiny_mined_sample(1),
        ]
        support = _positive_support_by_view(closed_loop)

        self.assertGreater(support["agent"]["positive_nodes"], 0)
        self.assertGreater(support["all"]["positive_nodes"], 0)
        self.assertEqual(
            support["obstacle"],
            {"positive_graphs": 0, "positive_nodes": 0},
        )
        optimized, _, replay_support = _positive_supported_closed_loop_views(
            closed_loop,
            [
                _tiny_mined_sample(2, agent_positive=True),
                _tiny_mined_sample(3, obstacle_positive=True),
            ],
        )
        self.assertEqual(optimized, ("all", "agent"))
        self.assertGreater(replay_support["obstacle"]["positive_nodes"], 0)

    def test_negative_only_view_requires_positive_train_replay(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "require positive generic TRAIN replay"
        ):
            _positive_supported_closed_loop_views(
                [_tiny_mined_sample(0, agent_positive=True)],
                [_tiny_mined_sample(1, agent_positive=True)],
            )

    def test_one_epoch_pipeline_rebuilds_calibration_and_keeps_architecture(self) -> None:
        test_threads = 1
        torch.set_num_threads(test_threads)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        dataset_config = DatasetConfig(world_groups=4)
        dataset = build_dataset(dataset_config)
        graph = next(
            candidate
            for candidate in dataset.graphs["train"]
            if bool(
                candidate.labels["agent"][candidate.receiver_mask].any()
                or candidate.labels["all"][candidate.receiver_mask].any()
            )
        )
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7,
            hidden_dim=64,
            num_heads=4,
            dropout=0.10,
        ).eval()
        calibration_outputs = collect_outputs(
            model,
            dataset.graphs["calibration"],
            batch_size=32,
            device=torch.device("cpu"),
        )
        thresholds = {
            view: zero_false_negative_threshold(
                *calibration_outputs[view]
            )[0]
            for view in VIEWS
        }
        with torch.no_grad():
            probabilities = {
                view: torch.sigmoid(
                    model(graph.x, graph.edges[view])[graph.receiver_mask]
                ).cpu()
                for view in VIEWS
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_directory = root / "source"
            source_directory.mkdir()
            source_manifest = source_directory / "dataset_manifest.json"
            source_manifest.write_text(
                json.dumps(dataset.manifest, sort_keys=True), encoding="utf-8"
            )
            source = source_directory / "source.pt"
            torch.save(
                {
                    "model_contract_id": MODEL_CONTRACT_ID,
                    "graph_contract_id": GRAPH_CONTRACT_ID,
                    "geometry_contract_id": GEOMETRY_CONTRACT_ID,
                    "feature_names": list(FEATURE_NAMES),
                    "architecture": dict(CANONICAL_ARCHITECTURE),
                    "state_dict": model.state_dict(),
                    "thresholds": thresholds,
                    "metadata": {
                        "dataset_contract_id": DATASET_CONTRACT_ID,
                        "dataset_config": {
                            **asdict(dataset_config),
                            "fractions": asdict(dataset_config.fractions),
                        },
                        "dataset_manifest": source_manifest.name,
                        "dataset_manifest_sha256": dataset.manifest[
                            "manifest_sha256"
                        ],
                    },
                },
                source,
            )

            records = []
            summaries = []
            for suite in DEVELOPMENT_SUITES:
                for index in DEVELOPMENT_EPISODE_INDICES:
                    scenario_sha = f"scene-{suite}-{index}"
                    summaries.append({"scenario_sha256": scenario_sha})
                    records.append(
                        {
                            "episode_id": f"{suite}-{index}",
                            "suite": suite,
                            "episode_index": index,
                            "scenario_sha256": scenario_sha,
                            "map_sha256": f"map-{suite}-{index}",
                            "proposal_sha256": _proposal_hash(graph),
                            "exact_label_sha256": _label_hash(graph),
                            "occurrence_count": 1,
                            "source_probabilities": probabilities,
                            "graph": _serialize_graph(graph),
                        }
                    )
            mining_directory = root / "mining"
            mining_directory.mkdir()
            tensors = mining_directory / "mined_proposals.pt"
            torch.save(
                {
                    "mining_contract_id": (
                        "locked_dev_0_4_actual_controller_proposals__"
                        "exact_swept_raw7_per_receiver_graph_v1"
                    ),
                    "records": records,
                },
                tensors,
            )
            mining_manifest = {
                "mining_contract_id": (
                    "locked_dev_0_4_actual_controller_proposals__"
                    "exact_swept_raw7_per_receiver_graph_v1"
                ),
                "source_checkpoint_sha256": sha256_file(source),
                "source_thresholds": thresholds,
                "data_usage": {
                    "held_out_episode_indices_used": [],
                    "maximum_allowed_episode_index": 4,
                },
                "episode_summaries": summaries,
                "mined_proposals_file": tensors.name,
                "mined_proposals_file_sha256": sha256_file(tensors),
            }
            mining_manifest["manifest_sha256"] = _sha256_payload(
                mining_manifest
            )
            mining_path = mining_directory / "mining_manifest.json"
            mining_path.write_text(
                json.dumps(mining_manifest, sort_keys=True), encoding="utf-8"
            )

            summary = run_closed_loop_finetune(
                mining_manifest=mining_path,
                source_checkpoint=source,
                output_directory=root / "candidate",
                config=ClosedLoopFineTuneConfig(
                    epochs=1,
                    batch_size=4,
                    generic_train_replay_groups=1,
                    num_threads=test_threads,
                ),
            )
            checkpoint = torch.load(
                summary["checkpoint"], map_location="cpu", weights_only=False
            )
            history = json.loads(
                (root / "candidate" / "fine_tuning_history.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["parameter_count"], 29_381)
            self.assertEqual(
                checkpoint["architecture"]["num_heads"], 4
            )
            self.assertFalse(
                checkpoint["architecture"]["engineered_relative_features"]
            )
            self.assertEqual(summary["held_out_episode_indices_used"], [])
            self.assertTrue(
                checkpoint["metadata"][
                    "thresholds_calibrated_per_epoch_before_selection"
                ]
            )
            self.assertFalse(
                checkpoint["metadata"]["epoch_selection_policy"][
                    "mining_thresholds_used_for_selection"
                ]
            )
            self.assertEqual(
                checkpoint["thresholds"], summary["selected_pair_thresholds"]
            )
            self.assertEqual(
                checkpoint["thresholds"],
                history["epochs"][summary["selected_epoch"]][
                    "selection_thresholds"
                ],
            )
            for epoch_record in history["epochs"]:
                self.assertIn("selection_thresholds", epoch_record)
                self.assertIn(
                    "validation_at_selection_thresholds", epoch_record
                )
                self.assertTrue(
                    all(
                        epoch_record["calibration_at_selection_thresholds"][
                            view
                        ]["fn"]
                        == 0
                        for view in VIEWS
                    )
                )
            for epoch_record in history["epochs"][1:]:
                batching = epoch_record["training"][
                    "positive_stratified_batching"
                ]
                self.assertEqual(
                    batching["closed_loop"]["required_positive_strata"],
                    ["agent_or_all"],
                )
                self.assertIn(
                    "obstacle",
                    batching["generic_train_replay"][
                        "required_positive_strata"
                    ],
                )
                self.assertTrue(
                    batching["closed_loop"][
                        "all_batches_satisfy_positive_strata"
                    ]
                )
                self.assertTrue(
                    batching["generic_train_replay"][
                        "all_batches_satisfy_positive_strata"
                    ]
                )
                self.assertEqual(
                    batching["closed_loop"]["batch_count"],
                    batching["generic_train_replay"]["batch_count"],
                )
                view_support = epoch_record["training"]["view_support"]
                self.assertTrue(view_support["closed_loop_optimized_views"])
                self.assertTrue(
                    all(
                        view_support["closed_loop"][view]["positive_nodes"] > 0
                        for view in view_support["closed_loop_optimized_views"]
                    )
                )
                self.assertTrue(
                    all(
                        view_support["closed_loop"][view]["positive_nodes"] == 0
                        for view in view_support["closed_loop_skipped_views"]
                    )
                )
            self.assertEqual(
                summary["source_dataset_provenance"][
                    "generated_source_split_roles"
                ],
                ["calibration_full", "train_replay_subset"],
            )
            replay = summary["generic_train_replay"]
            self.assertEqual(replay["source_split"], "train")
            self.assertEqual(replay["selected_group_count"], 1)
            selected_group = replay["selected_group_ids"][0]
            self.assertEqual(
                dataset.manifest["split_assignments"][selected_group],
                "train",
            )
            self.assertTrue(replay["whole_world_groups"])
            self.assertFalse(replay["selection_uses_model_outputs"])
            self.assertFalse(replay["validation_groups_generated"])
            self.assertFalse(replay["test_groups_generated"])
            self.assertFalse(
                summary["source_dataset_provenance"][
                    "full_train_split_generated"
                ]
            )
            self.assertFalse(
                summary["source_dataset_provenance"][
                    "validation_split_generated"
                ]
            )
            self.assertFalse(
                summary["source_dataset_provenance"][
                    "test_split_generated"
                ]
            )
            self.assertTrue((root / "candidate" / "calibration.json").is_file())


if __name__ == "__main__":
    unittest.main()
