from __future__ import annotations

from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path

import torch

from dadence_collision_gat.collision_gnn.model import (
    MultiHeadPairwiseAttentionGAT,
)
from dadence_collision_gat.deployment_swept_finetune.contracts import (
    CANONICAL_ARCHITECTURE,
    FEATURE_NAMES,
    GEOMETRY_CONTRACT_ID,
    GRAPH_CONTRACT_ID,
    LEGACY_GRAPH_CONTRACT_ID,
    MODEL_CONTRACT_ID,
    PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
)
from dadence_collision_gat.deployment_swept_finetune.data import (
    DatasetConfig,
    VARIANTS,
    _World,
    _build_world,
    _obstacle_probe,
    _scenes_for_world,
    build_dataset,
)
from dadence_collision_gat.deployment_swept_finetune.graph import (
    Mover,
    ProposalScene,
    SquareSender,
    build_graph,
    exact_swept_labels,
    validate_scene,
)
from dadence_collision_gat.deployment_swept_finetune.training import (
    FineTuneConfig,
    bounded_false_negative_threshold,
    collect_outputs,
    f2_optimal_threshold,
    load_source_checkpoint,
    run_finetune,
    zero_false_negative_threshold,
)
from dadence_collision_gat.deployment_swept_finetune.threshold_candidates import (
    derive_threshold_candidates,
)
from dadence_collision_gat.deployment_swept_finetune.threshold_artifact import (
    load_typed_threshold_artifact,
)


class DeploymentSweptFineTuneTests(unittest.TestCase):
    def test_exact_labels_detect_crossing_but_not_rounded_corner_miss(self) -> None:
        crossing = (
            Mover(0, (4.0, 5.0), (6.0, 5.0), 0.2),
            Mover(1, (5.0, 4.0), (5.0, 6.0), 0.2),
        )
        labels = exact_swept_labels(crossing, ())
        self.assertEqual(labels["agent"].tolist(), [1.0, 1.0])

        corner_miss = (Mover(0, (5.3, 5.8), (5.8, 5.3), 0.2),)
        obstacle = (SquareSender(1000, (5.0, 5.0), 0.4),)
        labels = exact_swept_labels(corner_miss, obstacle)
        self.assertEqual(labels["obstacle"].tolist(), [0.0])

    def test_graph_has_raw_seven_features_and_local_obstacle_senders(self) -> None:
        scene = ProposalScene(
            group_id="unit-world",
            variant="obstacle_probe",
            world_size=25.0,
            movers=(Mover(0, (3.0, 3.0), (4.0, 3.0), 0.22),),
            obstacles=(
                SquareSender(1000, (4.5, 3.0), 0.30),
                SquareSender(1001, (20.0, 20.0), 0.50),
            ),
            goal_count=1,
        )
        graph = build_graph(scene)
        self.assertEqual(graph.x.shape[1], len(FEATURE_NAMES))
        self.assertEqual(graph.selected_obstacle_ids, (1000,))
        self.assertEqual(graph.x.shape[0], 2)
        self.assertEqual(float(graph.labels["obstacle"][0]), 1.0)
        # No pairwise distance, clearance, or goal column was introduced.
        self.assertEqual(len(FEATURE_NAMES), 7)

    def test_obstacle_edges_are_selected_per_receiver(self) -> None:
        scene = ProposalScene(
            group_id="per-receiver-world",
            variant="obstacle_probe",
            world_size=25.0,
            movers=(
                Mover(0, (1.0, 5.0), (1.9, 5.0), 0.2),
                Mover(1, (10.0, 5.0), (10.0, 5.0), 0.2),
            ),
            obstacles=(SquareSender(1000, (2.5, 5.0), 0.5),),
            goal_count=1,
        )

        graph = build_graph(scene)

        obstacle_pairs = set(map(tuple, graph.edges["obstacle"].T.tolist()))
        agent_pairs = set(map(tuple, graph.edges["agent"].T.tolist()))
        full_pairs = set(map(tuple, graph.edges["all"].T.tolist()))
        self.assertEqual(graph.selected_obstacle_ids, (1000,))
        self.assertEqual(obstacle_pairs, {(2, 0)})
        # The agents are farther apart than both one-step sweeps plus radii,
        # so graph v3 removes these physically impossible sender edges too.
        self.assertEqual(agent_pairs, set())
        self.assertEqual(full_pairs, agent_pairs | obstacle_pairs)
        self.assertEqual(graph.labels["obstacle"][:2].tolist(), [1.0, 0.0])

    def test_agent_edges_retain_every_exact_positive_tangency(self) -> None:
        scene = ProposalScene(
            group_id="agent-tangent-world",
            variant="crossing",
            world_size=25.0,
            movers=(
                Mover(0, (0.0, 0.0), (1.0, 0.0), 0.2),
                Mover(1, (2.4, 0.0), (1.4, 0.0), 0.2),
            ),
            obstacles=(),
            goal_count=1,
        )

        graph = build_graph(scene)

        self.assertEqual(
            set(map(tuple, graph.edges["agent"].T.tolist())),
            {(0, 1), (1, 0)},
        )
        self.assertEqual(graph.labels["agent"][:2].tolist(), [1.0, 1.0])

    def test_obstacle_probe_skips_a_side_blocked_by_obstacle_1006(self) -> None:
        """Regression for the failed 300-group preflight.

        The historical probe only checked world bounds.  Its left-side
        injection beside obstacle 1000 therefore began inside obstacle 1006.
        The fixed probe must reject that side and select another valid one.
        """

        starts = (
            (2.0, 2.0),
            (2.0, 5.0),
            (2.0, 8.0),
            (22.0, 2.0),
            (22.0, 5.0),
            (22.0, 8.0),
            (2.0, 20.0),
        )
        nominal = tuple(
            Mover(index, start, (start[0] + 0.5, start[1]), 0.22)
            for index, start in enumerate(starts)
        )
        world = _World(
            group_id="probe-regression-world",
            seed=1,
            world_size=25.0,
            starts=starts,
            goals=((12.5, 12.5),),
            assigned_goal_indices=(0,) * len(starts),
            obstacles=(
                SquareSender(1000, (10.0, 10.0), 0.75),
                SquareSender(1006, (8.4, 10.0), 0.40),
            ),
            routes=tuple((start, (12.5, 12.5)) for start in starts),
            layout_type="separated_continuous_squares",
        )
        probe = _obstacle_probe(world, nominal)
        scene = ProposalScene(
            group_id=world.group_id,
            variant="obstacle_probe",
            world_size=world.world_size,
            movers=probe,
            obstacles=world.obstacles,
            goal_count=1,
        )
        validate_scene(scene)
        self.assertNotEqual(probe[0].current, (8.73, 10.0))
        self.assertEqual(
            exact_swept_labels(probe, world.obstacles)["obstacle"][0], 1.0
        )

    def test_dense_cell_world_matches_div1_sender_range(self) -> None:
        world = _build_world(1, DatasetConfig(world_groups=4))
        self.assertEqual(world.layout_type, "dense_adjacent_grid_cells")
        self.assertGreaterEqual(len(world.obstacles), 40)
        self.assertTrue(
            all(sender.half_size == 0.5 for sender in world.obstacles)
        )
        centers = {sender.center for sender in world.obstacles}
        self.assertTrue(
            any(
                (center[0] + 1.0, center[1]) in centers
                or (center[0], center[1] + 1.0) in centers
                for center in centers
            )
        )

        scene = next(
            scene
            for scene in _scenes_for_world(world, len(VARIANTS))
            if scene.variant == "dense_wall_context"
        )
        validate_scene(scene)
        graph = build_graph(scene)
        self.assertGreaterEqual(len(graph.selected_obstacle_ids), 12)
        self.assertLessEqual(len(graph.selected_obstacle_ids), 46)
        self.assertGreater(int(graph.edges["obstacle"].size(1)), 0)
        self.assertEqual(
            scene.metadata["layout_type"], "dense_adjacent_grid_cells"
        )

    def test_hard_negative_proposals_are_exact_safe_and_contextual(self) -> None:
        world = _build_world(0, DatasetConfig(world_groups=4))
        scenes = {
            scene.variant: scene
            for scene in _scenes_for_world(world, len(VARIANTS))
        }
        convoy = scenes["parallel_convoy"]
        mixed = scenes["mixed_safe_neighborhood"]

        displacements = torch.tensor(
            [
                (
                    mover.declared[0] - mover.current[0],
                    mover.declared[1] - mover.current[1],
                )
                for mover in convoy.movers
            ]
        )
        self.assertTrue(
            torch.allclose(
                displacements,
                displacements[0].expand_as(displacements),
            )
        )
        self.assertAlmostEqual(
            torch.linalg.vector_norm(
                torch.tensor(convoy.movers[0].current)
                - torch.tensor(convoy.movers[1].current)
            ).item(),
            1.0,
        )
        mixed_motion = [
            mover.current != mover.declared for mover in mixed.movers
        ]
        self.assertTrue(any(mixed_motion))
        self.assertFalse(all(mixed_motion))

        for scene in (convoy, mixed):
            exact = exact_swept_labels(scene.movers, scene.obstacles)
            self.assertEqual(int(exact["agent"].sum()), 0)
            self.assertEqual(int(exact["obstacle"].sum()), 0)
            self.assertGreater(len(build_graph(scene).selected_obstacle_ids), 0)

    def test_grouped_generator_covers_deployment_variants_and_splits(self) -> None:
        bundle = build_dataset(
            DatasetConfig(world_groups=4, proposals_per_group=len(VARIANTS))
        )
        bundle.assert_group_disjoint()
        self.assertEqual(
            set(bundle.manifest["split_assignments"].values()),
            {"train", "validation", "calibration", "test"},
        )
        all_graphs = [
            graph for graphs in bundle.graphs.values() for graph in graphs
        ]
        self.assertEqual(
            {graph.world_size for graph in all_graphs}, {25.0, 50.0}
        )
        self.assertEqual({graph.variant for graph in all_graphs}, set(VARIANTS))
        hard_negative_graphs = [
            graph
            for graph in all_graphs
            if graph.variant
            in {"parallel_convoy", "mixed_safe_neighborhood"}
        ]
        self.assertEqual(len(hard_negative_graphs), 8)
        self.assertTrue(
            all(
                int(graph.labels["agent"][graph.receiver_mask].sum()) == 0
                for graph in hard_negative_graphs
            )
        )
        self.assertTrue(
            all(len(graph.selected_obstacle_ids) > 0
                for graph in hard_negative_graphs)
        )
        dense_groups = [
            group
            for group in bundle.manifest["groups"]
            if group["layout_type"] == "dense_adjacent_grid_cells"
        ]
        self.assertTrue(dense_groups)
        self.assertTrue(
            all(group["unit_cell_obstacle_count"] >= 40 for group in dense_groups)
        )
        dense_summaries = [
            summary[
                "selected_obstacle_sender_count_by_variant_and_world_size"
            ]["dense_wall_context@50"]
            for summary in bundle.manifest["summaries"].values()
            if "dense_wall_context@50"
            in summary[
                "selected_obstacle_sender_count_by_variant_and_world_size"
            ]
        ]
        self.assertTrue(dense_summaries)
        self.assertTrue(
            all(
                12 <= summary["minimum"] <= summary["maximum"] <= 46
                for summary in dense_summaries
            )
        )
        for graphs in bundle.graphs.values():
            self.assertGreater(
                sum(int(graph.labels["agent"][graph.receiver_mask].sum()) for graph in graphs),
                0,
            )
            self.assertGreater(
                sum(
                    int(graph.labels["obstacle"][graph.receiver_mask].sum())
                    for graph in graphs
                ),
                0,
            )

    def test_source_loader_and_calibration_are_contract_strict(self) -> None:
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7, hidden_dim=64, num_heads=4, dropout=0.10
        )
        payload = {
            "model_contract_id": MODEL_CONTRACT_ID,
            "graph_contract_id": GRAPH_CONTRACT_ID,
            "geometry_contract_id": GEOMETRY_CONTRACT_ID,
            "feature_names": list(FEATURE_NAMES),
            "architecture": dict(CANONICAL_ARCHITECTURE),
            "state_dict": model.state_dict(),
            "thresholds": {"all": 0.5, "agent": 0.5, "obstacle": 0.5},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.pt"
            torch.save(payload, path)
            loaded, loaded_payload = load_source_checkpoint(
                path, torch.device("cpu")
            )
        self.assertEqual(loaded_payload["model_contract_id"], MODEL_CONTRACT_ID)
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 29_381)

        payload["graph_contract_id"] = LEGACY_GRAPH_CONTRACT_ID
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy-source.pt"
            torch.save(payload, path)
            _, legacy_payload = load_source_checkpoint(
                path, torch.device("cpu")
            )
        self.assertEqual(
            legacy_payload["graph_contract_id"],
            LEGACY_GRAPH_CONTRACT_ID,
        )

        probabilities = torch.tensor([0.10, 0.20, 0.35, 0.90])
        labels = torch.tensor([0.0, 1.0, 1.0, 0.0])
        threshold, report = zero_false_negative_threshold(probabilities, labels)
        self.assertAlmostEqual(threshold, 0.20)
        self.assertEqual(report["fn"], 0)

        threshold, report = bounded_false_negative_threshold(
            probabilities,
            labels,
            max_false_negatives=1,
        )
        self.assertAlmostEqual(threshold, 0.35)
        self.assertEqual(report["fn"], 1)

        threshold, report = f2_optimal_threshold(probabilities, labels)
        self.assertAlmostEqual(threshold, 0.20)
        self.assertEqual(report["policy"], (
            "maximum_empirical_calibration_f2_then_recall_then_precision_"
            "then_higher_threshold"
        ))

    def test_epoch_zero_source_is_selected_fairly_on_target_graphs(self) -> None:
        """A no-op update must leave the source as the selected candidate.

        The source advertises graph v2 while the generated validation and
        calibration graphs use v3.  This is the intended transfer setting:
        weights are compared on the target graph contract, and calibration is
        performed only after epoch selection.
        """

        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7, hidden_dim=64, num_heads=4, dropout=0.10
        )
        source_payload = {
            "model_contract_id": MODEL_CONTRACT_ID,
            "graph_contract_id": PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
            "geometry_contract_id": GEOMETRY_CONTRACT_ID,
            "feature_names": list(FEATURE_NAMES),
            "architecture": dict(CANONICAL_ARCHITECTURE),
            "state_dict": model.state_dict(),
            "thresholds": {"all": 0.5, "agent": 0.5, "obstacle": 0.5},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source-v2.pt"
            output = root / "candidate"
            torch.save(source_payload, source)
            summary = run_finetune(
                output,
                source,
                DatasetConfig(
                    world_groups=4,
                    proposals_per_group=len(VARIANTS),
                ),
                FineTuneConfig(
                    epochs=1,
                    batch_size=32,
                    learning_rate=0.0,
                    weight_decay=0.0,
                    num_threads=1,
                ),
            )
            history = json.loads(
                (output / "fine_tuning_history.json").read_text(
                    encoding="utf-8"
                )
            )
            candidate = torch.load(
                output / "deployment_swept_raw7_mh4.pt",
                map_location="cpu",
                weights_only=False,
            )

        self.assertEqual(summary["selected_epoch"], 0)
        self.assertTrue(summary["source_baseline_included_in_epoch_selection"])
        self.assertEqual(
            summary["selection_graph_contract_id"], GRAPH_CONTRACT_ID
        )
        self.assertEqual(
            summary["source_checkpoint_graph_contract_id"],
            PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
        )
        self.assertEqual(history["selected_epoch"], 0)
        self.assertEqual([row["epoch"] for row in history["epochs"]], [0, 1])
        self.assertEqual(
            history["epochs"][0]["validation_graph_contract_id"],
            GRAPH_CONTRACT_ID,
        )
        policy = history["epoch_selection_policy"]
        self.assertTrue(policy["source_weights_evaluated_on_target_graph_contract"])
        self.assertFalse(policy["calibration_split_used_for_epoch_selection"])
        self.assertFalse(policy["test_split_used_for_epoch_selection"])
        self.assertEqual(candidate["graph_contract_id"], GRAPH_CONTRACT_ID)
        self.assertEqual(candidate["metadata"]["selected_epoch"], 0)
        self.assertEqual(
            candidate["metadata"]["source_graph_contract_id"],
            PER_RECEIVER_OBSTACLE_GRAPH_CONTRACT_ID,
        )
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(candidate["state_dict"][name], value))

    def test_threshold_candidate_rebuilds_only_calibration_groups(self) -> None:
        config = DatasetConfig(
            world_groups=4,
            proposals_per_group=len(VARIANTS),
        )
        bundle = build_dataset(config)
        model = MultiHeadPairwiseAttentionGAT(
            input_dim=7, hidden_dim=64, num_heads=4, dropout=0.10
        )
        device = torch.device("cpu")
        outputs = collect_outputs(
            model,
            bundle.graphs["calibration"],
            batch_size=64,
            device=device,
        )
        thresholds = {
            view: zero_false_negative_threshold(*values)[0]
            for view, values in outputs.items()
        }
        payload = {
            "model_contract_id": MODEL_CONTRACT_ID,
            "graph_contract_id": GRAPH_CONTRACT_ID,
            "geometry_contract_id": GEOMETRY_CONTRACT_ID,
            "feature_names": list(FEATURE_NAMES),
            "architecture": dict(CANONICAL_ARCHITECTURE),
            "state_dict": model.state_dict(),
            "thresholds": thresholds,
            "metadata": {
                "dataset_contract_id": bundle.manifest[
                    "dataset_contract_id"
                ],
                "dataset_manifest": "dataset_manifest.json",
                "dataset_manifest_sha256": bundle.manifest[
                    "manifest_sha256"
                ],
                "dataset_config": {
                    **asdict(config),
                    "fractions": asdict(config.fractions),
                },
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "candidate.pt"
            manifest = root / "dataset_manifest.json"
            artifact_path = root / "threshold_candidates.json"
            torch.save(payload, checkpoint)
            manifest.write_text(
                json.dumps(bundle.manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            artifact = derive_threshold_candidates(
                checkpoint,
                artifact_path,
                max_agent_false_negatives=1,
            )
            self.assertTrue(artifact_path.is_file())
            loaded_artifact = load_typed_threshold_artifact(
                artifact_path,
                expected_checkpoint_sha256=artifact["source_checkpoint"][
                    "sha256"
                ],
            )
            self.assertEqual(
                loaded_artifact.agent_threshold,
                artifact["controller_development_candidate"]["agent"][
                    "threshold"
                ],
            )

        self.assertEqual(
            artifact["dataset"]["generated_splits"], ["calibration"]
        )
        self.assertFalse(
            artifact["dataset"]["non_calibration_groups_generated"]
        )
        self.assertLessEqual(
            artifact["controller_development_candidate"]["agent"][
                "calibration"
            ]["fn"],
            1,
        )
        self.assertEqual(
            artifact["controller_development_candidate"]["obstacle"][
                "threshold"
            ],
            thresholds["obstacle"],
        )
        frontier = artifact["agent_threshold_frontier"]
        self.assertEqual(
            set(frontier["candidates"]),
            {
                "max_fn_0",
                "max_fn_1",
                "max_fn_2",
                "max_fn_5",
                "max_fn_10",
                "f2_optimal",
            },
        )
        self.assertTrue(frontier["predeclared_before_controller_evaluation"])
        self.assertEqual(
            frontier["obstacle_threshold"],
            thresholds["obstacle"],
        )


if __name__ == "__main__":
    unittest.main()
