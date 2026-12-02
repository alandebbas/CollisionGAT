from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import derive_continuous_heldout_subset as cli


SUITES = ("synthetic_squares", "divided_world_1")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_source_fixture(
    root: Path,
    *,
    error_episode_id: str | None = None,
    mismatched_model_episode_id: str | None = None,
) -> Path:
    source = root / "source"
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"frozen-checkpoint")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    protocol = "continuous_guard_test_protocol_v1"
    model = {
        "model_type": "test_raw7_mh4",
        "graph_contract_id": "test_graph_v1",
        "decision_threshold": 0.5,
        "runtime_inference_mode": "typed_or",
    }
    controller = {
        "commit_policy": "refuse_every_gat_positive_moving_proposal"
    }
    episodes: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    result_files: list[str] = []
    for suite in SUITES:
        for index in range(50):
            episode_id = f"{suite}_{index:02d}"
            scenario_sha = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
            completed = index % 3 != 0
            episode = {
                "episode_id": episode_id,
                "episode_index": index,
                "suite": suite,
                "scenario_sha256": scenario_sha,
                "agent_count": 2,
                "goals": [[1.0, 1.0]],
            }
            summary = {
                "status": "complete" if completed else "stalled",
                "completed": completed,
                "safe": True,
                "completed_and_safe": completed,
                "agents_total": 2,
                "agents_arrived": 2 if completed else 1,
                "timestamps": 10 + index,
                "active_agent_proposals": 4,
                "executed_agent_actions": 3,
                "held_agent_actions": 1,
                "swept_collision_events": 0,
                "endpoint_collision_events": 0,
                "committed_gat_positive_moving_actions": 0,
                "wall_seconds": 0.1,
            }
            record_model = {**model, "attention_heads": 4}
            if episode_id == mismatched_model_episode_id:
                record_model["decision_threshold"] = 0.75
            record: dict[str, object] = {
                "schema_version": "continuous_guard_episode_result_v1",
                "episode_id": episode_id,
                "suite": suite,
                "scenario_sha256": scenario_sha,
                "model": record_model,
                "summary": summary,
            }
            if episode_id == error_episode_id:
                summary["status"] = "error"
                record["error"] = {
                    "type": "SyntheticError",
                    "message": "fixture failure",
                }
            relative = f"by_episode/{episode_id}.json"
            _write_json(source / relative, record)
            episodes.append(episode)
            records.append(record)
            result_files.append(relative)

    manifest: dict[str, object] = {
        "schema_version": "continuous_collision_gat_benchmark_manifest_v2",
        "protocol_version": protocol,
        "checkpoint": {
            "path": str(checkpoint),
            "filename": checkpoint.name,
            "sha256": checkpoint_sha,
            "runtime_contract": "swept_typed_raw7",
        },
        "episodes": episodes,
    }
    manifest["manifest_sha256"] = cli.sha256_payload(manifest)
    _write_json(source / "selection_manifest.json", manifest)

    by_episode_id = {
        str(episode["episode_id"]): episode for episode in episodes
    }
    results = {
        "schema_version": "continuous_guard_benchmark_results_v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "protocol_version": protocol,
        "model": model,
        "controller": controller,
        "episodes_requested": len(records),
        "episodes_recorded": len(records),
        "aggregate": cli.aggregate_results(records),
        "stratified": cli.stratified_aggregates(records, by_episode_id),
        "episode_result_files": result_files,
    }
    _write_json(source / "benchmark_results.json", results)
    return source


class DeriveContinuousHeldoutSubsetTests(unittest.TestCase):
    def test_derives_exact_index_range_and_valid_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = _build_source_fixture(root)
            output = root / "derived"

            manifest, results = cli.derive_subset(source, output)

            self.assertEqual(results["episodes_recorded"], 90)
            self.assertEqual(results["aggregate"]["episodes"], 90)
            self.assertEqual(
                results["aggregate"]["collision_free_executed_prefix_episodes"],
                90,
            )
            episodes = manifest["episodes"]
            self.assertEqual(len(episodes), 90)
            for suite in SUITES:
                indices = {
                    entry["episode_index"]
                    for entry in episodes
                    if entry["suite"] == suite
                }
                self.assertEqual(indices, set(range(5, 50)))

            manifest_on_disk = json.loads(
                (output / "selection_manifest.json").read_text(encoding="utf-8")
            )
            manifest_hash = manifest_on_disk.pop("manifest_sha256")
            self.assertEqual(cli.sha256_payload(manifest_on_disk), manifest_hash)
            results_on_disk = json.loads(
                (output / "benchmark_results.json").read_text(encoding="utf-8")
            )
            results_hash = results_on_disk.pop("results_sha256")
            self.assertEqual(cli.sha256_payload(results_on_disk), results_hash)
            self.assertIn(
                "indices 0--4",
                (output / "RESULTS.md").read_text(encoding="utf-8"),
            )

    def test_refuses_nonempty_output_without_touching_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = _build_source_fixture(root)
            output = root / "derived"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("user data", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "nonempty"):
                cli.derive_subset(source, output)

            self.assertEqual(marker.read_text(encoding="utf-8"), "user data")
            self.assertEqual(list(output.iterdir()), [marker])

    def test_rejects_selected_error_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = _build_source_fixture(
                root,
                error_episode_id="synthetic_squares_05",
            )

            with self.assertRaisesRegex(RuntimeError, "contains an error"):
                cli.build_subset_artifacts(source)

    def test_rejects_selected_model_contract_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = _build_source_fixture(
                root,
                mismatched_model_episode_id="divided_world_1_49",
            )

            with self.assertRaisesRegex(RuntimeError, "model contract differs"):
                cli.build_subset_artifacts(source)


if __name__ == "__main__":
    unittest.main()
