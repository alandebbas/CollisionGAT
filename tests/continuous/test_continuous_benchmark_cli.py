from __future__ import annotations

import io
import hashlib
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import run_continuous_benchmark as cli


class ContinuousBenchmarkCliTests(unittest.TestCase):
    def test_existing_waypoint_v2_manifest_remains_runnable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"legacy-v2-checkpoint")
            manifest = {
                "protocol_version": (
                    "continuous_guard_50_synthetic_50_div1_waypoints_v2"
                ),
                "checkpoint": {
                    "runtime_contract": "endpoint_raw7",
                    "sha256": hashlib.sha256(
                        checkpoint.read_bytes()
                    ).hexdigest(),
                },
                "episodes": [],
            }
            manifest["manifest_sha256"] = cli.sha256_payload(manifest)
            output = root / "output"
            output.mkdir()
            (output / "selection_manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            args = Namespace(
                output_directory=output,
                rebuild_manifest=False,
                checkpoint_contract="endpoint_raw7",
                checkpoint=checkpoint,
                data_root=root / "unused",
            )

            loaded = cli._freeze_manifest(args)

            args.swept_aabb_broad_phase = True
            with self.assertRaisesRegex(RuntimeError, "swept-AABB"):
                cli._freeze_manifest(args)

        self.assertEqual(loaded, manifest)

    def test_existing_manifest_locks_typed_threshold_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"typed-checkpoint")
            artifact = root / "candidate.json"
            artifact.write_text("{}", encoding="utf-8")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            artifact_lock = {
                "sha256": "1" * 64,
                "agent_threshold": 0.3,
                "obstacle_threshold": 0.8,
            }
            manifest = {
                "protocol_version": cli.PROTOCOL_VERSION,
                "checkpoint": {
                    "runtime_contract": "swept_typed_raw7",
                    "sha256": checkpoint_sha,
                    "typed_threshold_artifact": artifact_lock,
                },
                "episodes": [],
            }
            manifest["manifest_sha256"] = cli.sha256_payload(manifest)
            output = root / "output"
            output.mkdir()
            (output / "selection_manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            args = Namespace(
                output_directory=output,
                rebuild_manifest=False,
                checkpoint_contract="swept_typed_raw7",
                checkpoint=checkpoint,
                typed_threshold_artifact=artifact,
                data_root=root / "unused",
            )
            loaded_artifact = Mock()
            loaded_artifact.manifest_lock.return_value = artifact_lock
            with patch.object(
                cli,
                "load_typed_threshold_artifact",
                return_value=loaded_artifact,
            ) as validator:
                loaded = cli._freeze_manifest(args)
            validator.assert_called_once_with(
                artifact,
                expected_checkpoint_sha256=checkpoint_sha,
            )
            self.assertEqual(loaded, manifest)

            loaded_artifact.manifest_lock.return_value = {
                **artifact_lock,
                "sha256": "2" * 64,
            }
            with patch.object(
                cli,
                "load_typed_threshold_artifact",
                return_value=loaded_artifact,
            ):
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    cli._freeze_manifest(args)

    def test_parser_accepts_typed_contract_without_manual_threshold(self) -> None:
        with patch.object(
            sys,
            "argv",
            ["run_continuous_benchmark.py", "--checkpoint-contract", "swept_typed_raw7"],
        ):
            args = cli.parse_args()
        self.assertEqual(args.checkpoint_contract, "swept_typed_raw7")
        self.assertIsNone(args.threshold)
        self.assertIsNone(args.typed_threshold_artifact)
        self.assertFalse(args.swept_aabb_broad_phase)

    def test_parser_accepts_aabb_only_for_swept_contracts(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "run_continuous_benchmark.py",
                "--checkpoint-contract",
                "swept_typed_raw7",
                "--swept-aabb-broad-phase",
            ],
        ):
            args = cli.parse_args()
        self.assertTrue(args.swept_aabb_broad_phase)

        with patch.object(
            sys,
            "argv",
            [
                "run_continuous_benchmark.py",
                "--checkpoint-contract",
                "endpoint_raw7",
                "--swept-aabb-broad-phase",
            ],
        ), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.parse_args()

    def test_parser_accepts_typed_threshold_artifact_only_for_typed(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "run_continuous_benchmark.py",
                "--checkpoint-contract",
                "swept_typed_raw7",
                "--typed-threshold-artifact",
                "candidate.json",
            ],
        ):
            args = cli.parse_args()
        self.assertEqual(
            args.typed_threshold_artifact,
            Path("candidate.json"),
        )

        with patch.object(
            sys,
            "argv",
            [
                "run_continuous_benchmark.py",
                "--checkpoint-contract",
                "swept_raw7",
                "--typed-threshold-artifact",
                "candidate.json",
            ],
        ), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.parse_args()

    def test_parser_rejects_manual_threshold_for_typed_contract(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "run_continuous_benchmark.py",
                "--checkpoint-contract",
                "swept_typed_raw7",
                "--threshold",
                "0.4",
            ],
        ), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.parse_args()

    def test_loader_dispatch_preserves_all_three_contracts(self) -> None:
        checkpoint = Path("checkpoint.pt")
        cases = (
            ("endpoint_raw7", 0.3, "load_runtime_bundle"),
            ("swept_raw7", 0.4, "load_swept_runtime_bundle"),
            ("swept_typed_raw7", None, "load_swept_typed_runtime_bundle"),
        )
        for contract, threshold, loader_name in cases:
            with self.subTest(contract=contract):
                args = Namespace(
                    checkpoint=checkpoint,
                    checkpoint_contract=contract,
                    threshold=threshold,
                    typed_threshold_artifact=None,
                )
                sentinel = object()
                with patch.object(
                    cli,
                    loader_name,
                    return_value=sentinel,
                ) as loader:
                    self.assertIs(cli._load_selected_runtime(args), sentinel)
                if contract == "swept_typed_raw7":
                    loader.assert_called_once_with(
                        checkpoint,
                        threshold_artifact=None,
                        physical_edge_broad_phase=(
                            cli.LEGACY_PHYSICAL_EDGE_BROAD_PHASE
                        ),
                    )
                elif contract == "swept_raw7":
                    loader.assert_called_once_with(
                        checkpoint,
                        threshold=threshold,
                        physical_edge_broad_phase=(
                            cli.LEGACY_PHYSICAL_EDGE_BROAD_PHASE
                        ),
                    )
                else:
                    loader.assert_called_once_with(
                        checkpoint,
                        threshold=threshold,
                    )

    def test_loader_forwards_typed_threshold_artifact(self) -> None:
        checkpoint = Path("checkpoint.pt")
        artifact = Path("candidate.json")
        args = Namespace(
            checkpoint=checkpoint,
            checkpoint_contract="swept_typed_raw7",
            threshold=None,
            typed_threshold_artifact=artifact,
        )
        sentinel = object()
        with patch.object(
            cli,
            "load_swept_typed_runtime_bundle",
            return_value=sentinel,
        ) as loader:
            self.assertIs(cli._load_selected_runtime(args), sentinel)
        loader.assert_called_once_with(
            checkpoint,
            threshold_artifact=artifact,
            physical_edge_broad_phase=(
                cli.LEGACY_PHYSICAL_EDGE_BROAD_PHASE
            ),
        )

    def test_loader_forwards_swept_aabb_mode(self) -> None:
        args = Namespace(
            checkpoint=Path("checkpoint.pt"),
            checkpoint_contract="swept_typed_raw7",
            threshold=None,
            typed_threshold_artifact=None,
            swept_aabb_broad_phase=True,
        )
        with patch.object(
            cli,
            "load_swept_typed_runtime_bundle",
            return_value=object(),
        ) as loader:
            cli._load_selected_runtime(args)
        loader.assert_called_once_with(
            Path("checkpoint.pt"),
            threshold_artifact=None,
            physical_edge_broad_phase=(
                cli.SWEPT_AABB_PHYSICAL_EDGE_BROAD_PHASE
            ),
        )


if __name__ == "__main__":
    unittest.main()
