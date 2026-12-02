#!/usr/bin/env python3
"""Derive the clean index-5--49 continuous controller subset.

This command performs no model inference and does not change thresholds.  It
validates an existing frozen benchmark, selects the predeclared episode-index
range from every requested suite, and writes a compact, provenance-locked
summary to a new output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dadence_collision_gat.continuous_benchmark.benchmark import (
    aggregate_results,
    sha256_payload,
    stratified_aggregates,
)


DEFAULT_SOURCE = (
    REPO_ROOT
    / "outputs"
    / "runs"
    / "continuous_closedloop_v5_relative_aabb_div1_dev2"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "runs"
    / "continuous_closedloop_v5_relative_aabb_div1_heldout90"
)
FIRST_HELD_OUT_INDEX = 5
LAST_HELD_OUT_INDEX = 49


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Derive a provenance-locked controller evaluation from episode "
            "indices 5--49 of each frozen continuous benchmark suite."
        )
    )
    parser.add_argument(
        "--source-directory",
        type=Path,
        default=DEFAULT_SOURCE,
        help="directory containing selection_manifest.json and benchmark_results.json",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="new or empty directory for the derived three-file artifact",
    )
    parser.add_argument(
        "--suite",
        action="append",
        help=(
            "suite to retain; repeat for multiple suites. By default every "
            "suite in the locked source manifest is retained"
        ),
    )
    return parser.parse_args(argv)


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"required source artifact is missing: {path}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid JSON artifact: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON artifact must contain an object: {path}")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            Path(temporary_name).unlink()
        except FileNotFoundError:
            pass


def _atomic_write_json(path: Path, payload: object) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )


def _validate_self_hash(
    payload: Mapping[str, object],
    *,
    hash_key: str,
    source: Path,
) -> str:
    recorded = payload.get(hash_key)
    if not isinstance(recorded, str) or len(recorded) != 64:
        raise RuntimeError(f"{source} has no valid {hash_key}")
    unhashed = dict(payload)
    unhashed.pop(hash_key, None)
    actual = sha256_payload(unhashed)
    if actual != recorded:
        raise RuntimeError(
            f"{source} {hash_key} mismatch: recorded {recorded}, actual {actual}"
        )
    return recorded


def _resolve_result_path(source: Path, relative_name: object) -> Path:
    if not isinstance(relative_name, str) or not relative_name:
        raise RuntimeError("episode_result_files contains a non-string path")
    relative = Path(relative_name)
    if relative.is_absolute():
        raise RuntimeError(f"episode result path must be relative: {relative_name}")
    candidate = (source / relative).resolve()
    try:
        candidate.relative_to(source)
    except ValueError as error:
        raise RuntimeError(
            f"episode result path escapes source directory: {relative_name}"
        ) from error
    return candidate


def _ensure_output_is_empty(output: Path) -> None:
    if output.exists() and not output.is_dir():
        raise RuntimeError(f"output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(
            "refusing to overwrite a nonempty output directory: " f"{output}"
        )


def _validate_model_contract(
    record: Mapping[str, object],
    expected: Mapping[str, object],
    *,
    episode_id: str,
) -> None:
    model = record.get("model")
    if not isinstance(model, Mapping):
        raise RuntimeError(f"episode {episode_id} has no model contract")
    mismatches = {
        key: {"expected": value, "observed": model.get(key)}
        for key, value in expected.items()
        if model.get(key) != value
    }
    if mismatches:
        raise RuntimeError(
            f"episode {episode_id} model contract differs from the source "
            f"benchmark: {mismatches}"
        )


def _render_results_markdown(result: Mapping[str, object]) -> str:
    aggregate = result["aggregate"]
    stratified = result["stratified"]
    assert isinstance(aggregate, Mapping)
    assert isinstance(stratified, Mapping)
    suites = stratified["suite"]
    assert isinstance(suites, Mapping)

    lines = [
        "# Clean held-out continuous CollisionGAT controller subset",
        "",
        "This is a deterministic, inference-free derivation of the frozen",
        "benchmark. It includes episode indices 5--49 from each listed suite",
        "and excludes indices 0--4 because those source episodes supplied",
        "closed-loop proposals for the final fine-tuning stage.",
        "",
        "| Suite | Worlds | Safe complete | Agents arrived | Collision episodes |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite, values in sorted(suites.items()):
        assert isinstance(values, Mapping)
        lines.append(
            f"| {suite} | {values['episodes']} | "
            f"{values['completed_and_safe_episodes']}/{values['episodes']} | "
            f"{values['agents_arrived']}/{values['agents_total']} | "
            f"{values['collision_episodes']} |"
        )
    lines.extend(
        [
            f"| **All** | **{aggregate['episodes']}** | "
            f"**{aggregate['completed_and_safe_episodes']}/"
            f"{aggregate['episodes']}** | "
            f"**{aggregate['agents_arrived']}/"
            f"{aggregate['agents_total']}** | "
            f"**{aggregate['collision_episodes']}** |",
            "",
            "## Safety and progress diagnostics",
            "",
            f"- Collision-free executed prefixes: **{aggregate['collision_free_executed_prefix_episodes']}/{aggregate['episodes']}**",
            f"- Swept collision observations: **{aggregate['swept_collision_observations']}**",
            f"- Endpoint collision observations: **{aggregate['endpoint_collision_observations']}**",
            f"- GAT-positive moving actions committed: **{aggregate['committed_gat_positive_moving_actions']}**",
            f"- Held agent-actions: **{aggregate['held_agent_actions']}** of **{aggregate['active_agent_proposals']}** active proposals",
            "",
            "Exact swept geometry is a post-commit audit. An incomplete but",
            "collision-free run is not counted as a safe completion.",
            "",
            "## Provenance boundary",
            "",
            f"- Source checkpoint SHA-256: `{result['checkpoint_sha256']}`",
            f"- Source selection-manifest SHA-256: `{result['source']['selection_manifest_sha256']}`",
            f"- Derived selection-manifest SHA-256: `{result['manifest_sha256']}`",
            "- Selection used only the frozen suite and episode index; it used no controller outcome or model output.",
            "",
        ]
    )
    return "\n".join(lines)


def build_subset_artifacts(
    source_directory: Path,
    *,
    requested_suites: Sequence[str] | None = None,
) -> tuple[dict[str, object], dict[str, object], str]:
    """Validate source artifacts and build deterministic derived payloads."""

    source = source_directory.expanduser().resolve()
    manifest_path = source / "selection_manifest.json"
    results_path = source / "benchmark_results.json"
    source_manifest = _read_json(manifest_path)
    source_results = _read_json(results_path)
    source_manifest_sha = _validate_self_hash(
        source_manifest,
        hash_key="manifest_sha256",
        source=manifest_path,
    )
    if source_results.get("manifest_sha256") != source_manifest_sha:
        raise RuntimeError(
            "source benchmark_results.json does not reference the locked "
            "selection manifest"
        )
    if source_results.get("protocol_version") != source_manifest.get(
        "protocol_version"
    ):
        raise RuntimeError("source protocol versions do not match")

    checkpoint = source_manifest.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError("source selection manifest has no checkpoint lock")
    checkpoint_sha = checkpoint.get("sha256")
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
        raise RuntimeError("source selection manifest has no valid checkpoint SHA-256")
    checkpoint_path_value = checkpoint.get("path")
    checkpoint_file_verified = False
    if isinstance(checkpoint_path_value, str):
        checkpoint_path = Path(checkpoint_path_value).expanduser()
        if checkpoint_path.is_file():
            actual_checkpoint_sha = _file_sha256(checkpoint_path)
            if actual_checkpoint_sha != checkpoint_sha:
                raise RuntimeError(
                    "checkpoint file differs from the source manifest lock"
                )
            checkpoint_file_verified = True

    manifest_episodes_value = source_manifest.get("episodes")
    if not isinstance(manifest_episodes_value, list):
        raise RuntimeError("source selection manifest has no episode list")
    manifest_by_id: dict[str, Mapping[str, object]] = {}
    for episode in manifest_episodes_value:
        if not isinstance(episode, Mapping):
            raise RuntimeError("source manifest contains a non-object episode")
        episode_id = str(episode.get("episode_id", ""))
        if not episode_id or episode_id in manifest_by_id:
            raise RuntimeError(f"duplicate or empty manifest episode ID: {episode_id}")
        manifest_by_id[episode_id] = episode

    result_files_value = source_results.get("episode_result_files")
    if not isinstance(result_files_value, list):
        raise RuntimeError("source benchmark has no episode_result_files list")
    records_by_id: dict[str, Mapping[str, object]] = {}
    record_paths: dict[str, Path] = {}
    for relative_name in result_files_value:
        path = _resolve_result_path(source, relative_name)
        record = _read_json(path)
        episode_id = str(record.get("episode_id", ""))
        if not episode_id or episode_id in records_by_id:
            raise RuntimeError(f"duplicate or empty result episode ID: {episode_id}")
        records_by_id[episode_id] = record
        record_paths[episode_id] = path

    if set(records_by_id) != set(manifest_by_id):
        missing = sorted(set(manifest_by_id) - set(records_by_id))
        extra = sorted(set(records_by_id) - set(manifest_by_id))
        raise RuntimeError(
            f"manifest/result episode join is not one-to-one; missing={missing}, "
            f"extra={extra}"
        )
    if int(source_results.get("episodes_recorded", -1)) != len(records_by_id):
        raise RuntimeError("source episodes_recorded disagrees with result files")

    all_records = [records_by_id[episode_id] for episode_id in manifest_by_id]
    if aggregate_results(all_records) != source_results.get("aggregate"):
        raise RuntimeError(
            "source aggregate does not match the referenced per-episode files"
        )
    if stratified_aggregates(all_records, manifest_by_id) != source_results.get(
        "stratified"
    ):
        raise RuntimeError(
            "source stratified results do not match the per-episode files"
        )

    available_suites = sorted(
        {str(episode.get("suite")) for episode in manifest_by_id.values()}
    )
    suites = sorted(set(requested_suites or available_suites))
    unknown = sorted(set(suites) - set(available_suites))
    if unknown:
        raise RuntimeError(f"requested suites are absent from source: {unknown}")
    if not suites:
        raise RuntimeError("at least one suite must be selected")

    expected_indices = set(range(FIRST_HELD_OUT_INDEX, LAST_HELD_OUT_INDEX + 1))
    selected_scenarios: list[Mapping[str, object]] = []
    for suite in suites:
        candidates = [
            episode
            for episode in manifest_by_id.values()
            if str(episode.get("suite")) == suite
            and FIRST_HELD_OUT_INDEX
            <= int(episode.get("episode_index", -1))
            <= LAST_HELD_OUT_INDEX
        ]
        observed_indices = [int(episode["episode_index"]) for episode in candidates]
        if len(observed_indices) != len(set(observed_indices)):
            raise RuntimeError(f"suite {suite} has duplicate episode indices")
        if set(observed_indices) != expected_indices:
            missing = sorted(expected_indices - set(observed_indices))
            extra = sorted(set(observed_indices) - expected_indices)
            raise RuntimeError(
                f"suite {suite} does not contain the complete held-out range; "
                f"missing={missing}, extra={extra}"
            )
        selected_scenarios.extend(
            sorted(candidates, key=lambda episode: int(episode["episode_index"]))
        )

    expected_model = source_results.get("model")
    if not isinstance(expected_model, Mapping):
        raise RuntimeError("source benchmark has no model contract")
    selected_records: list[Mapping[str, object]] = []
    selected_entries: list[dict[str, object]] = []
    for scenario in selected_scenarios:
        episode_id = str(scenario["episode_id"])
        record = records_by_id[episode_id]
        if record.get("suite") != scenario.get("suite"):
            raise RuntimeError(f"suite mismatch for episode {episode_id}")
        if record.get("scenario_sha256") != scenario.get("scenario_sha256"):
            raise RuntimeError(f"scenario SHA-256 mismatch for episode {episode_id}")
        summary = record.get("summary")
        if not isinstance(summary, Mapping):
            raise RuntimeError(f"episode {episode_id} has no summary")
        if "error" in record or str(summary.get("status")) == "error":
            raise RuntimeError(f"selected episode contains an error: {episode_id}")
        _validate_model_contract(record, expected_model, episode_id=episode_id)
        result_path = record_paths[episode_id]
        selected_records.append(record)
        selected_entries.append(
            {
                "episode_id": episode_id,
                "episode_index": int(scenario["episode_index"]),
                "suite": str(scenario["suite"]),
                "scenario_sha256": str(scenario["scenario_sha256"]),
                "source_result_file": str(result_path.relative_to(source)),
                "source_result_file_sha256": _file_sha256(result_path),
            }
        )

    source_provenance = {
        "selection_manifest_path_recorded_for_provenance_only": str(
            manifest_path
        ),
        "selection_manifest_file_sha256": _file_sha256(manifest_path),
        "selection_manifest_sha256": source_manifest_sha,
        "benchmark_results_path_recorded_for_provenance_only": str(results_path),
        "benchmark_results_file_sha256": _file_sha256(results_path),
        "benchmark_results_schema_version": source_results.get("schema_version"),
    }
    suite_summary = {
        suite: {
            "episode_count": sum(
                entry["suite"] == suite for entry in selected_entries
            ),
            "first_episode_index": FIRST_HELD_OUT_INDEX,
            "last_episode_index": LAST_HELD_OUT_INDEX,
        }
        for suite in suites
    }
    derived_manifest: dict[str, object] = {
        "schema_version": "continuous_guard_heldout_subset_manifest_v1",
        "protocol_version": source_manifest.get("protocol_version"),
        "derivation_contract_id": (
            "fixed_episode_index_5_49_per_suite__no_inference_v1"
        ),
        "source": source_provenance,
        "checkpoint": dict(checkpoint),
        "checkpoint_file_verified": checkpoint_file_verified,
        "selection": {
            "suites": suites,
            "included_episode_index_range": {
                "minimum": FIRST_HELD_OUT_INDEX,
                "maximum": LAST_HELD_OUT_INDEX,
                "inclusive": True,
            },
            "excluded_development_episode_indices": list(
                range(FIRST_HELD_OUT_INDEX)
            ),
            "exclusion_reason": (
                "indices 0--4 in each suite supplied closed-loop controller "
                "proposals for final fine-tuning"
            ),
            "uses_controller_outcomes": False,
            "uses_model_outputs": False,
        },
        "suite_summary": suite_summary,
        "episodes": selected_entries,
    }
    derived_manifest["manifest_sha256"] = sha256_payload(derived_manifest)

    aggregate = aggregate_results(selected_records)
    stratified = stratified_aggregates(selected_records, manifest_by_id)
    derived_results: dict[str, object] = {
        "schema_version": "continuous_guard_heldout_subset_results_v1",
        "manifest_sha256": derived_manifest["manifest_sha256"],
        "protocol_version": source_results.get("protocol_version"),
        "source": source_provenance,
        "checkpoint_sha256": checkpoint_sha,
        "model": dict(expected_model),
        "controller": source_results.get("controller"),
        "selection": derived_manifest["selection"],
        "episodes_requested": len(selected_records),
        "episodes_recorded": len(selected_records),
        "aggregate": aggregate,
        "stratified": stratified,
        "source_episode_results": selected_entries,
        "derivation_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    derived_results["results_sha256"] = sha256_payload(derived_results)
    markdown = _render_results_markdown(derived_results)
    return derived_manifest, derived_results, markdown


def derive_subset(
    source_directory: Path,
    output_directory: Path,
    *,
    requested_suites: Sequence[str] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build and atomically write a clean held-out summary artifact."""

    output = output_directory.expanduser().resolve()
    _ensure_output_is_empty(output)
    manifest, results, markdown = build_subset_artifacts(
        source_directory,
        requested_suites=requested_suites,
    )
    _ensure_output_is_empty(output)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output / "selection_manifest.json", manifest)
    _atomic_write_json(output / "benchmark_results.json", results)
    _atomic_write_text(output / "RESULTS.md", markdown)
    return manifest, results


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    manifest, results = derive_subset(
        args.source_directory,
        args.output_directory,
        requested_suites=args.suite,
    )
    aggregate = results["aggregate"]
    assert isinstance(aggregate, Mapping)
    print(
        f"Derived {aggregate['episodes']} held-out episodes at "
        f"{args.output_directory.expanduser().resolve()}"
    )
    print(f"Manifest SHA-256: {manifest['manifest_sha256']}")
    print(
        "Safe complete: "
        f"{aggregate['completed_and_safe_episodes']}/{aggregate['episodes']}; "
        f"agents arrived: {aggregate['agents_arrived']}/"
        f"{aggregate['agents_total']}; collisions: "
        f"{aggregate['collision_episodes']}"
    )


if __name__ == "__main__":
    main()
