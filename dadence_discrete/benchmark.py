"""Resumable execution of the frozen 100-world discrete benchmark."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .animation import (
    LargeworldStyleConfig,
    render_largeworld_reference_gif,
)
from .config import (
    ANIMATION_EPISODE_IDS,
    ANIMATION_INDEX_PATH,
    ANIMATION_ROOT,
    ARTIFACT_ROOT,
    CHECKPOINT_PATH,
    DATA_ROOT,
    EPISODE_ROOT,
    MANIFEST_PATH,
    MAX_CONSECUTIVE_STALLS,
    MAX_REPAIR_ROUNDS,
    DSTAR_CONTROLLER_POLICY,
    PROTOCOL_VERSION,
    REPORT_PATH,
    RESULT_PATH,
    TOTAL_ANIMATIONS,
    TOTAL_WORLDS,
    TRACE_ROOT,
    ensure_artifact_directories,
)
from .gat import LargeWorldBenchmarkChecker
from .io_utils import (
    atomic_write_json,
    atomic_write_json_gzip,
    atomic_write_text,
    load_json,
    sha256_file,
)
from .protocol import load_manifest, write_manifest
from .report import build_markdown
from .scenarios import ClusteredTargetScenario
from .simulation import MESSAGE_MODES, simulate_discrete_scenario
from .worlds import load_world_by_id


BENCHMARK_SCHEMA_VERSION = "dadence_discrete_obstacle_blind_benchmark_100_v3"
EPISODE_SCHEMA_VERSION = "dadence_discrete_obstacle_blind_episode_v3"
ANIMATION_INDEX_SCHEMA_VERSION = (
    "dadence_discrete_obstacle_blind_animation_index_v3"
)
DEFAULT_WORKERS = min(4, max(1, os.cpu_count() or 1))
_WORKER_CHECKER: LargeWorldBenchmarkChecker | None = None


def _initialize_worker(checkpoint: str) -> None:
    global _WORKER_CHECKER
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except (ImportError, RuntimeError):
        pass
    _WORKER_CHECKER = LargeWorldBenchmarkChecker(checkpoint)


def _episode_path(episode_id: str) -> Path:
    return EPISODE_ROOT / f"{episode_id}.json"


def _trace_path(episode_id: str) -> Path:
    return TRACE_ROOT / f"{episode_id}.json.gz"


def _compact_checker_provenance(
    checker: LargeWorldBenchmarkChecker,
) -> dict[str, object]:
    payload = checker.provenance_payload()
    payload["checkpoint"] = Path(str(payload["checkpoint"])).name
    payload["sender_preservation_semantics"] = (
        "all caller-supplied timestamp-local obstacle senders are preserved"
    )
    return payload


def _run_task(task: Mapping[str, object]) -> dict[str, object]:
    if _WORKER_CHECKER is None:
        raise RuntimeError("worker checker was not initialized")
    episode = task["episode"]
    if not isinstance(episode, Mapping):
        raise ValueError("task episode must be a mapping")
    episode_id = str(episode["episode_id"])
    started = time.perf_counter()
    base = {
        "schema_version": EPISODE_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "controller_policy": DSTAR_CONTROLLER_POLICY,
        "episode_index": int(episode["episode_index"]),
        "episode_id": episode_id,
        "manifest_sha256": str(task["manifest_sha256"]),
        "checkpoint_sha256": str(task["checkpoint_sha256"]),
        "division": str(episode["division"]),
        "goal_mode": str(episode["goal_mode"]),
        "agent_count": int(episode["agent_count"]),
        "target_count": int(episode["target_count"]),
        "max_steps": int(episode["max_steps"]),
        "world": dict(episode["world"]),  # type: ignore[arg-type]
        "scenario": dict(episode["scenario"]),  # type: ignore[arg-type]
        "retain_animation_trace": bool(
            episode["retain_animation_trace"]
        ),
        "out_of_distribution": {
            "agent_count_above_training_range": True,
            "world_size_outside_training_range": (
                int(episode["world"]["size"]) > 100  # type: ignore[index]
            ),
            "post_training_dynamic_sender_policy": True,
            "post_training_obstacle_blind_controller": True,
        },
    }
    try:
        world = load_world_by_id(
            str(episode["world"]["world_id"]),  # type: ignore[index]
            root=Path(str(task["data_root"])),
        )
        if world.metadata.as_dict() != dict(episode["world"]):  # type: ignore[arg-type]
            raise ValueError("loaded world differs from manifest lock")
        scenario = ClusteredTargetScenario.from_dict(
            episode["scenario"]  # type: ignore[arg-type]
        )
        scenario.validate(world)
        _WORKER_CHECKER.reset_telemetry()
        trace = simulate_discrete_scenario(
            world,
            scenario,
            _WORKER_CHECKER,
            goal_mode=scenario.goal_mode,
            max_steps=int(episode["max_steps"]),
            max_repair_rounds=MAX_REPAIR_ROUNDS,
            max_consecutive_stalls=MAX_CONSECUTIVE_STALLS,
            required_agent_count=scenario.agent_count,
            obstacle_sender_scope="action_space",
        )
        trace_record: dict[str, object] = {
            "retained": False,
            "path": None,
            "sha256": None,
        }
        if bool(episode["retain_animation_trace"]):
            path = _trace_path(episode_id)
            atomic_write_json_gzip(trace, path)
            trace_record = {
                "retained": True,
                "path": path.relative_to(
                    ARTIFACT_ROOT
                ).as_posix(),
                "sha256": sha256_file(path),
            }
        result = {
            **base,
            "wall_seconds": time.perf_counter() - started,
            "summary": dict(trace["summary"]),
            "offline_audit": dict(trace["offline_audit"]),
            "checker": _compact_checker_provenance(
                _WORKER_CHECKER
            ),
            "trace": trace_record,
        }
    except Exception as error:
        result = {
            **base,
            "wall_seconds": time.perf_counter() - started,
            "error": {
                "type": type(error).__name__,
                "message": str(error),
            },
        }
    atomic_write_json(result, _episode_path(episode_id))
    return result


def _existing_result(
    episode: Mapping[str, object],
    *,
    manifest_sha256: str,
    checkpoint_sha256: str,
) -> dict[str, object] | None:
    path = _episode_path(str(episode["episode_id"]))
    if not path.is_file():
        return None
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        return None
    if (
        payload.get("manifest_sha256") != manifest_sha256
        or payload.get("checkpoint_sha256") != checkpoint_sha256
        or payload.get("schema_version") != EPISODE_SCHEMA_VERSION
        or payload.get("protocol_version") != PROTOCOL_VERSION
        or payload.get("controller_policy") != DSTAR_CONTROLLER_POLICY
    ):
        return None
    trace = payload.get("trace")
    if bool(episode["retain_animation_trace"]):
        if (
            not isinstance(trace, Mapping)
            or trace.get("retained") is not True
            or not _trace_path(str(episode["episode_id"])).is_file()
            or trace.get("sha256")
            != sha256_file(_trace_path(str(episode["episode_id"])))
        ):
            return None
    return dict(payload)


def _safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def _confusion(
    records: Sequence[Mapping[str, object]],
    key: str,
) -> dict[str, dict[str, object]]:
    totals = {
        mode: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        for mode in MESSAGE_MODES
    }
    for record in records:
        summary = record.get("summary")
        if not isinstance(summary, Mapping):
            continue
        payload = summary.get(key)
        if not isinstance(payload, Mapping):
            continue
        for mode in MESSAGE_MODES:
            values = payload[mode]
            for name in totals[mode]:
                totals[mode][name] += int(values[name])
    result: dict[str, dict[str, object]] = {}
    for mode, values in totals.items():
        tp, fp = values["tp"], values["fp"]
        tn, fn = values["tn"], values["fn"]
        support = tp + fp + tn + fn
        result[mode] = {
            **values,
            "support": support,
            "accuracy": _safe_ratio(tp + tn, support),
            "precision": _safe_ratio(tp, tp + fp),
            "recall": _safe_ratio(tp, tp + fn),
            "f1": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        }
    return result


def aggregate_group(
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    summaries = [
        record["summary"]
        for record in records
        if isinstance(record.get("summary"), Mapping)
    ]
    errors = len(records) - len(summaries)
    completed = sum(bool(value["completed"]) for value in summaries)
    safe = sum(bool(value["safe"]) for value in summaries)
    completed_and_safe = sum(
        bool(value["completed_and_safe"]) for value in summaries
    )
    agents_total = sum(int(value["agents_total"]) for value in summaries)
    agents_arrived = sum(
        int(value["agents_arrived"]) for value in summaries
    )
    sender_edges = sum(
        int(value["gat_obstacle_sender_edges"]) for value in summaries
    )
    baseline_edges = sum(
        int(value["gat_all_world_sender_edges_baseline"])
        for value in summaries
    )
    return {
        "episodes": len(records),
        "results": len(summaries),
        "errors": errors,
        "status_counts": dict(
            sorted(
                Counter(
                    str(value["status"]) for value in summaries
                ).items()
            )
        ),
        "completed": completed,
        "completion_rate": _safe_ratio(completed, len(records)),
        "safe": safe,
        "safe_rate": _safe_ratio(safe, len(records)),
        "completed_and_safe": completed_and_safe,
        "safe_completion_rate": _safe_ratio(
            completed_and_safe,
            len(records),
        ),
        "agents_total": agents_total,
        "agents_arrived": agents_arrived,
        "agent_arrival_rate": _safe_ratio(
            agents_arrived,
            agents_total,
        ),
        "total_ticks": sum(int(value["ticks"]) for value in summaries),
        "wall_seconds_sum": sum(
            float(record.get("wall_seconds", 0.0))
            for record in records
        ),
        "executed_collision_joint_actions": sum(
            int(value["safety_violations"]) for value in summaries
        ),
        "executed_collision_movers": sum(
            int(value["executed_exact_collision_movers"])
            for value in summaries
        ),
        "planner_wall_proposals": sum(
            int(value["planner_wall_proposals"]) for value in summaries
        ),
        "shared_obstacles_learned": sum(
            int(value["shared_obstacles_learned"]) for value in summaries
        ),
        "true_obstacles_learned": sum(
            int(value["true_obstacles_learned"]) for value in summaries
        ),
        "false_obstacles_learned": sum(
            int(value["false_obstacles_learned"]) for value in summaries
        ),
        "obstacle_attributed_vetoes": sum(
            int(value["obstacle_attributed_vetoes"])
            for value in summaries
        ),
        "dstar_total_expansions": sum(
            int(value["dstar_total_expansions"]) for value in summaries
        ),
        "model_vetoes": sum(
            int(value["model_vetoes"]) for value in summaries
        ),
        "control_gat_vetoes": sum(
            int(value["control_gat_vetoes"]) for value in summaries
        ),
        "ignored_nonmoving_vetoes": sum(
            int(value["ignored_nonmoving_vetoes"])
            for value in summaries
        ),
        "repeated_joint_state_breaks": sum(
            int(value["repeated_joint_state_breaks"])
            for value in summaries
        ),
        "replans": sum(int(value["replans"]) for value in summaries),
        "uncommitted_ticks": sum(
            int(value["uncommitted_ticks"]) for value in summaries
        ),
        "gat_assessments": sum(
            int(value["gat_assessments"]) for value in summaries
        ),
        "gat_obstacle_sender_instances": sum(
            int(value["gat_obstacle_sender_instances"])
            for value in summaries
        ),
        "gat_obstacle_sender_edges": sender_edges,
        "gat_all_world_sender_edges_baseline": baseline_edges,
        "gat_obstacle_sender_edge_reduction_rate": (
            _safe_ratio(
                baseline_edges - sender_edges,
                baseline_edges,
            )
        ),
        "naive_gat_per_mode_confusion": _confusion(
            records,
            "naive_gat_per_mode_confusion",
        ),
        "all_assessment_gat_per_mode_confusion": _confusion(
            records,
            "gat_per_mode_confusion",
        ),
    }


def _group(
    records: Sequence[Mapping[str, object]],
    field: str,
    *,
    nested_world: bool = False,
) -> dict[str, dict[str, object]]:
    def value(record: Mapping[str, object]) -> str:
        if nested_world:
            world = record["world"]
            assert isinstance(world, Mapping)
            return str(world[field])
        return str(record[field])

    values = sorted({value(record) for record in records})
    return {
        item: aggregate_group(
            [record for record in records if value(record) == item]
        )
        for item in values
    }


def aggregate_results(
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    return {
        "overall": aggregate_group(records),
        "by_division": _group(records, "division"),
        "by_goal_mode": _group(records, "goal_mode"),
        "by_size": _group(records, "size", nested_world=True),
        "by_agent_count": _group(records, "agent_count"),
        "by_target_count": _group(records, "target_count"),
    }


def run_benchmark(
    *,
    manifest_path: Path | str = MANIFEST_PATH,
    data_root: Path | str = DATA_ROOT,
    checkpoint: Path | str = CHECKPOINT_PATH,
    output_path: Path | str = RESULT_PATH,
    workers: int = DEFAULT_WORKERS,
    force: bool = False,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("workers must be positive")
    ensure_artifact_directories()
    checkpoint_path = Path(checkpoint).expanduser().resolve(strict=True)
    manifest = load_manifest(
        manifest_path,
        checkpoint=checkpoint_path,
    )
    manifest_sha256 = str(manifest["manifest_sha256"])
    checkpoint_sha256 = sha256_file(checkpoint_path)
    raw_episodes = manifest["episodes"]
    if not isinstance(raw_episodes, list) or len(raw_episodes) != TOTAL_WORLDS:
        raise ValueError("manifest does not contain 100 episodes")

    records_by_id: dict[str, dict[str, object]] = {}
    pending: list[dict[str, object]] = []
    for raw_episode in raw_episodes:
        if not isinstance(raw_episode, Mapping):
            raise ValueError("manifest episode must be a mapping")
        episode = dict(raw_episode)
        existing = (
            None
            if force
            else _existing_result(
                episode,
                manifest_sha256=manifest_sha256,
                checkpoint_sha256=checkpoint_sha256,
            )
        )
        if existing is None:
            pending.append(
                {
                    "episode": episode,
                    "data_root": str(
                        Path(data_root).expanduser().resolve(strict=True)
                    ),
                    "manifest_sha256": manifest_sha256,
                    "checkpoint_sha256": checkpoint_sha256,
                }
            )
        else:
            records_by_id[str(episode["episode_id"])] = existing

    started = time.perf_counter()
    if workers == 1:
        _initialize_worker(str(checkpoint_path))
        for completed, task in enumerate(pending, start=1):
            result = _run_task(task)
            records_by_id[str(result["episode_id"])] = result
            print(
                f"[{completed}/{len(pending)}] {result['episode_id']}",
                flush=True,
            )
    elif pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(pending)),
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(str(checkpoint_path),),
        ) as executor:
            futures = {
                executor.submit(_run_task, task): task
                for task in pending
            }
            for completed, future in enumerate(
                as_completed(futures),
                start=1,
            ):
                result = future.result()
                records_by_id[str(result["episode_id"])] = result
                print(
                    f"[{completed}/{len(pending)}] "
                    f"{result['episode_id']}",
                    flush=True,
                )

    records = [
        records_by_id[str(episode["episode_id"])]
        for episode in raw_episodes
    ]
    if len(records) != TOTAL_WORLDS:
        raise RuntimeError("benchmark did not retain all 100 episode records")
    for record in records:
        if not bool(record.get("retain_animation_trace")):
            continue
        path = _trace_path(str(record["episode_id"]))
        record["trace"] = {
            "retained": True,
            "path": path.relative_to(
                ARTIFACT_ROOT
            ).as_posix(),
            "sha256": sha256_file(path),
        }
        atomic_write_json(record, _episode_path(str(record["episode_id"])))
    result = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "run": {
            "manifest_sha256": manifest_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "episodes": TOTAL_WORLDS,
            "workers": workers,
            "force": force,
            "resumed_episode_count": TOTAL_WORLDS - len(pending),
            "executed_episode_count": len(pending),
            "wall_seconds_this_invocation": (
                time.perf_counter() - started
            ),
            "protocol_frozen_before_execution": True,
        },
        "aggregate": aggregate_results(records),
        "episodes": records,
        "errors": [
            {
                "episode_id": record["episode_id"],
                "error": record["error"],
            }
            for record in records
            if "error" in record
        ],
        "claim_boundaries": {
            "discrete_only": True,
            "known_map": False,
            "planner_obstacle_blind": True,
            "sensor_blind": False,
            "true_obstacles_used_for_action_space_sender_selection": True,
            "true_obstacles_supplied_to_dstar": False,
            "all_episodes_ood_agent_count": True,
            "all_world_sizes_within_training_range": True,
            "dynamic_sender_policy_post_training": True,
            "globally_optimal_mapf": False,
            "exact_labels_influence_action_acceptance": False,
            "exact_labels_stop_after_committed_violation": True,
            "paired_engineering_replay": True,
            "obstacle_blind_policy_piloted_before_full_replay": True,
            "liveness_policy_selected_after_v4_full_replay": True,
            "cycle_break_policy_selected_after_v5_full_replay": True,
            "sealed_test_claim": False,
        },
    }
    atomic_write_json(result, output_path)
    atomic_write_text(build_markdown(result), REPORT_PATH)
    return result


def render_animations(
    *,
    result_path: Path | str = RESULT_PATH,
    output_root: Path | str = ANIMATION_ROOT,
    force: bool = True,
) -> dict[str, object]:
    payload = load_json(result_path)
    if not isinstance(payload, Mapping):
        raise ValueError("benchmark result must be a mapping")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("benchmark result has no episodes")
    selected = [
        episode
        for episode in episodes
        if isinstance(episode, Mapping)
        and bool(episode.get("retain_animation_trace"))
    ]
    if len(selected) != TOTAL_ANIMATIONS:
        raise ValueError(
            f"benchmark must retain exactly {TOTAL_ANIMATIONS} "
            "animation traces"
        )
    selected_ids = [
        str(episode["episode_id"]) for episode in selected
    ]
    if selected_ids != list(ANIMATION_EPISODE_IDS):
        raise ValueError("retained animation IDs/order differ from protocol")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for index, episode in enumerate(selected, start=1):
        if "error" in episode:
            raise RuntimeError(
                f"cannot animate failed episode {episode['episode_id']}"
            )
        episode_id = str(episode["episode_id"])
        trace_path = _trace_path(episode_id)
        if not trace_path.is_file():
            raise FileNotFoundError(f"missing trace: {trace_path}")
        gif_path = output / f"{index:02d}_{episode_id}.gif"
        if force or not gif_path.is_file():
            render_largeworld_reference_gif(
                trace_path,
                gif_path,
                difficulty=(
                    f"{episode['division']} · {episode['goal_mode']}"
                ),
                config=LargeworldStyleConfig(
                    max_frames=180,
                    final_hold_frames=7,
                ),
            )
        entry = {
            "order": index,
            "episode_id": episode_id,
            "division": episode["division"],
            "goal_mode": episode["goal_mode"],
            "agent_count": episode["agent_count"],
            "target_count": episode["target_count"],
            "status": episode["summary"]["status"],  # type: ignore[index]
            "safe": episode["summary"]["safe"],  # type: ignore[index]
            "completed": episode["summary"]["completed"],  # type: ignore[index]
            "trace_filename": trace_path.name,
            "trace_sha256": sha256_file(trace_path),
            "gif_filename": gif_path.name,
            "gif_sha256": sha256_file(gif_path),
        }
        entries.append(entry)
        print(
            f"[{index}/{TOTAL_ANIMATIONS}] {gif_path.name}",
            flush=True,
        )
    index_payload = {
        "schema_version": ANIMATION_INDEX_SCHEMA_VERSION,
        "manifest_sha256": payload["run"]["manifest_sha256"],
        "checkpoint_sha256": payload["run"]["checkpoint_sha256"],
        "benchmark_result_sha256": sha256_file(result_path),
        "animation_count": len(entries),
        "style_reference": (
            "dadence_discrete_gat_final final 972x648 large-world style; "
            "blindness overlays added"
        ),
        "animations": entries,
    }
    atomic_write_json(index_payload, ANIMATION_INDEX_PATH)
    atomic_write_text(
        build_markdown(payload, animations=entries),
        REPORT_PATH,
    )
    return index_payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare, run, and animate the final discrete benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, default=DATA_ROOT)
    prepare.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    prepare.add_argument("--manifest", type=Path, required=True)

    run = subparsers.add_parser("run")
    run.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    run.add_argument("--data-root", type=Path, default=DATA_ROOT)
    run.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    run.add_argument("--output", type=Path, default=RESULT_PATH)
    run.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    run.add_argument("--force", action="store_true")

    animate = subparsers.add_parser("animate")
    animate.add_argument("--result", type=Path, default=RESULT_PATH)
    animate.add_argument("--output-root", type=Path, default=ANIMATION_ROOT)
    animate.add_argument("--no-force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        manifest = write_manifest(
            output_path=args.manifest,
            data_root=args.data_root,
            checkpoint=args.checkpoint,
        )
        print(
            f"Wrote {len(manifest['episodes'])} frozen episodes to "
            f"{args.manifest}"
        )
        return 0
    if args.command == "run":
        result = run_benchmark(
            manifest_path=args.manifest,
            data_root=args.data_root,
            checkpoint=args.checkpoint,
            output_path=args.output,
            workers=args.workers,
            force=args.force,
        )
        overall = result["aggregate"]["overall"]
        print(
            f"Completed safely: {overall['completed_and_safe']}/"
            f"{overall['episodes']}"
        )
        return 0
    index = render_animations(
        result_path=args.result,
        output_root=args.output_root,
        force=not args.no_force,
    )
    print(f"Wrote {index['animation_count']} GIFs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "aggregate_group",
    "aggregate_results",
    "main",
    "render_animations",
    "run_benchmark",
]
