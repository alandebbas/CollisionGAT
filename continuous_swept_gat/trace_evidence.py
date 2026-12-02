"""Summarize representative evidence from an already locked confirmation run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_trace_evidence(controller_output: Path) -> dict[str, object]:
    results_path = controller_output / "controller_results.json"
    results = json.loads(results_path.read_text())
    manifest = json.loads((controller_output / "episode_manifest.json").read_text())
    if results.get("run_kind") != "locked_confirmation_30":
        raise ValueError("Trace evidence must come from the locked confirmation run")
    expected_prefix = str(manifest["group_id_prefix"])
    rows: list[dict[str, object]] = []
    for relative_path in results["representative_traces"]:
        trace_path = controller_output / relative_path
        trace = json.loads(trace_path.read_text())
        episode_id = str(trace["episode"]["group_id"])
        if not episode_id.startswith(expected_prefix):
            raise ValueError("Representative trace is not from the confirmation suite")
        conflict_candidates = [
            {
                "timestep": frame["timestep"],
                "assessment": candidate["assessment"],
                "decision": candidate["decision"],
                "event_types": sorted(
                    {event["type"] for event in candidate["exact_events"]}
                ),
                "unsafe_ids": candidate["unsafe_ids"],
                "exact_labels": candidate["exact_labels"],
                "scores": candidate["scores"],
            }
            for frame in trace["frames"]
            for candidate in frame["candidates"]
            if candidate["exact_events"]
        ]
        rows.append(
            {
                "case_name": trace["episode"]["case_name"],
                "episode_id": episode_id,
                "controller": trace["controller"],
                "termination": trace["result"]["termination"],
                "completed": trace["result"]["completed"],
                "arrived_agents": trace["result"]["arrived_agents"],
                "agents": trace["result"]["agents"],
                "executed_collision_events": trace["result"][
                    "executed_collision_events"
                ],
                "executed_collision_details": trace["result"][
                    "executed_collision_details"
                ],
                "repair_evaluations": trace["result"]["repair_evaluations"],
                "holds": trace["result"]["holds"],
                "observed_exact_event_types": sorted(
                    {
                        event_type
                        for candidate in conflict_candidates
                        for event_type in candidate["event_types"]
                    }
                ),
                "first_conflict_candidate": (
                    conflict_candidates[0] if conflict_candidates else None
                ),
                "trace": relative_path,
                "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            }
        )
    payload = {
        "protocol_id": "continuous_confirmation_trace_evidence_v1",
        "source_run_kind": results["run_kind"],
        "source_results_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
        "confirmation_episode_sha256": results["episode_sha256"],
        "checkpoint_sha256": results["checkpoint_sha256"],
        "threshold": results["gat_full_threshold"],
        "threshold_lock_sha256": results["selection_provenance"][
            "threshold_lock_sha256"
        ],
        "rows": rows,
    }
    _write_json(controller_output / "trace_evidence.json", payload)
    labels = {
        "ungated_direct_to_goal": "Ungated",
        "frozen_swept_collision_gat": "Frozen GAT",
        "exact_swept_oracle": "Exact oracle",
    }
    lines = [
        "# Locked Confirmation Trace Evidence",
        "",
        f"All rows come from confirmation manifest `{results['episode_sha256']}` "
        f"at the locked GAT threshold `{results['gat_full_threshold']}`.",
        "",
        "| Case | System | Outcome | Executed events | Repairs | Holds | Exact event observed in proposals |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    case_order = {"head_on": 0, "obstacle_entry": 1, "converging_agents": 2}
    system_order = {
        "ungated_direct_to_goal": 0,
        "frozen_swept_collision_gat": 1,
        "exact_swept_oracle": 2,
    }
    for row in sorted(
        rows,
        key=lambda item: (
            case_order[str(item["case_name"])],
            system_order[str(item["controller"])],
        ),
    ):
        lines.append(
            f"| {str(row['case_name']).replace('_', ' ')} | "
            f"{labels[str(row['controller'])]} | {row['termination']} | "
            f"{row['executed_collision_events']} | {row['repair_evaluations']} | "
            f"{row['holds']} | {', '.join(row['observed_exact_event_types'])} |"
        )
    lines.extend(
        [
            "",
            "The proposal event column is audit evidence: it shows that the locked traces "
            "actually exercise the intended swept collision type. Only events listed as "
            "executed were committed. The frozen GAT stalls safely in the head-on case but "
            "commits a false negative in both the obstacle-entry and converging cases.",
        ]
    )
    (controller_output / "TRACE_EVIDENCE.md").write_text("\n".join(lines) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller_output", type=Path)
    args = parser.parse_args()
    payload = build_trace_evidence(args.controller_output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
