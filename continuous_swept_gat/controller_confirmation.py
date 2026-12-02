"""One-shot confirmation evaluation consuming a frozen development lock."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .controller_evaluation import run_controller_evaluation
from .episodes import load_or_create_split_suite
from .threshold_development import (
    CONFIRMATION_EPISODES,
    CONFIRMATION_SEED,
    CONFIRMATION_SUITE_NAME,
)


def _canonical_hash(payload: object) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_and_validate_threshold_lock(
    lock_path: Path,
    checkpoint_path: Path,
) -> dict[str, object]:
    lock = json.loads(lock_path.read_text())
    if lock.get("protocol_id") != "continuous_controller_threshold_lock_v1":
        raise ValueError("Threshold-lock protocol mismatch")
    claimed_hash = lock.get("threshold_lock_sha256")
    core = {key: value for key, value in lock.items() if key != "threshold_lock_sha256"}
    if _canonical_hash(core) != claimed_hash:
        raise ValueError("Threshold-lock hash mismatch")
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_hash != lock.get("checkpoint_sha256"):
        raise ValueError("Threshold lock belongs to a different checkpoint")
    reserved = lock.get("confirmation_reserved_unseen", {})
    expected = {
        "suite_name": CONFIRMATION_SUITE_NAME,
        "episodes": CONFIRMATION_EPISODES,
        "seed": CONFIRMATION_SEED,
    }
    if reserved != expected:
        raise ValueError("Threshold lock has a different reserved confirmation suite")
    return lock


def run_locked_confirmation(
    output_dir: Path,
    checkpoint_path: Path,
    threshold_lock_path: Path,
    max_steps: int = 200,
    stall_limit: int = 8,
) -> dict[str, object]:
    """Evaluate one locked threshold; no threshold selection occurs here."""

    if (output_dir / "controller_results.json").exists():
        raise FileExistsError(
            "Confirmation result already exists; refusing to evaluate it again"
        )
    lock = load_and_validate_threshold_lock(threshold_lock_path, checkpoint_path)
    _, confirmation_manifest = load_or_create_split_suite(
        output_dir / "episode_manifest.json",
        CONFIRMATION_EPISODES,
        CONFIRMATION_SEED,
        CONFIRMATION_SUITE_NAME,
    )
    if confirmation_manifest["episode_sha256"] == lock["development_episode_sha256"]:
        raise ValueError("Development and confirmation episode hashes are identical")
    if confirmation_manifest["group_id_prefix"].endswith(
        str(lock["development_suite_name"])
    ):
        raise ValueError("Development and confirmation group prefixes overlap")

    provenance = {
        "threshold_lock": str(threshold_lock_path.resolve()),
        "threshold_lock_sha256": lock["threshold_lock_sha256"],
        "development_suite_name": lock["development_suite_name"],
        "development_seed": lock["development_seed"],
        "development_episode_sha256": lock["development_episode_sha256"],
        "selection_mode": lock["selection_mode"],
        "selection_used_confirmation_data": False,
        "suite_disjointness_checked": True,
    }
    return run_controller_evaluation(
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        num_episodes=CONFIRMATION_EPISODES,
        episode_seed=CONFIRMATION_SEED,
        max_steps=max_steps,
        stall_limit=stall_limit,
        run_kind="locked_confirmation_30",
        episode_suite_name=CONFIRMATION_SUITE_NAME,
        gat_threshold=float(lock["selected_threshold"]),
        selection_provenance=provenance,
    )
