from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from .model import MultiHeadPairwiseAttentionGAT


def load_payload(path: Path, device: torch.device) -> Dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Unsupported checkpoint payload: {path}")
    return payload


def build_multihead_from_legacy_checkpoint(
    path: Path,
    device: torch.device,
    num_heads: int = 4,
    head_noise_std: float = 0.0,
    noise_seed: int = 0,
) -> Tuple[MultiHeadPairwiseAttentionGAT, Dict[str, Any]]:
    payload = load_payload(path, device=torch.device("cpu"))
    model = MultiHeadPairwiseAttentionGAT(
        input_dim=int(payload.get("input_dim", 7)),
        hidden_dim=int(payload.get("hidden_dim", 64)),
        num_heads=num_heads,
        dropout=float(payload.get("dropout", 0.10)),
    )
    model.initialize_from_legacy_state_dict(
        payload["model_state_dict"],
        head_noise_std=head_noise_std,
        noise_seed=noise_seed,
    )
    return model.to(device), payload


def load_multihead_checkpoint(
    path: Path,
    device: torch.device,
) -> Tuple[MultiHeadPairwiseAttentionGAT, Dict[str, Any]]:
    payload = load_payload(path, device=device)
    model_type = payload.get("model_type")
    if model_type != MultiHeadPairwiseAttentionGAT.MODEL_TYPE:
        raise ValueError(
            f"Checkpoint is not a multi-head raw-seven model: {path} "
            f"(model_type={model_type!r})"
        )

    model = MultiHeadPairwiseAttentionGAT(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_heads=int(payload["num_heads"]),
        dropout=float(payload["dropout"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def save_multihead_checkpoint(
    path: Path,
    model: MultiHeadPairwiseAttentionGAT,
    metadata: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **model.architecture_metadata(),
        **metadata,
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, path)
