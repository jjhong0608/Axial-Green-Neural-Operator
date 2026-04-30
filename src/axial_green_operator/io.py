"""Checkpoint input/output helpers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, cast

import torch

from axial_green_operator.config import ExperimentConfig, config_to_dict


def save_state_dict_safetensors(
    state_dict: dict[str, torch.Tensor],
    path: Path | str,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save a state dict as safetensors, falling back to torch.save on failure."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import save_file

        save_file(state_dict, str(output_path), metadata=metadata)
        return output_path
    except (ImportError, OSError, RuntimeError, ValueError) as exc:  # pragma: no cover
        fallback_path = output_path.with_suffix(".pt")
        warnings.warn(
            f"Failed to save safetensors checkpoint at {output_path}: {exc}. "
            f"Falling back to {fallback_path}.",
            RuntimeWarning,
            stacklevel=2,
        )
        torch.save({"state_dict": state_dict, "metadata": metadata or {}}, fallback_path)
        return fallback_path


def save_model_with_config(
    model: torch.nn.Module,
    path: Path | str,
    config: ExperimentConfig,
) -> Path:
    """Save model weights with lightweight metadata."""

    metadata = {"config": str(config_to_dict(config))}
    return save_state_dict_safetensors(dict(model.state_dict()), path, metadata=metadata)


def load_state_dict_auto(path: Path | str) -> dict[str, torch.Tensor]:
    """Load a state dict saved as safetensors or a torch checkpoint."""

    checkpoint_path = Path(path)
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(checkpoint_path)))

    loaded = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(loaded, dict) and "state_dict" in loaded:
        return cast(dict[str, torch.Tensor], loaded["state_dict"])
    if isinstance(loaded, dict):
        tensor_values = {
            key: value for key, value in loaded.items() if isinstance(value, torch.Tensor)
        }
        if tensor_values:
            return tensor_values
    msg = f"Unsupported checkpoint format: {checkpoint_path}"
    raise ValueError(msg)


def json_ready_metrics(metrics: dict[str, Any]) -> dict[str, float | list[float]]:
    """Normalize metrics into JSON-friendly floats/lists."""

    normalized: dict[str, float | list[float]] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            normalized[key] = float(value.detach().cpu().item())
        elif isinstance(value, list):
            normalized[key] = [float(item) for item in value]
        elif isinstance(value, int | float):
            normalized[key] = float(value)
    return normalized
