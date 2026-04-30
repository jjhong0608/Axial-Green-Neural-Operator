"""Dataclass configuration and JSON loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import torch

CoefficientMode = Literal["smooth_sine", "random_fourier"]
ForcingMode = Literal["manufactured_solution", "random_fourier"]
ResidualType = Literal["line_deeponet", "local_mlp"]
IntegrationRule = Literal["simpson", "trapezoid"]
ActivationName = Literal["tanh", "relu", "gelu", "rational"]


@dataclass
class DatasetConfig:
    """Synthetic dataset settings."""

    grid_size: int = 17
    train_samples: int = 64
    val_samples: int = 16
    test_samples: int = 16
    coefficient_mode: CoefficientMode = "smooth_sine"
    forcing_mode: ForcingMode = "manufactured_solution"
    coefficient_amplitude: float = 0.3
    seed: int = 0
    dtype: torch.dtype = torch.float64


@dataclass
class KernelConfig:
    """Axial Green kernel settings."""

    residual_type: ResidualType = "line_deeponet"
    use_analytic_wrap: bool = True
    use_x_kernel: bool = True
    use_y_kernel: bool = True
    learnable_lambdas: bool = False
    lambda_x: float = 1.0
    lambda_y: float = 1.0
    integration_rule: IntegrationRule = "simpson"


@dataclass
class ModelConfig:
    """Axial operator architecture settings."""

    in_channels: int = 9
    out_channels: int = 1
    width: int = 32
    depth: int = 3
    hidden_dim: int = 64
    activation: ActivationName = "gelu"
    use_bias: bool = True
    dropout: float = 0.0
    use_output_envelope: bool = True
    kernel: KernelConfig = field(default_factory=KernelConfig)
    dtype: torch.dtype = torch.float64


@dataclass
class TrainingConfig:
    """Training loop settings."""

    learning_rate: float = 1e-3
    epochs: int = 20
    batch_size: int = 4
    device: str = "cpu"
    log_interval: int = 1
    integration_rule: IntegrationRule = "simpson"


@dataclass
class PipelineConfig:
    """Artifact and pipeline settings."""

    save_every_epochs: int = 0
    make_plots: bool = True


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


T = TypeVar("T")


def dtype_from_string(value: str | torch.dtype) -> torch.dtype:
    """Convert a JSON dtype string into a torch dtype."""

    if isinstance(value, torch.dtype):
        return value
    normalized = value.replace("torch.", "").lower()
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float": torch.float32,
        "float64": torch.float64,
        "double": torch.float64,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[normalized]
    except KeyError as exc:
        msg = f"Unsupported dtype string: {value!r}"
        raise ValueError(msg) from exc


def dtype_to_string(dtype: torch.dtype) -> str:
    """Convert a torch dtype into a compact JSON-friendly string."""

    if dtype is torch.float64:
        return "float64"
    if dtype is torch.float32:
        return "float32"
    if dtype is torch.float16:
        return "float16"
    if dtype is torch.bfloat16:
        return "bfloat16"
    msg = f"Unsupported dtype for serialization: {dtype}"
    raise ValueError(msg)


def _known_only(data: dict[str, Any], allowed: set[str], section: str) -> dict[str, Any]:
    unknown = set(data) - allowed
    if unknown:
        joined = ", ".join(sorted(unknown))
        msg = f"Unknown keys in {section} config: {joined}"
        raise ValueError(msg)
    return data


def _literal(value: str, allowed: set[str], field_name: str) -> str:
    if value not in allowed:
        joined = ", ".join(sorted(allowed))
        msg = f"Unsupported {field_name}: {value!r}. Expected one of: {joined}"
        raise ValueError(msg)
    return value


def _dataset_from_dict(data: dict[str, Any]) -> DatasetConfig:
    allowed = set(DatasetConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "dataset")
    if "dtype" in values:
        values["dtype"] = dtype_from_string(values["dtype"])
    if "coefficient_mode" in values:
        values["coefficient_mode"] = _literal(
            values["coefficient_mode"], {"smooth_sine", "random_fourier"}, "coefficient_mode"
        )
    if "forcing_mode" in values:
        values["forcing_mode"] = _literal(
            values["forcing_mode"], {"manufactured_solution", "random_fourier"}, "forcing_mode"
        )
    return DatasetConfig(**values)


def _kernel_from_dict(data: dict[str, Any]) -> KernelConfig:
    allowed = set(KernelConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "kernel")
    if "residual_type" in values:
        values["residual_type"] = _literal(
            values["residual_type"], {"line_deeponet", "local_mlp"}, "residual_type"
        )
    if "integration_rule" in values:
        values["integration_rule"] = _literal(
            values["integration_rule"], {"simpson", "trapezoid"}, "integration_rule"
        )
    return KernelConfig(**values)


def _model_from_dict(data: dict[str, Any]) -> ModelConfig:
    allowed = set(ModelConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "model")
    if "dtype" in values:
        values["dtype"] = dtype_from_string(values["dtype"])
    if "activation" in values:
        values["activation"] = _literal(
            values["activation"], {"tanh", "relu", "gelu", "rational"}, "activation"
        )
    if "kernel" in values:
        values["kernel"] = _kernel_from_dict(cast(dict[str, Any], values["kernel"]))
    return ModelConfig(**values)


def _training_from_dict(data: dict[str, Any]) -> TrainingConfig:
    allowed = set(TrainingConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "training")
    if "integration_rule" in values:
        values["integration_rule"] = _literal(
            values["integration_rule"], {"simpson", "trapezoid"}, "integration_rule"
        )
    return TrainingConfig(**values)


def _pipeline_from_dict(data: dict[str, Any]) -> PipelineConfig:
    allowed = set(PipelineConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "pipeline")
    return PipelineConfig(**values)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Build an experiment config from a nested dictionary."""

    allowed = set(ExperimentConfig.__dataclass_fields__)
    values = _known_only(dict(data), allowed, "experiment")
    return ExperimentConfig(
        dataset=_dataset_from_dict(cast(dict[str, Any], values.get("dataset", {}))),
        model=_model_from_dict(cast(dict[str, Any], values.get("model", {}))),
        training=_training_from_dict(cast(dict[str, Any], values.get("training", {}))),
        pipeline=_pipeline_from_dict(cast(dict[str, Any], values.get("pipeline", {}))),
    )


def load_config(path: Path | str) -> ExperimentConfig:
    """Load a JSON experiment configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        msg = f"Config root must be an object: {config_path}"
        raise ValueError(msg)
    return config_from_dict(cast(dict[str, Any], raw))


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    """Convert config dataclasses into JSON-serializable dictionaries."""

    values = cast(dict[str, Any], asdict(config))
    values["dataset"]["dtype"] = dtype_to_string(config.dataset.dtype)
    values["model"]["dtype"] = dtype_to_string(config.model.dtype)
    return values


def save_config(config: ExperimentConfig, path: Path | str) -> None:
    """Save a parsed config in normalized JSON form."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(config_to_dict(config), handle, indent=2)
        handle.write("\n")
