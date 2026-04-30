from __future__ import annotations

import math

import torch

from axial_green_operator.config import (
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    PipelineConfig,
    TrainingConfig,
)
from axial_green_operator.runner import Runner


def test_training_smoke_creates_artifacts(tmp_path) -> None:
    dtype = torch.float64
    config = ExperimentConfig(
        dataset=DatasetConfig(
            grid_size=9,
            train_samples=4,
            val_samples=2,
            test_samples=2,
            coefficient_amplitude=0.2,
            dtype=dtype,
        ),
        model=ModelConfig(width=8, depth=1, hidden_dim=8, dtype=dtype),
        training=TrainingConfig(epochs=1, batch_size=2, device="cpu"),
        pipeline=PipelineConfig(make_plots=True),
    )

    metrics = Runner(config=config, work_dir=tmp_path).run()

    assert math.isfinite(metrics["train_loss"])
    assert math.isfinite(metrics["val_loss"])
    assert (tmp_path / "training.log").exists()
    assert (tmp_path / "model.safetensors").exists() or (tmp_path / "model.pt").exists()
    assert (tmp_path / "loss_curve.html").exists()
    assert (tmp_path / "prediction_sample.html").exists()
