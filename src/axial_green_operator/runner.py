"""Experiment runner for the axial Green operator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from axial_green_operator.config import ExperimentConfig
from axial_green_operator.data import ManufacturedPoissonDataset
from axial_green_operator.logging_mixin import LoggingMixin
from axial_green_operator.model import AxialGreenOperator
from axial_green_operator.trainer import Trainer


class Runner(LoggingMixin):
    """Create datasets, model, and trainer from a parsed experiment config."""

    def __init__(self, config: ExperimentConfig, work_dir: Path | str) -> None:
        super().__init__(logger_name="axial_green_operator.runner", work_dir=work_dir)
        self.config = config
        self.work_dir = Path(work_dir)

    def run(self) -> dict[str, Any]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Creating manufactured datasets")
        train_dataset = ManufacturedPoissonDataset(
            self.config.dataset,
            sample_count=self.config.dataset.train_samples,
            seed_offset=0,
        )
        val_dataset = ManufacturedPoissonDataset(
            self.config.dataset,
            sample_count=self.config.dataset.val_samples,
            seed_offset=10_000,
        )
        test_dataset = ManufacturedPoissonDataset(
            self.config.dataset,
            sample_count=self.config.dataset.test_samples,
            seed_offset=20_000,
        )

        self.logger.info("Creating AxialGreenOperator")
        model = AxialGreenOperator(
            model_config=self.config.model,
            grid_size=self.config.dataset.grid_size,
        )
        trainer = Trainer(model=model, config=self.config, work_dir=self.work_dir)
        return trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
        )
