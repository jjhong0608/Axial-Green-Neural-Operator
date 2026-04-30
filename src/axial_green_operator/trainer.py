"""Training loop for the axial Green operator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from axial_green_operator.config import ExperimentConfig
from axial_green_operator.data import (
    Batch,
    Sample,
    collate_manufactured_samples,
    move_batch_to,
    sample_to_tensors,
)
from axial_green_operator.io import save_model_with_config
from axial_green_operator.logging_mixin import LoggingMixin
from axial_green_operator.numerics import relative_l2
from axial_green_operator.visualizer import PlotlyTrainingVisualizer


class Trainer(LoggingMixin):
    """Train and evaluate an AxialGreenOperator."""

    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        work_dir: Path | str,
    ) -> None:
        super().__init__(logger_name="axial_green_operator.trainer", work_dir=work_dir)
        self.model = model
        self.config = config
        self.work_dir = Path(work_dir)
        self.device = self._resolve_device(config.training.device)
        self.dtype = config.model.dtype
        self.model.to(device=self.device, dtype=self.dtype)
        self.visualizer = PlotlyTrainingVisualizer()
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_rel_l2": [],
            "val_loss": [],
            "val_rel_l2": [],
        }

    def train(
        self,
        train_dataset: Dataset[Sample],
        val_dataset: Dataset[Sample],
        test_dataset: Dataset[Sample] | None = None,
    ) -> dict[str, Any]:
        """Run the configured training loop and save final artifacts."""

        train_loader = self._make_loader(train_dataset, shuffle=True)
        val_loader = self._make_loader(val_dataset, shuffle=False)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.training.learning_rate)

        self.logger.info("Starting training for %d epochs", self.config.training.epochs)
        for epoch in range(1, self.config.training.epochs + 1):
            train_loss, train_rel_l2 = self._run_epoch(train_loader, optimizer)
            val_loss, val_rel_l2 = self._evaluate(val_loader)
            self.history["train_loss"].append(train_loss)
            self.history["train_rel_l2"].append(train_rel_l2)
            self.history["val_loss"].append(val_loss)
            self.history["val_rel_l2"].append(val_rel_l2)

            if epoch % self.config.training.log_interval == 0:
                lr = optimizer.param_groups[0]["lr"]
                self.logger.info(
                    "epoch=%d train_loss=%.6e train_rel_l2=%.6e "
                    "val_loss=%.6e val_rel_l2=%.6e lr=%.6e",
                    epoch,
                    train_loss,
                    train_rel_l2,
                    val_loss,
                    val_rel_l2,
                    lr,
                )

            should_save_epoch = (
                self.config.pipeline.save_every_epochs > 0
                and epoch % self.config.pipeline.save_every_epochs == 0
            )
            if should_save_epoch:
                self._save_checkpoint(name=f"model_epoch_{epoch}.safetensors")

        metrics = self._final_metrics()
        if test_dataset is not None:
            test_loss, test_rel_l2 = self.evaluate(test_dataset)
            metrics["test_loss"] = test_loss
            metrics["test_rel_l2"] = test_rel_l2
            self.logger.info("test_loss=%.6e test_rel_l2=%.6e", test_loss, test_rel_l2)

        self._save_checkpoint(name="model.safetensors")
        self._save_artifacts(val_dataset=val_dataset, metrics=metrics)
        return metrics

    def evaluate(self, dataset: Dataset[Sample]) -> tuple[float, float]:
        """Evaluate a dataset without updating model parameters."""

        return self._evaluate(self._make_loader(dataset, shuffle=False))

    def _make_loader(self, dataset: Dataset[Sample], shuffle: bool) -> DataLoader[Any]:
        generator = torch.Generator(device="cpu").manual_seed(self.config.dataset.seed)
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=shuffle,
            collate_fn=collate_manufactured_samples,
            generator=generator,
        )

    def _run_epoch(
        self,
        loader: DataLoader[Any],
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        total_rel_l2 = 0.0
        total_count = 0
        for batch in loader:
            inputs, targets, coeffs = move_batch_to(
                cast(Batch, batch), device=self.device, dtype=self.dtype
            )
            optimizer.zero_grad(set_to_none=True)
            predictions = self.model(inputs, coeffs)
            loss = self._loss(predictions, targets)
            loss.backward()
            optimizer.step()

            batch_count = inputs.shape[0]
            total_loss += float(loss.detach().cpu().item()) * batch_count
            rel_l2_value = float(relative_l2(predictions.detach(), targets).cpu().item())
            total_rel_l2 += rel_l2_value * batch_count
            total_count += batch_count

        return total_loss / total_count, total_rel_l2 / total_count

    def _evaluate(self, loader: DataLoader[Any]) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_rel_l2 = 0.0
        total_count = 0
        with torch.no_grad():
            for batch in loader:
                inputs, targets, coeffs = move_batch_to(
                    cast(Batch, batch), device=self.device, dtype=self.dtype
                )
                predictions = self.model(inputs, coeffs)
                loss = self._loss(predictions, targets)
                batch_count = inputs.shape[0]
                total_loss += float(loss.detach().cpu().item()) * batch_count
                total_rel_l2 += float(relative_l2(predictions, targets).cpu().item()) * batch_count
                total_count += batch_count
        return total_loss / total_count, total_rel_l2 / total_count

    def _loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return torch.mean((predictions - targets).square())

    def _save_checkpoint(self, name: str = "model.safetensors") -> Path:
        path = self.work_dir / name
        saved_path = save_model_with_config(self.model, path, self.config)
        self.logger.info("Saved checkpoint: %s", saved_path)
        return saved_path

    def _save_artifacts(self, val_dataset: Dataset[Sample], metrics: dict[str, Any]) -> None:
        metrics_path = self.work_dir / "metrics.json"
        serializable = self._metrics_for_json(metrics)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2)
            handle.write("\n")
        self.logger.info("Saved metrics: %s", metrics_path)

        if not self.config.pipeline.make_plots:
            return

        self.visualizer.save_loss_curve(self.history, self.work_dir / "loss_curve.html")
        sample_inputs, sample_target, sample_coeffs = sample_to_tensors(val_dataset[0])
        batch = (
            sample_inputs.unsqueeze(0),
            sample_target.unsqueeze(0),
            {name: tensor.unsqueeze(0) for name, tensor in sample_coeffs.items()},
        )
        inputs, targets, coeffs = move_batch_to(batch, device=self.device, dtype=self.dtype)
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(inputs, coeffs)
        self.visualizer.save_prediction_sample(
            target=targets[0],
            prediction=prediction[0],
            path=self.work_dir / "prediction_sample.html",
        )
        self.logger.info("Saved Plotly artifacts in %s", self.work_dir)

    def _final_metrics(self) -> dict[str, Any]:
        return {
            "train_loss": self.history["train_loss"][-1],
            "train_rel_l2": self.history["train_rel_l2"][-1],
            "val_loss": self.history["val_loss"][-1],
            "val_rel_l2": self.history["val_rel_l2"][-1],
            "history": self.history,
        }

    @staticmethod
    def _metrics_for_json(metrics: dict[str, Any]) -> dict[str, Any]:
        serializable: dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                serializable[key] = float(value.detach().cpu().item())
            elif isinstance(value, dict):
                serializable[key] = Trainer._metrics_for_json(value)
            elif isinstance(value, list):
                serializable[key] = [float(item) for item in value]
            else:
                serializable[key] = value
        return serializable

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            msg = f"Requested device {device_name!r}, but CUDA is not available."
            raise RuntimeError(msg)
        return torch.device(device_name)
