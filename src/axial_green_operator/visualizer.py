"""Plotly visualizations for training artifacts."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots


class PlotlyTrainingVisualizer:
    """Create HTML artifacts for loss curves and predictions."""

    def save_loss_curve(
        self,
        history: dict[str, list[float]],
        path: Path | str,
    ) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        epochs = list(range(1, len(history["train_loss"]) + 1))
        figure = make_subplots(specs=[[{"secondary_y": True}]])
        figure.add_trace(
            go.Scatter(x=epochs, y=history["train_loss"], mode="lines+markers", name="train loss"),
            secondary_y=False,
        )
        figure.add_trace(
            go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers", name="val loss"),
            secondary_y=False,
        )
        figure.add_trace(
            go.Scatter(
                x=epochs,
                y=history["train_rel_l2"],
                mode="lines+markers",
                name="train rel L2",
            ),
            secondary_y=True,
        )
        figure.add_trace(
            go.Scatter(x=epochs, y=history["val_rel_l2"], mode="lines+markers", name="val rel L2"),
            secondary_y=True,
        )
        figure.update_layout(title="Axial Green Operator Training Metrics", template="plotly_white")
        figure.update_xaxes(title_text="Epoch")
        figure.update_yaxes(title_text="MSE loss", secondary_y=False)
        figure.update_yaxes(title_text="relative L2", secondary_y=True)
        figure.write_html(output_path)

    def save_prediction_sample(
        self,
        target: torch.Tensor,
        prediction: torch.Tensor,
        path: Path | str,
    ) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        target_2d = target.detach().cpu().squeeze().numpy()
        prediction_2d = prediction.detach().cpu().squeeze().numpy()
        error_2d = abs(prediction_2d - target_2d)

        figure = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("Target", "Prediction", "Absolute Error"),
        )
        for col, (title, values) in enumerate(
            (("Target", target_2d), ("Prediction", prediction_2d), ("Absolute Error", error_2d)),
            start=1,
        ):
            del title
            figure.add_trace(
                go.Heatmap(z=values, colorscale="Viridis", showscale=col == 3),
                row=1,
                col=col,
            )
        figure.update_layout(title="Prediction Sample", template="plotly_white")
        figure.write_html(output_path)
