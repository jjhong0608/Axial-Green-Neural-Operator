from __future__ import annotations

import torch

from axial_green_operator.config import ModelConfig
from axial_green_operator.model import AxialGreenOperator


def _coeffs(batch: int, grid_size: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    a = torch.ones(batch, grid_size, grid_size, dtype=dtype)
    zeros = torch.zeros_like(a)
    return {
        "a": a,
        "ax": zeros.clone(),
        "ay": zeros.clone(),
        "bx": zeros.clone(),
        "by": zeros.clone(),
        "c": zeros.clone(),
    }


def test_model_shape_and_dirichlet_output() -> None:
    batch = 2
    grid_size = 9
    dtype = torch.float64
    config = ModelConfig(width=8, depth=1, hidden_dim=8, dtype=dtype)
    model = AxialGreenOperator(model_config=config, grid_size=grid_size)
    inputs = torch.randn(batch, 9, grid_size, grid_size, dtype=dtype)
    coeffs = _coeffs(batch, grid_size, dtype)

    output = model(inputs, coeffs)

    assert output.shape == (batch, 1, grid_size, grid_size)
    assert torch.allclose(output[:, :, 0, :], torch.zeros_like(output[:, :, 0, :]), atol=1e-12)
    assert torch.allclose(output[:, :, -1, :], torch.zeros_like(output[:, :, -1, :]), atol=1e-12)
    assert torch.allclose(output[:, :, :, 0], torch.zeros_like(output[:, :, :, 0]), atol=1e-12)
    assert torch.allclose(output[:, :, :, -1], torch.zeros_like(output[:, :, :, -1]), atol=1e-12)
