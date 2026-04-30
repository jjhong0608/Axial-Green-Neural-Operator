from __future__ import annotations

import torch

from axial_green_operator.config import KernelConfig
from axial_green_operator.model import AxialGreenKernelLayer2D


def _coeffs(batch: int, grid_size: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    grid = torch.linspace(0.0, 1.0, grid_size, dtype=dtype)
    x_mesh, y_mesh = torch.meshgrid(grid, grid, indexing="ij")
    a = 1.0 + 0.1 * torch.sin(2.0 * torch.pi * x_mesh) * torch.sin(2.0 * torch.pi * y_mesh)
    zeros = torch.zeros_like(a)
    coeffs = {
        "a": a,
        "ax": zeros,
        "ay": zeros,
        "bx": zeros,
        "by": zeros,
        "c": zeros,
    }
    return {name: tensor.unsqueeze(0).repeat(batch, 1, 1) for name, tensor in coeffs.items()}


def test_axial_kernel_shapes() -> None:
    batch = 2
    grid_size = 9
    dtype = torch.float64
    layer = AxialGreenKernelLayer2D(
        grid_size=grid_size,
        kernel_config=KernelConfig(),
        hidden_dim=8,
        activation="gelu",
        dropout=0.0,
        use_bias=True,
    ).to(dtype=dtype)
    coeffs = _coeffs(batch, grid_size, dtype)

    gx = layer.compute_x_kernel(coeffs)
    gy = layer.compute_y_kernel(coeffs)

    assert gx.shape == (batch, grid_size, grid_size, grid_size)
    assert gy.shape == (batch, grid_size, grid_size, grid_size)
    assert gx.ndim == 4
    assert gy.ndim == 4


def test_axial_kernel_layer_output_shape_and_gradients() -> None:
    batch = 2
    channels = 3
    grid_size = 9
    dtype = torch.float64
    layer = AxialGreenKernelLayer2D(
        grid_size=grid_size,
        kernel_config=KernelConfig(),
        hidden_dim=8,
        activation="gelu",
        dropout=0.0,
        use_bias=True,
    ).to(dtype=dtype)
    coeffs = _coeffs(batch, grid_size, dtype)
    v = torch.randn(batch, channels, grid_size, grid_size, dtype=dtype, requires_grad=True)

    output = layer(v, coeffs)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == (batch, channels, grid_size, grid_size)
    assert v.grad is not None
    assert any(
        parameter.grad is not None for parameter in layer.parameters() if parameter.requires_grad
    )
