"""Numerical utilities for grids, quadrature, and manufactured data."""

from __future__ import annotations

from typing import Literal, cast

import torch

IntegrationRule = Literal["simpson", "trapezoid"]


def uniform_grid(
    n: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return an evenly spaced grid on [0, 1]."""

    if n < 2:
        msg = f"Grid size must be at least 2, got {n}"
        raise ValueError(msg)
    return torch.linspace(0.0, 1.0, n, dtype=dtype, device=device)


def quadrature_weights(
    n: int,
    dtype: torch.dtype,
    device: torch.device | str,
    rule: IntegrationRule = "simpson",
) -> torch.Tensor:
    """Return 1D quadrature weights for a uniform [0, 1] grid."""

    if rule == "simpson":
        if n < 3 or n % 2 == 0:
            msg = f"Simpson rule requires an odd grid size >= 3, got {n}"
            raise ValueError(msg)
        weights = torch.ones(n, dtype=dtype, device=device)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        return weights / (3.0 * (n - 1))
    if rule == "trapezoid":
        if n < 2:
            msg = f"Trapezoid rule requires grid size >= 2, got {n}"
            raise ValueError(msg)
        weights = torch.ones(n, dtype=dtype, device=device)
        weights[0] = 0.5
        weights[-1] = 0.5
        return weights / (n - 1)
    msg = f"Unsupported integration rule: {rule}"
    raise ValueError(msg)


def _move_dim_to_last(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    normalized_dim = dim if dim >= 0 else tensor.ndim + dim
    return torch.movedim(tensor, normalized_dim, -1)


def simpson(y: torch.Tensor, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Integrate uniformly sampled values with Simpson's rule."""

    moved = _move_dim_to_last(y, dim)
    n = moved.shape[-1]
    if x.shape[0] != n:
        msg = f"x length {x.shape[0]} does not match integration axis length {n}"
        raise ValueError(msg)
    weights = quadrature_weights(n, dtype=y.dtype, device=y.device, rule="simpson")
    scale = x[-1].to(dtype=y.dtype, device=y.device) - x[0].to(dtype=y.dtype, device=y.device)
    weights = weights * scale
    return torch.sum(moved * weights, dim=-1)


def trapezoid(y: torch.Tensor, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Integrate uniformly sampled values with the trapezoid rule."""

    moved = _move_dim_to_last(y, dim)
    n = moved.shape[-1]
    if x.shape[0] != n:
        msg = f"x length {x.shape[0]} does not match integration axis length {n}"
        raise ValueError(msg)
    weights = quadrature_weights(n, dtype=y.dtype, device=y.device, rule="trapezoid")
    scale = x[-1].to(dtype=y.dtype, device=y.device) - x[0].to(dtype=y.dtype, device=y.device)
    weights = weights * scale
    return torch.sum(moved * weights, dim=-1)


def integrate(
    y: torch.Tensor,
    x: torch.Tensor,
    dim: int = -1,
    rule: IntegrationRule = "simpson",
) -> torch.Tensor:
    """Dispatch to the selected 1D quadrature rule."""

    if rule == "simpson":
        return simpson(y, x, dim=dim)
    if rule == "trapezoid":
        return trapezoid(y, x, dim=dim)
    msg = f"Unsupported integration rule: {rule}"
    raise ValueError(msg)


def relative_l2(
    pred: torch.Tensor,
    target: torch.Tensor,
    x: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute a relative L2 error, optionally weighted by tensor grids later."""

    del x, y
    numerator = torch.linalg.vector_norm(pred - target)
    denominator = torch.linalg.vector_norm(target).clamp_min(eps)
    return cast(torch.Tensor, numerator / denominator)


def dirichlet_output_envelope_2d(x_grid: torch.Tensor, y_grid: torch.Tensor) -> torch.Tensor:
    """Return x(1-x)y(1-y) on a tensor-product grid."""

    x_mesh, y_mesh = torch.meshgrid(x_grid, y_grid, indexing="ij")
    return x_mesh * (1.0 - x_mesh) * y_mesh * (1.0 - y_mesh)


def first_derivative_x(field: torch.Tensor, spacing: float) -> torch.Tensor:
    """Finite-difference x derivative for tensors ending in [Nx, Ny]."""

    derivative = torch.zeros_like(field)
    derivative[..., 1:-1, :] = (field[..., 2:, :] - field[..., :-2, :]) / (2.0 * spacing)
    derivative[..., 0, :] = (field[..., 1, :] - field[..., 0, :]) / spacing
    derivative[..., -1, :] = (field[..., -1, :] - field[..., -2, :]) / spacing
    return derivative


def first_derivative_y(field: torch.Tensor, spacing: float) -> torch.Tensor:
    """Finite-difference y derivative for tensors ending in [Nx, Ny]."""

    derivative = torch.zeros_like(field)
    derivative[..., :, 1:-1] = (field[..., :, 2:] - field[..., :, :-2]) / (2.0 * spacing)
    derivative[..., :, 0] = (field[..., :, 1] - field[..., :, 0]) / spacing
    derivative[..., :, -1] = (field[..., :, -1] - field[..., :, -2]) / spacing
    return derivative


def conservative_diffusion_operator(
    u: torch.Tensor,
    a: torch.Tensor,
    bx: torch.Tensor,
    by: torch.Tensor,
    c: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    """Compute -div(a grad u) + bx*u_x + by*u_y + c*u with a conservative stencil."""

    div_x = torch.zeros_like(u)
    div_y = torch.zeros_like(u)

    flux_x = 0.5 * (a[..., 1:, :] + a[..., :-1, :]) * (u[..., 1:, :] - u[..., :-1, :]) / spacing
    flux_y = 0.5 * (a[..., :, 1:] + a[..., :, :-1]) * (u[..., :, 1:] - u[..., :, :-1]) / spacing

    div_x[..., 1:-1, :] = (flux_x[..., 1:, :] - flux_x[..., :-1, :]) / spacing
    div_x[..., 0, :] = flux_x[..., 0, :] / spacing
    div_x[..., -1, :] = -flux_x[..., -1, :] / spacing

    div_y[..., :, 1:-1] = (flux_y[..., :, 1:] - flux_y[..., :, :-1]) / spacing
    div_y[..., :, 0] = flux_y[..., :, 0] / spacing
    div_y[..., :, -1] = -flux_y[..., :, -1] / spacing

    ux = first_derivative_x(u, spacing)
    uy = first_derivative_y(u, spacing)
    return -(div_x + div_y) + bx * ux + by * uy + c * u
