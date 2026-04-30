from __future__ import annotations

import torch

from axial_green_operator.greens import (
    DirichletGreen1D,
    GreenEnvelope1D,
    StructuredPairFeatures,
    pair_grid_1d,
)


def test_dirichlet_green_boundary_and_symmetry() -> None:
    grid = torch.linspace(0.0, 1.0, 9, dtype=torch.float64)
    s_values, t_values = pair_grid_1d(grid)
    green = DirichletGreen1D()(s_values, t_values)

    assert torch.allclose(green[0, :], torch.zeros_like(green[0, :]))
    assert torch.allclose(green[-1, :], torch.zeros_like(green[-1, :]))
    assert torch.allclose(green[:, 0], torch.zeros_like(green[:, 0]))
    assert torch.allclose(green[:, -1], torch.zeros_like(green[:, -1]))
    assert torch.allclose(green, green.T)


def test_envelope_boundary_zero() -> None:
    grid = torch.linspace(0.0, 1.0, 9, dtype=torch.float64)
    s_values, t_values = pair_grid_1d(grid)
    envelope = GreenEnvelope1D()(s_values, t_values)

    assert torch.allclose(envelope[0, :], torch.zeros_like(envelope[0, :]))
    assert torch.allclose(envelope[-1, :], torch.zeros_like(envelope[-1, :]))
    assert torch.allclose(envelope[:, 0], torch.zeros_like(envelope[:, 0]))
    assert torch.allclose(envelope[:, -1], torch.zeros_like(envelope[:, -1]))


def test_structured_pair_features_shape() -> None:
    grid = torch.linspace(0.0, 1.0, 7, dtype=torch.float64)
    s_values, t_values = pair_grid_1d(grid)
    features = StructuredPairFeatures()(s_values, t_values)

    assert features.shape == (7, 7, 8)
