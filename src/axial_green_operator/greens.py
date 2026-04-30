"""One-dimensional Green templates and pair features."""

from __future__ import annotations

from typing import cast

import torch


def _pair_inputs(
    s: torch.Tensor,
    t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if t is None:
        if s.shape[-1] != 2:
            msg = "Pair-grid input must have final dimension 2."
            raise ValueError(msg)
        return s[..., 0], s[..., 1]
    return s, t


class DirichletGreen1D:
    """Dirichlet Green template G0(s,t) on [0, 1]."""

    def __call__(self, s: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        s_values, t_values = _pair_inputs(s, t)
        left = s_values * (1.0 - t_values)
        right = t_values * (1.0 - s_values)
        return torch.where(s_values < t_values, left, right)


class IntegratedDirichletGreen1D:
    """Integrated Dirichlet Green template I0(s,t)."""

    def __call__(self, s: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        s_values, t_values = _pair_inputs(s, t)
        left = 0.5 * s_values.square() * (1.0 - t_values)
        right = 0.5 * t_values * (2.0 * s_values - s_values.square() - t_values)
        return torch.where(s_values < t_values, left, right)


class GreenEnvelope1D:
    """Boundary envelope E(s,t)=s(1-s)t(1-t)."""

    def __call__(self, s: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        s_values, t_values = _pair_inputs(s, t)
        return s_values * (1.0 - s_values) * t_values * (1.0 - t_values)


class StructuredPairFeatures:
    """Structured features for a pair of 1D coordinates."""

    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps

    def __call__(self, s: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        s_values, t_values = _pair_inputs(s, t)
        difference = s_values - t_values
        return torch.stack(
            [
                s_values,
                t_values,
                s_values * t_values,
                s_values.square(),
                t_values.square(),
                difference,
                difference.square(),
                torch.sqrt(difference.square() + self.eps),
            ],
            dim=-1,
        )


def pair_grid_1d(grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build pair coordinates with shape [N, N]."""

    return cast(tuple[torch.Tensor, torch.Tensor], torch.meshgrid(grid, grid, indexing="ij"))
