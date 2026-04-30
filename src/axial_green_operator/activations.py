"""Activation helpers."""

from __future__ import annotations

import torch
from torch import nn

from axial_green_operator.config import ActivationName


class RationalActivation(nn.Module):
    """Small stable rational activation compatible with autograd."""

    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        denominator = 1.0 + torch.abs(self.beta * inputs)
        return self.alpha * inputs / denominator


def make_activation(name: ActivationName) -> nn.Module:
    """Build an activation module from a config name."""

    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "rational":
        return RationalActivation()
    msg = f"Unsupported activation: {name}"
    raise ValueError(msg)
