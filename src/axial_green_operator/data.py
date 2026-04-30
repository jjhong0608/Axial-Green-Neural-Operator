"""Manufactured Poisson-style dataset for first experiments."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
from torch.utils.data import Dataset

from axial_green_operator.config import DatasetConfig
from axial_green_operator.numerics import (
    conservative_diffusion_operator,
    dirichlet_output_envelope_2d,
    uniform_grid,
)

CoeffDict = dict[str, torch.Tensor]
Sample = dict[str, torch.Tensor | CoeffDict]
Batch = tuple[torch.Tensor, torch.Tensor, CoeffDict]


class ManufacturedPoissonDataset(Dataset[Sample]):
    """Synthetic PDE dataset on [0, 1]^2 with homogeneous Dirichlet targets."""

    def __init__(self, config: DatasetConfig, sample_count: int, seed_offset: int = 0) -> None:
        super().__init__()
        if config.grid_size % 2 == 0:
            msg = "ManufacturedPoissonDataset requires an odd grid_size for Simpson integration."
            raise ValueError(msg)
        self.config = config
        self.sample_count = sample_count
        self.grid = uniform_grid(config.grid_size, dtype=config.dtype, device="cpu")
        self.x_mesh, self.y_mesh = torch.meshgrid(self.grid, self.grid, indexing="ij")
        self.spacing = 1.0 / float(config.grid_size - 1)
        generator = torch.Generator(device="cpu").manual_seed(config.seed + seed_offset)
        self.samples = [self._make_sample(generator) for _ in range(sample_count)]

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]

    def _make_sample(self, generator: torch.Generator) -> Sample:
        coeffs = self._make_coefficients(generator)
        target = self._make_solution(generator)
        forcing = conservative_diffusion_operator(
            u=target,
            a=coeffs["a"],
            bx=coeffs["bx"],
            by=coeffs["by"],
            c=coeffs["c"],
            spacing=self.spacing,
        )
        inputs = torch.stack(
            [
                forcing,
                coeffs["a"],
                coeffs["ax"],
                coeffs["ay"],
                coeffs["bx"],
                coeffs["by"],
                coeffs["c"],
                self.x_mesh,
                self.y_mesh,
            ],
            dim=0,
        )
        return {
            "input": inputs,
            "target": target.unsqueeze(0),
            "coeffs": coeffs,
        }

    def _make_coefficients(self, generator: torch.Generator) -> CoeffDict:
        alpha = float(self.config.coefficient_amplitude)
        phase_x = self._random_phase(generator)
        phase_y = self._random_phase(generator)

        if self.config.coefficient_mode == "smooth_sine":
            value, dx_value, dy_value = self._sine_coefficient(alpha, phase_x, phase_y)
        elif self.config.coefficient_mode == "random_fourier":
            value, dx_value, dy_value = self._random_fourier_coefficient(
                alpha,
                phase_x,
                phase_y,
                generator,
            )
        else:
            msg = f"Unsupported coefficient_mode: {self.config.coefficient_mode}"
            raise ValueError(msg)

        zeros = torch.zeros_like(value)
        return {
            "a": value,
            "ax": dx_value,
            "ay": dy_value,
            "bx": zeros.clone(),
            "by": zeros.clone(),
            "c": zeros.clone(),
        }

    def _sine_coefficient(
        self,
        alpha: float,
        phase_x: torch.Tensor,
        phase_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        two_pi = 2.0 * math.pi
        x_arg = two_pi * self.x_mesh + phase_x
        y_arg = two_pi * self.y_mesh + phase_y
        value = 1.0 + alpha * torch.sin(x_arg) * torch.sin(y_arg)
        dx_value = alpha * two_pi * torch.cos(x_arg) * torch.sin(y_arg)
        dy_value = alpha * two_pi * torch.sin(x_arg) * torch.cos(y_arg)
        return value, dx_value, dy_value

    def _random_fourier_coefficient(
        self,
        alpha: float,
        phase_x: torch.Tensor,
        phase_y: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        second_phase_x = self._random_phase(generator)
        second_phase_y = self._random_phase(generator)
        two_pi = 2.0 * math.pi

        x1 = two_pi * self.x_mesh + phase_x
        y1 = two_pi * self.y_mesh + phase_y
        x2 = 4.0 * math.pi * self.x_mesh + second_phase_x
        y2 = 6.0 * math.pi * self.y_mesh + second_phase_y

        first = 0.6 * torch.sin(x1) * torch.sin(y1)
        second = 0.4 * torch.sin(x2) * torch.sin(y2)
        value = 1.0 + alpha * (first + second)

        dx_value = alpha * (
            0.6 * two_pi * torch.cos(x1) * torch.sin(y1)
            + 0.4 * 4.0 * math.pi * torch.cos(x2) * torch.sin(y2)
        )
        dy_value = alpha * (
            0.6 * two_pi * torch.sin(x1) * torch.cos(y1)
            + 0.4 * 6.0 * math.pi * torch.sin(x2) * torch.cos(y2)
        )
        return value.clamp_min(0.1), dx_value, dy_value

    def _make_solution(self, generator: torch.Generator) -> torch.Tensor:
        envelope = dirichlet_output_envelope_2d(self.grid, self.grid)
        phase_x = self._random_phase(generator)
        phase_y = self._random_phase(generator)
        kx = int(torch.randint(1, 4, (), generator=generator).item())
        ky = int(torch.randint(1, 4, (), generator=generator).item())

        solution = torch.sin(kx * math.pi * self.x_mesh + phase_x) * torch.sin(
            ky * math.pi * self.y_mesh + phase_y
        )
        if self.config.forcing_mode == "random_fourier":
            phase_x2 = self._random_phase(generator)
            phase_y2 = self._random_phase(generator)
            second_mode = torch.sin((kx + 1) * math.pi * self.x_mesh + phase_x2) * torch.sin(
                (ky + 1) * math.pi * self.y_mesh + phase_y2
            )
            solution = solution + 0.5 * second_mode
        elif self.config.forcing_mode != "manufactured_solution":
            msg = f"Unsupported forcing_mode: {self.config.forcing_mode}"
            raise ValueError(msg)

        return envelope * solution

    def _random_phase(self, generator: torch.Generator) -> torch.Tensor:
        return 2.0 * math.pi * torch.rand((), generator=generator, dtype=self.config.dtype)


def collate_manufactured_samples(samples: Sequence[Sample]) -> Batch:
    """Batch manufactured samples into tensors and a coefficient dictionary."""

    inputs = torch.stack([cast(torch.Tensor, sample["input"]) for sample in samples], dim=0)
    targets = torch.stack([cast(torch.Tensor, sample["target"]) for sample in samples], dim=0)
    first_coeffs = cast(CoeffDict, samples[0]["coeffs"])
    coeffs = {
        name: torch.stack([cast(CoeffDict, sample["coeffs"])[name] for sample in samples], dim=0)
        for name in first_coeffs
    }
    return inputs, targets, coeffs


def move_batch_to(batch: Batch, device: torch.device | str, dtype: torch.dtype) -> Batch:
    """Move a collated batch to the selected device and dtype."""

    inputs, targets, coeffs = batch
    moved_coeffs = {name: tensor.to(device=device, dtype=dtype) for name, tensor in coeffs.items()}
    return (
        inputs.to(device=device, dtype=dtype),
        targets.to(device=device, dtype=dtype),
        moved_coeffs,
    )


def sample_to_tensors(sample: Sample) -> tuple[torch.Tensor, torch.Tensor, CoeffDict]:
    """Convert a dataset item into unbatched tensors."""

    return (
        cast(torch.Tensor, sample["input"]),
        cast(torch.Tensor, sample["target"]),
        cast(CoeffDict, sample["coeffs"]),
    )
