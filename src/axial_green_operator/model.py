"""Axial Green-wrapped neural operator layers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
from torch import nn

from axial_green_operator.activations import make_activation
from axial_green_operator.config import ActivationName, KernelConfig, ModelConfig
from axial_green_operator.greens import (
    DirichletGreen1D,
    GreenEnvelope1D,
    IntegratedDirichletGreen1D,
    StructuredPairFeatures,
    pair_grid_1d,
)
from axial_green_operator.numerics import (
    dirichlet_output_envelope_2d,
    quadrature_weights,
    uniform_grid,
)


class MLP(nn.Module):
    """Configurable fully connected network."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        depth: int,
        activation: ActivationName,
        dropout: float = 0.0,
        bias: bool = True,
        activate_last: bool = False,
    ) -> None:
        super().__init__()
        if depth < 1:
            msg = f"MLP depth must be at least 1, got {depth}"
            raise ValueError(msg)

        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(depth - 1):
            layers.append(nn.Linear(current_dim, hidden_dim, bias=bias))
            layers.append(make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim, bias=bias))
        if activate_last:
            layers.append(make_activation(activation))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(inputs))


class LineDeepONetResidualKernel(nn.Module):
    """Generate residual 1D pair kernels independently along grid lines.

    X direction output shape: [B, Ny, Nx, Nx].
    Y direction output shape: [B, Nx, Ny, Ny].
    """

    def __init__(
        self,
        grid_size: int,
        hidden_dim: int,
        activation: ActivationName,
        dropout: float,
        use_bias: bool,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        branch_depth = 2
        trunk_depth = 3
        self.branch_a = MLP(
            grid_size, hidden_dim, hidden_dim, branch_depth, activation, dropout, use_bias
        )
        self.branch_d = MLP(
            grid_size, hidden_dim, hidden_dim, branch_depth, activation, dropout, use_bias
        )
        self.branch_b = MLP(
            grid_size, hidden_dim, hidden_dim, branch_depth, activation, dropout, use_bias
        )
        self.branch_c = MLP(
            grid_size, hidden_dim, hidden_dim, branch_depth, activation, dropout, use_bias
        )
        self.fuse = nn.Linear(4 * hidden_dim, hidden_dim, bias=use_bias)
        self.fuse_activation = make_activation(activation)
        self.trunk = MLP(8, hidden_dim, hidden_dim, trunk_depth, activation, dropout, use_bias)
        self.pair_features = StructuredPairFeatures()

    def forward(self, coeffs: Mapping[str, torch.Tensor], direction: str) -> torch.Tensor:
        if direction == "x":
            traces = (
                coeffs["a"].permute(0, 2, 1),
                coeffs["ax"].permute(0, 2, 1),
                coeffs["bx"].permute(0, 2, 1),
                coeffs["c"].permute(0, 2, 1),
            )
            pair_count = coeffs["a"].shape[1]
        elif direction == "y":
            traces = (coeffs["a"], coeffs["ay"], coeffs["by"], coeffs["c"])
            pair_count = coeffs["a"].shape[2]
        else:
            msg = f"Unsupported residual kernel direction: {direction}"
            raise ValueError(msg)

        context = self._branch_context(traces)
        trunk = self._trunk_features(pair_count, dtype=context.dtype, device=context.device)
        return cast(
            torch.Tensor,
            torch.einsum("blh,ijh->blij", context, trunk) / float(self.hidden_dim) ** 0.5,
        )

    def _branch_context(self, traces: tuple[torch.Tensor, ...]) -> torch.Tensor:
        encoded = []
        for trace, branch in zip(
            traces,
            (self.branch_a, self.branch_d, self.branch_b, self.branch_c),
            strict=True,
        ):
            batch, line_count, grid_size = trace.shape
            if grid_size != self.grid_size:
                msg = f"Trace grid size {grid_size} does not match model grid size {self.grid_size}"
                raise ValueError(msg)
            flat = trace.reshape(batch * line_count, grid_size)
            encoded.append(branch(flat).reshape(batch, line_count, self.hidden_dim))
        fused = self.fuse(torch.cat(encoded, dim=-1))
        return cast(torch.Tensor, self.fuse_activation(fused))

    def _trunk_features(
        self,
        pair_count: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        grid = uniform_grid(pair_count, dtype=dtype, device=device)
        s_values, t_values = pair_grid_1d(grid)
        features = self.pair_features(s_values, t_values)
        flat = features.reshape(pair_count * pair_count, features.shape[-1])
        return cast(
            torch.Tensor,
            self.trunk(flat).reshape(pair_count, pair_count, self.hidden_dim),
        )


class AxialGreenKernel1D(nn.Module):
    """Analytic Green wrapping plus learned residual 1D kernels."""

    def __init__(
        self,
        grid_size: int,
        kernel_config: KernelConfig,
        hidden_dim: int,
        activation: ActivationName,
        dropout: float,
        use_bias: bool,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if kernel_config.residual_type != "line_deeponet":
            msg = "Only residual_type='line_deeponet' is implemented in the first version."
            raise NotImplementedError(msg)
        self.grid_size = grid_size
        self.kernel_config = kernel_config
        self.eps = eps
        self.residual = LineDeepONetResidualKernel(
            grid_size=grid_size,
            hidden_dim=hidden_dim,
            activation=activation,
            dropout=dropout,
            use_bias=use_bias,
        )
        self.g0 = DirichletGreen1D()
        self.i0 = IntegratedDirichletGreen1D()
        self.envelope = GreenEnvelope1D()

    def x_kernel(self, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return Gx with shape [B, Ny, Nx, Nx]."""

        a = coeffs["a"].permute(0, 2, 1)
        ax = coeffs["ax"].permute(0, 2, 1)
        bx = coeffs["bx"].permute(0, 2, 1)
        residual = self.residual(coeffs, direction="x")
        return self._wrap(a=a, derivative=ax, drift=bx, residual=residual)

    def y_kernel(self, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return Gy with shape [B, Nx, Ny, Ny]."""

        a = coeffs["a"]
        ay = coeffs["ay"]
        by = coeffs["by"]
        residual = self.residual(coeffs, direction="y")
        return self._wrap(a=a, derivative=ay, drift=by, residual=residual)

    def _wrap(
        self,
        a: torch.Tensor,
        derivative: torch.Tensor,
        drift: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        line_count = residual.shape[-1]
        grid = uniform_grid(line_count, dtype=residual.dtype, device=residual.device)
        s_values, t_values = pair_grid_1d(grid)
        envelope = self.envelope(s_values, t_values).unsqueeze(0).unsqueeze(0)

        if not self.kernel_config.use_analytic_wrap:
            return envelope * residual

        g0 = self.g0(s_values, t_values).unsqueeze(0).unsqueeze(0)
        i0 = self.i0(s_values, t_values).unsqueeze(0).unsqueeze(0)
        safe_a = a + self.eps
        analytic_a = (1.0 / safe_a).unsqueeze(-1)
        analytic_b = ((derivative + drift) / safe_a.square()).unsqueeze(-1)
        return analytic_a * g0 + analytic_b * i0 + envelope * residual


class AxialGreenKernelLayer2D(nn.Module):
    """Apply separate x-line and y-line Green-wrapped 1D integral operators."""

    def __init__(
        self,
        grid_size: int,
        kernel_config: KernelConfig,
        hidden_dim: int,
        activation: ActivationName,
        dropout: float,
        use_bias: bool,
    ) -> None:
        super().__init__()
        self.kernel_config = kernel_config
        self.kernel = AxialGreenKernel1D(
            grid_size=grid_size,
            kernel_config=kernel_config,
            hidden_dim=hidden_dim,
            activation=activation,
            dropout=dropout,
            use_bias=use_bias,
        )
        self.lambda_x = nn.Parameter(
            torch.tensor(float(kernel_config.lambda_x)),
            requires_grad=kernel_config.learnable_lambdas,
        )
        self.lambda_y = nn.Parameter(
            torch.tensor(float(kernel_config.lambda_y)),
            requires_grad=kernel_config.learnable_lambdas,
        )

    def compute_x_kernel(self, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.kernel.x_kernel(coeffs)

    def compute_y_kernel(self, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.kernel.y_kernel(coeffs)

    def forward(self, v: torch.Tensor, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._validate_inputs(v, coeffs)
        batch, channels, nx, ny = v.shape
        del batch, channels
        output = torch.zeros_like(v)

        if self.kernel_config.use_x_kernel:
            gx = self.compute_x_kernel(coeffs)
            wx = quadrature_weights(
                nx,
                dtype=v.dtype,
                device=v.device,
                rule=self.kernel_config.integration_rule,
            )
            kx_v = torch.einsum("bjip,bcpj,p->bcij", gx, v, wx)
            output = output + self.lambda_x.to(dtype=v.dtype, device=v.device) * kx_v

        if self.kernel_config.use_y_kernel:
            gy = self.compute_y_kernel(coeffs)
            wy = quadrature_weights(
                ny,
                dtype=v.dtype,
                device=v.device,
                rule=self.kernel_config.integration_rule,
            )
            ky_v = torch.einsum("bijp,bcip,p->bcij", gy, v, wy)
            output = output + self.lambda_y.to(dtype=v.dtype, device=v.device) * ky_v

        return output

    @staticmethod
    def _validate_inputs(v: torch.Tensor, coeffs: Mapping[str, torch.Tensor]) -> None:
        if v.ndim != 4:
            msg = f"Expected v with shape [B, C, Nx, Ny], got {tuple(v.shape)}"
            raise ValueError(msg)
        required = {"a", "ax", "ay", "bx", "by", "c"}
        missing = required - set(coeffs)
        if missing:
            msg = f"Missing coefficient tensors: {', '.join(sorted(missing))}"
            raise ValueError(msg)
        batch, _, nx, ny = v.shape
        for name in required:
            tensor = coeffs[name]
            if tensor.shape != (batch, nx, ny):
                msg = (
                    f"Coefficient {name!r} must have shape {(batch, nx, ny)}, "
                    f"got {tuple(tensor.shape)}"
                )
                raise ValueError(msg)


class AxialGreenBlock(nn.Module):
    """Residual block v_{l+1}=v_l+sigma(Wv_l+Kxv_l+Kyv_l)."""

    def __init__(self, grid_size: int, model_config: ModelConfig) -> None:
        super().__init__()
        self.pointwise = nn.Conv2d(
            model_config.width,
            model_config.width,
            kernel_size=1,
            bias=model_config.use_bias,
        )
        self.kernel_layer = AxialGreenKernelLayer2D(
            grid_size=grid_size,
            kernel_config=model_config.kernel,
            hidden_dim=model_config.hidden_dim,
            activation=model_config.activation,
            dropout=model_config.dropout,
            use_bias=model_config.use_bias,
        )
        self.activation = make_activation(model_config.activation)

    def forward(self, v: torch.Tensor, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        update = self.pointwise(v) + self.kernel_layer(v, coeffs)
        return cast(torch.Tensor, v + self.activation(update))


class AxialGreenOperator(nn.Module):
    """Full neural operator with internal axis-wise Green-wrapped layers."""

    def __init__(self, model_config: ModelConfig, grid_size: int) -> None:
        super().__init__()
        self.model_config = model_config
        self.grid_size = grid_size
        self.input_projection = nn.Conv2d(
            model_config.in_channels,
            model_config.width,
            kernel_size=1,
            bias=model_config.use_bias,
        )
        self.blocks = nn.ModuleList(
            AxialGreenBlock(grid_size=grid_size, model_config=model_config)
            for _ in range(model_config.depth)
        )
        self.output_projection = nn.Conv2d(
            model_config.width,
            model_config.out_channels,
            kernel_size=1,
            bias=model_config.use_bias,
        )
        self.to(dtype=model_config.dtype)

    def forward(self, inputs: torch.Tensor, coeffs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if inputs.ndim != 4:
            msg = f"Expected inputs with shape [B, Cin, Nx, Ny], got {tuple(inputs.shape)}"
            raise ValueError(msg)
        features = self.input_projection(inputs)
        for block in self.blocks:
            features = block(features, coeffs)
        output = self.output_projection(features)

        if self.model_config.use_output_envelope:
            nx, ny = inputs.shape[-2:]
            x_grid = uniform_grid(nx, dtype=output.dtype, device=output.device)
            y_grid = uniform_grid(ny, dtype=output.dtype, device=output.device)
            envelope = dirichlet_output_envelope_2d(x_grid, y_grid)
            output = output * envelope.unsqueeze(0).unsqueeze(0)

        return cast(torch.Tensor, output)


def move_coeffs_to(
    coeffs: Mapping[str, torch.Tensor],
    device: torch.device | str,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Move coefficient tensors to a target device and dtype."""

    return {name: value.to(device=device, dtype=dtype) for name, value in coeffs.items()}
