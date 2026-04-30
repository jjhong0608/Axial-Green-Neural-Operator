# Axial Green-Wrapped Neural Operator

This repository contains a first working research implementation of an
**Axial Green-Wrapped Neural Operator**. The model is a neural-operator-style
architecture whose nonlocal layers propagate information with axis-wise
one-dimensional Green-structured integral kernels.

The implementation is intentionally not GreenNet or CouplingNet. It also does
not learn, construct, or store a full two-dimensional Green function.

## Mathematical Model

Each residual block updates a latent field with

```text
v_{l+1} = v_l + sigma(W_l v_l + lambda_x K^x_{theta,l} v_l + lambda_y K^y_{theta,l} v_l).
```

The nonlocal operators are one-dimensional axial integrals:

```text
(K^x_theta v)(x,y) = integral_0^1 G^x_theta(x,xi;y) v(xi,y) dxi
(K^y_theta v)(x,y) = integral_0^1 G^y_theta(y,eta;x) v(x,eta) deta
```

The Green-wrapped kernels use the parametrix-inspired form

```text
G = A * G0 + B * I0 + E * R_theta,
```

where `G0` is the 1D Dirichlet Green template, `I0` is an integrated
Dirichlet template, `E=s(1-s)t(1-t)` is the pair envelope, and `R_theta` is a
learned line-wise residual kernel.

The two kernel tensors have only axial shapes:

```text
Gx: [B, Ny, Nx, Nx]
Gy: [B, Nx, Ny, Ny]
```

No full `[B, Nx, Ny, Nx, Ny]` Green kernel is created.

## Repository Structure

```text
configs/default.json              default smoke-test configuration
cli/train.py                      training CLI
src/axial_green_operator/         package source
test/                             pytest suite
checkpoints/                      training outputs
```

Important package modules:

```text
config.py          dataclass configs and JSON loader
greens.py          1D Green templates and pair features
numerics.py        grids, quadrature, relative L2, finite differences
model.py           axial Green kernels, blocks, and full operator
data.py            manufactured Poisson-style dataset
trainer.py         training loop and artifact saving
runner.py          experiment orchestration
visualizer.py      Plotly HTML artifacts
io.py              safetensors checkpoint helpers
```

## Setup

Use the project-local `.venv` if one exists. Otherwise the intended local
environment for this workspace is:

```bash
/Users/jjhong0608/.local/share/mamba/envs/sciml/bin/python
```

Install the package in editable mode:

```bash
python -m pip install -e .[dev]
```

## Training

Run the default CPU smoke configuration:

```bash
PYTHONPATH=src python cli/train.py --config configs/default.json --work-dir checkpoints/run
```

Generated artifacts include:

```text
checkpoints/run/config_used.json
checkpoints/run/training.log
checkpoints/run/model.safetensors
checkpoints/run/metrics.json
checkpoints/run/loss_curve.html
checkpoints/run/prediction_sample.html
```

If safetensors saving fails for an environment-specific reason, checkpointing
falls back to a `.pt` file with an explicit warning.

## Validation

Run:

```bash
PYTHONPATH=src pytest test
ruff check src test cli
ruff format src test cli
mypy src
PYTHONPATH=src python cli/train.py --config configs/default.json --work-dir checkpoints/smoke
```

## Configuration

The default configuration is nested JSON in `configs/default.json`.

Key defaults:

```text
grid_size: 17
input channels: f, a, ax, ay, bx, by, c, x, y
model width: 24
depth: 2
residual kernel: line_deeponet
integration rule: simpson
device: cpu
dtype: float64
```

The output envelope can be enabled with `model.use_output_envelope=true` to
enforce homogeneous Dirichlet boundary values.

If `model.kernel.use_analytic_wrap=false`, the kernel path uses `E * R_theta`
so the learned residual branch still respects the pair boundary envelope.

## Known Limitations

- The axial factorization introduces an axis-aligned inductive bias.
- The method is not an exact full 2D Green representation.
- Large grids are more expensive than Fourier-style global convolutions.
- The first implementation uses manufactured synthetic data only.
- The initial residual kernel implementation supports `line_deeponet`.
