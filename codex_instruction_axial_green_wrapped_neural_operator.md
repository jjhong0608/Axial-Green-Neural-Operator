# Codex Implementation Instruction: Axial Green-Wrapped Neural Operator

## 0. Context

Implement a new research codebase for an **Axial Green-Wrapped Neural Operator**. This is a new repository and a new research direction. Do **not** implement GreenNet/CouplingNet themselves. The goal is to implement a neural-operator-style architecture whose internal nonlocal layers use **axis-wise one-dimensional Green-wrapped integral kernels**.

The repository should follow the same engineering style as the existing GreenLearning project:

- class-first design;
- dataclass-based configuration;
- `src/`, `cli/`, `configs/`, `checkpoints/`, `test/` project structure;
- Rich logging mirrored to a log file in the work directory;
- Plotly visualizations;
- JSON configuration files;
- safetensors or robust checkpoint saving;
- pytest/ruff/mypy validation;
- README updated after implementation.

Do **not** use git commands. The repository will be created manually by the user.

---

## 1. High-Level Objective

Build a minimal but extensible PyTorch codebase implementing the model

\[
v_{l+1}
=
v_l+
\sigma\left(
W_l v_l
+
\lambda_x K^x_{\theta,l}v_l
+
\lambda_y K^y_{\theta,l}v_l
\right),
\]

where all nonlocal propagation is performed by **one-dimensional axial integral operators**:

\[
(K^x_{\theta,l}v_l)(x,y)
=
\int_0^1
G^x_{\theta,l}(x,\xi;y)
v_l(\xi,y)\,d\xi,
\]

\[
(K^y_{\theta,l}v_l)(x,y)
=
\int_0^1
G^y_{\theta,l}(y,\eta;x)
v_l(x,\eta)\,d\eta.
\]

The Green-wrapped kernels should be

\[
G^x_{\theta,l}(x,\xi;y)
=
A^x(x;y)G_0(x,\xi)
+
B^x(x;y)I_0(x,\xi)
+
E(x,\xi)R^x_{\theta,l}(x,\xi;y),
\]

\[
G^y_{\theta,l}(y,\eta;x)
=
A^y(y;x)G_0(y,\eta)
+
B^y(y;x)I_0(y,\eta)
+
E(y,\eta)R^y_{\theta,l}(y,\eta;x).
\]

This is not a full 2D Green kernel. It is an **axis-wise Green-structured integral kernel layer** inside a neural operator.

---

## 2. Non-Goals and Hard Constraints

### Do not implement these

1. Do **not** implement GreenNet/CouplingNet.
2. Do **not** create a full 2D Green kernel tensor with shape like `[B, Nx, Ny, Nx, Ny]` or `[B, C_out, C_in, Nx, Ny, Nx, Ny]`.
3. Do **not** implement a full 2D integral over `Omega x Omega`.
4. Do **not** use git commands, commits, branches, PRs, or any remote operations.
5. Do **not** use matplotlib. Use Plotly for all plots.
6. Do **not** write only scripts. Use class-first design.
7. Do **not** hard-code experiment settings in Python. Use JSON config.

### Required design constraint

All nonlocal kernel applications must be axis-wise 1D integrals:

- x-direction: `[B, Ny, Nx, Nx]` kernel applied along x-lines;
- y-direction: `[B, Nx, Ny, Ny]` kernel applied along y-lines.

---

## 3. Required Repository Structure

Create the following structure:

```text
.
├── README.md
├── pyproject.toml
├── configs/
│   └── default.json
├── cli/
│   └── train.py
├── src/
│   └── axial_green_operator/
│       ├── __init__.py
│       ├── activations.py
│       ├── config.py
│       ├── data.py
│       ├── greens.py
│       ├── io.py
│       ├── logging_mixin.py
│       ├── model.py
│       ├── numerics.py
│       ├── runner.py
│       ├── trainer.py
│       └── visualizer.py
├── test/
│   ├── test_greens.py
│   ├── test_axial_kernel_layer.py
│   ├── test_model_shapes.py
│   └── test_training_smoke.py
└── checkpoints/
```

Use package name `axial_green_operator` unless the existing repository name requires a different package name.

---

## 4. Dependencies and `pyproject.toml`

Create a `pyproject.toml` with at least:

- `torch`
- `numpy`
- `scipy`
- `plotly`
- `rich`
- `safetensors`
- dev dependencies: `pytest`, `ruff`, `mypy`

Use setuptools with `package-dir = {"" = "src"}`.

---

## 5. Logging Requirements

Implement `logging_mixin.py` with a reusable class, for example:

```python
class LoggingMixin:
    def __init__(self, logger_name: str, work_dir: Path | str | None = None) -> None:
        ...
```

Logging must:

1. use `rich.logging.RichHandler` for terminal output;
2. save the same logs to `<work_dir>/training.log` when a work directory is provided;
3. clear duplicate root handlers when appropriate;
4. avoid duplicate handlers if multiple classes initialize logging;
5. use a format similar to:

```python
"%(asctime)s - %(filename)s:%(lineno)d - %(funcName)s - %(levelname)s - %(message)s"
```

This style must be used in `Runner`, `Trainer`, and CLI-related classes.

---

## 6. Configuration System

Implement dataclass configs in `config.py`.

Required configs:

```python
@dataclass
class DatasetConfig:
    grid_size: int = 17
    train_samples: int = 64
    val_samples: int = 16
    test_samples: int = 16
    coefficient_mode: Literal["smooth_sine", "random_fourier"] = "smooth_sine"
    forcing_mode: Literal["manufactured_solution", "random_fourier"] = "manufactured_solution"
    coefficient_amplitude: float = 0.3
    seed: int = 0
    dtype: torch.dtype = torch.float64

@dataclass
class KernelConfig:
    residual_type: Literal["line_deeponet", "local_mlp"] = "line_deeponet"
    use_analytic_wrap: bool = True
    use_x_kernel: bool = True
    use_y_kernel: bool = True
    learnable_lambdas: bool = False
    lambda_x: float = 1.0
    lambda_y: float = 1.0
    integration_rule: Literal["simpson", "trapezoid"] = "simpson"

@dataclass
class ModelConfig:
    in_channels: int = 9
    out_channels: int = 1
    width: int = 32
    depth: int = 3
    hidden_dim: int = 64
    activation: Literal["tanh", "relu", "gelu", "rational"] = "gelu"
    use_bias: bool = True
    dropout: float = 0.0
    use_output_envelope: bool = True
    kernel: KernelConfig = field(default_factory=KernelConfig)
    dtype: torch.dtype = torch.float64

@dataclass
class TrainingConfig:
    learning_rate: float = 1e-3
    epochs: int = 20
    batch_size: int = 4
    device: str = "cpu"
    log_interval: int = 1
    integration_rule: Literal["simpson", "trapezoid"] = "simpson"

@dataclass
class PipelineConfig:
    save_every_epochs: int = 0
    make_plots: bool = True
```

Also implement a top-level config loader that parses JSON into these dataclasses. Handle dtype strings such as `"float64"` and `"float32"`.

---

## 7. Mathematical Components

### 7.1 `greens.py`

Implement:

#### `DirichletGreen1D`

\[
G_0(s,t)=
\begin{cases}
s(1-t), & s<t,\\
t(1-s), & s\ge t.
\end{cases}
\]

Input shape should support pair grids like `[N, N, 2]` or separate `s`, `t` tensors. Output shape `[N, N]`.

#### `IntegratedDirichletGreen1D`

Implement the GreenLearning-style integrated template:

\[
I_0(s,t)=
\begin{cases}
\frac12 s^2(1-t), & s<t,\\
\frac12 t(2s-s^2-t), & s\ge t.
\end{cases}
\]

#### `GreenEnvelope1D`

\[
E(s,t)=s(1-s)t(1-t).
\]

#### `StructuredPairFeatures`

Return features:

\[
s,
\quad t,
\quad st,
\quad s^2,
\quad t^2,
\quad s-t,
\quad (s-t)^2,
\quad \sqrt{(s-t)^2+\epsilon}.
\]

Use `eps=1e-12` by default.

---

## 8. Numerical Utilities

Implement `numerics.py` with:

- `uniform_grid(n: int, dtype, device) -> Tensor`
- `simpson(y, x, dim=-1)`
- `trapezoid(y, x, dim=-1)`
- `integrate(y, x, dim=-1, rule="simpson")`
- `relative_l2(pred, target, x=None, y=None)`
- `dirichlet_output_envelope_2d(x_grid, y_grid)`
- conservative finite-difference helpers for manufactured data:
  - `first_derivative_x`
  - `first_derivative_y`
  - `conservative_diffusion_operator`

Simpson should require odd sample counts. If `rule="simpson"` and a test/smoke run uses fewer than 3 points, either raise a clear error or fall back only when explicitly coded and tested.

---

## 9. Model Implementation

Implement all model classes in `model.py`.

### 9.1 `MLP`

Generic MLP with configurable activation, depth, hidden dim, dropout, bias, and optional last activation.

### 9.2 `RationalActivation`

If not already present in `activations.py`, implement a simple rational activation class or placeholder compatible with autograd. It does not need to be sophisticated for the first version.

### 9.3 `LineDeepONetResidualKernel`

This is the default residual kernel generator.

For x-direction, each fixed y-line uses coefficient traces:

\[
a(\cdot,y),
\quad a_x(\cdot,y),
\quad b_x(\cdot,y),
\quad c(\cdot,y).
\]

For y-direction:

\[
a(x,\cdot),
\quad a_y(x,\cdot),
\quad b_y(x,\cdot),
\quad c(x,\cdot).
\]

Use four branch MLPs, concatenate their outputs, fuse them with a linear layer and activation, and combine with a trunk MLP over `StructuredPairFeatures(s,t)`.

Residual output shape:

- x direction: `[B, Ny, Nx, Nx]`
- y direction: `[B, Nx, Ny, Ny]`

Do not create a full 2D pair kernel.

### 9.4 `AxialGreenKernel1D`

Wrap residual kernels using analytic terms.

For x-direction:

\[
A^x(x;y)=\frac{1}{a(x,y)+\epsilon},
\]

\[
B^x(x;y)=\frac{a_x(x,y)+b_x(x,y)}{(a(x,y)+\epsilon)^2}.
\]

For y-direction:

\[
A^y(y;x)=\frac{1}{a(x,y)+\epsilon},
\]

\[
B^y(y;x)=\frac{a_y(x,y)+b_y(x,y)}{(a(x,y)+\epsilon)^2}.
\]

Then:

\[
G^x=A^xG_0+B^xI_0+ER^x_\theta,
\]

\[
G^y=A^yG_0+B^yI_0+ER^y_\theta.
\]

Broadcast `A` and `B` over the integration-side axis so they depend on the evaluation-side coordinate only.

If `use_analytic_wrap=False`, return only `R_theta` or `E * R_theta`; document the choice in code and README.

### 9.5 `AxialGreenKernelLayer2D`

Input:

```python
v: Tensor          # [B, C, Nx, Ny]
coeffs: dict[str, Tensor]
```

Required coefficient tensors:

```python
a:  [B, Nx, Ny]
ax: [B, Nx, Ny]
ay: [B, Nx, Ny]
bx: [B, Nx, Ny]
by: [B, Nx, Ny]
c:  [B, Nx, Ny]
```

Construct:

```python
Gx: [B, Ny, Nx, Nx]
Gy: [B, Nx, Ny, Ny]
```

Apply:

\[
(K_xv)_{b,c,i,j}=\sum_p G^x_{b,j,i,p}v_{b,c,p,j}w^x_p.
\]

\[
(K_yv)_{b,c,i,j}=\sum_p G^y_{b,i,j,p}v_{b,c,i,p}w^y_p.
\]

Use `torch.einsum`.

Expected implementation pattern:

```python
kx_v = torch.einsum("bjip,bcpj,p->bcij", gx, v, wx)
ky_v = torch.einsum("bijp,bcip,p->bcij", gy, v, wy)
```

where:

- `gx`: `[B, Ny, Nx, Nx]`
- `gy`: `[B, Nx, Ny, Ny]`
- `v`: `[B, C, Nx, Ny]`
- `wx`: `[Nx]`
- `wy`: `[Ny]`

Return `lambda_x * kx_v + lambda_y * ky_v`.

### 9.6 `AxialGreenBlock`

Implement:

\[
v_{l+1}=v_l+\sigma(Wv_l+K_xv_l+K_yv_l).
\]

`W` should be a pointwise `1x1` convolution or linear channel map.

### 9.7 `AxialGreenOperator`

Full model:

1. input lifting `P`: pointwise MLP or `1x1` conv from input channels to width;
2. stack `depth` `AxialGreenBlock`s;
3. output projection `Q` to `out_channels`;
4. optional Dirichlet output envelope:

\[
u_\theta(x,y)=x(1-x)y(1-y)\tilde u_\theta(x,y).
\]

Input tensor should be `[B, Cin, Nx, Ny]`. Output should be `[B, 1, Nx, Ny]`.

---

## 10. Dataset Implementation

Implement `data.py` with class-first design.

### 10.1 `ManufacturedPoissonDataset`

Generate synthetic samples on `[0,1]^2`.

Use grid size `N = DatasetConfig.grid_size` and require odd `N` by default for Simpson integration.

Each sample should contain:

```python
{
    "input": Tensor,   # [Cin, Nx, Ny]
    "target": Tensor,  # [1, Nx, Ny]
    "coeffs": dict[str, Tensor],  # each [Nx, Ny]
}
```

Input channels should include:

1. `f`
2. `a`
3. `ax`
4. `ay`
5. `bx`
6. `by`
7. `c`
8. `x`
9. `y`

Thus default `in_channels=9`.

### 10.2 Coefficient generation

Start with:

\[
a(x,y)=1+\alpha\sin(2\pi x)\sin(2\pi y)
\]

with random amplitude/phase variations if desired. Ensure `a >= a0 > 0`.

Default:

```python
a = 1.0 + alpha * sin(2*pi*x + phase_x) * sin(2*pi*y + phase_y)
```

Compute analytic derivatives:

```python
ax = alpha * 2*pi * cos(2*pi*x + phase_x) * sin(2*pi*y + phase_y)
ay = alpha * 2*pi * sin(2*pi*x + phase_x) * cos(2*pi*y + phase_y)
```

Set `bx=0`, `by=0`, `c=0` initially.

### 10.3 Manufactured solution

Use an envelope-compatible smooth solution:

\[
u(x,y)=x(1-x)y(1-y)\sin(k_x\pi x+\phi_x)\sin(k_y\pi y+\phi_y).
\]

Compute `f` by applying the conservative operator

\[
f=-\partial_x(a\partial_xu)-\partial_y(a\partial_yu)+b_xu_x+b_yu_y+cu.
\]

For the first implementation, finite-difference computation is acceptable. Use a clearly documented conservative stencil and keep the boundary values fixed at zero.

### 10.4 Collate function

Implement a custom collate function if needed. Batching should return:

```python
inputs: [B, Cin, Nx, Ny]
targets: [B, 1, Nx, Ny]
coeffs: dict[str, Tensor]  # each [B, Nx, Ny]
```

---

## 11. Training Pipeline

Implement `trainer.py` with class `Trainer`.

Required methods:

- `train(train_dataset, val_dataset)`
- `_make_loader`
- `_run_epoch`
- `_evaluate`
- `_loss`
- `_save_checkpoint`
- `_save_artifacts`

Loss:

\[
\mathcal{L}=\|u_\theta-u\|_{L^2}^2.
\]

Metric:

\[
\mathrm{rel\_l2}=\frac{\|u_\theta-u\|_{L^2}}{\|u\|_{L^2}+\epsilon}.
\]

Training loop should log:

- epoch;
- train loss;
- train relative L2;
- validation loss;
- validation relative L2;
- learning rate.

Use Adam optimizer initially.

Save:

- `<work_dir>/model.safetensors`
- `<work_dir>/training.log`
- `<work_dir>/loss_curve.html`
- `<work_dir>/prediction_sample.html`
- `<work_dir>/metrics.json`

---

## 12. Runner and CLI

### 12.1 `runner.py`

Create `Runner` class that:

1. receives parsed configs and work directory;
2. creates train/val/test datasets;
3. creates model;
4. creates trainer;
5. starts training;
6. saves final metrics and artifacts.

### 12.2 `cli/train.py`

Implement command:

```bash
PYTHONPATH=src python cli/train.py --config configs/default.json --work-dir checkpoints/run
```

The CLI should:

1. parse args;
2. load JSON config;
3. convert dtype strings;
4. create work directory;
5. copy config to `<work_dir>/config_used.json`;
6. run `Runner`.

---

## 13. Visualization

Implement `visualizer.py` with Plotly only.

Required plots:

1. `loss_curve.html`: train/val loss and train/val relative L2.
2. `prediction_sample.html`: subplot or separate heatmaps for exact solution, predicted solution, and absolute error.

Do not use matplotlib.

---

## 14. Checkpoint IO

Implement `io.py` with:

- `save_state_dict_safetensors`
- `save_model_with_config`
- `load_state_dict_auto`

Use safetensors when available, fallback to `torch.save` with a warning.

---

## 15. Default Config

Create `configs/default.json` similar to:

```json
{
  "dataset": {
    "grid_size": 17,
    "train_samples": 32,
    "val_samples": 8,
    "test_samples": 8,
    "coefficient_mode": "smooth_sine",
    "forcing_mode": "manufactured_solution",
    "coefficient_amplitude": 0.25,
    "seed": 0,
    "dtype": "float64"
  },
  "model": {
    "in_channels": 9,
    "out_channels": 1,
    "width": 24,
    "depth": 2,
    "hidden_dim": 48,
    "activation": "gelu",
    "use_bias": true,
    "dropout": 0.0,
    "use_output_envelope": true,
    "dtype": "float64",
    "kernel": {
      "residual_type": "line_deeponet",
      "use_analytic_wrap": true,
      "use_x_kernel": true,
      "use_y_kernel": true,
      "learnable_lambdas": false,
      "lambda_x": 1.0,
      "lambda_y": 1.0,
      "integration_rule": "simpson"
    }
  },
  "training": {
    "learning_rate": 0.001,
    "epochs": 5,
    "batch_size": 4,
    "device": "cpu",
    "log_interval": 1,
    "integration_rule": "simpson"
  },
  "pipeline": {
    "save_every_epochs": 0,
    "make_plots": true
  }
}
```

Keep this default small enough for smoke testing.

---

## 16. Tests

Implement tests in `test/`.

### 16.1 `test_greens.py`

Test:

- `G0(0,t)=0`
- `G0(1,t)=0`
- `G0(s,0)=0`
- `G0(s,1)=0`
- symmetry `G0(s,t)=G0(t,s)`
- envelope boundary zero
- structured pair feature output shape is `[N, N, 8]`

### 16.2 `test_axial_kernel_layer.py`

Test:

- `Gx` shape `[B, Ny, Nx, Nx]`
- `Gy` shape `[B, Nx, Ny, Ny]`
- `AxialGreenKernelLayer2D(v, coeffs)` output shape `[B, C, Nx, Ny]`
- no full 2D kernel tensor is exposed or returned
- gradients flow through the layer

### 16.3 `test_model_shapes.py`

Test:

- model input `[B, 9, Nx, Ny]`
- model output `[B, 1, Nx, Ny]`
- if `use_output_envelope=True`, boundary values are approximately zero

### 16.4 `test_training_smoke.py`

Test:

- create tiny dataset with `grid_size=9`, `train_samples=4`, `val_samples=2`
- train for one epoch
- loss is finite
- `training.log` is created
- checkpoint is created
- at least one Plotly HTML artifact is created if plotting is enabled

---

## 17. README Requirements

Update `README.md` with:

1. project summary;
2. mathematical model;
3. explanation that the method does **not** build a full 2D Green kernel;
4. repository structure;
5. setup instructions;
6. training command;
7. testing/lint/type-check commands;
8. list of generated artifacts;
9. known limitations:
   - axis-aligned bias;
   - not a full 2D Green representation;
   - higher cost than FNO for large grids;
   - initial implementation uses manufactured data.

---

## 18. Required Commands to Run

Before running commands, first check whether `.venv` exists in the project directory. If it exists, activate it:

```bash
source .venv/bin/activate
```

Then run:

```bash
pip install -e .[dev]
PYTHONPATH=src pytest test
ruff check src test cli
ruff format src test cli
mypy src
PYTHONPATH=src python cli/train.py --config configs/default.json --work-dir checkpoints/smoke
```

If an environment-specific dependency issue occurs, report it clearly and still provide the code changes. Do not hide failures.

---

## 19. Acceptance Criteria

Implementation is acceptable only if:

1. `PYTHONPATH=src pytest test` passes.
2. `ruff check src test cli` passes.
3. `mypy src` passes or only has clearly documented unavoidable third-party type issues.
4. Smoke training runs with `configs/default.json`.
5. `checkpoints/smoke/training.log` is created.
6. `checkpoints/smoke/model.safetensors` or fallback checkpoint is created.
7. Plotly HTML artifacts are created.
8. README is updated.
9. No git commands are used.
10. No full 2D Green kernel is created.

---

## 20. Codex Self-Review Checklist

Before finishing, review the implementation from the perspective of the mathematical design:

- Is the model a neural operator with internal axis-wise integral kernel layers?
- Are `Kx` and `Ky` implemented as 1D integrals only?
- Does the code avoid full `[Nx, Ny, Nx, Ny]` kernels?
- Does analytic wrapping use `A*G0 + B*I0 + E*R_theta`?
- Are x-direction and y-direction coefficients handled correctly?
- Does the output enforce Dirichlet boundary when configured?
- Are tensor shapes documented in class docstrings?
- Are configs, logging, checkpoints, and plots GreenLearning-style?
- Are tests meaningful and not merely import checks?
- Is the README explicit that this is not GreenNet/CouplingNet?

---

## 21. Suggested Implementation Order

Follow this order:

1. Create repo skeleton and `pyproject.toml`.
2. Implement `config.py` and JSON loader.
3. Implement `logging_mixin.py`.
4. Implement `numerics.py`.
5. Implement `greens.py` and tests for Green templates.
6. Implement `model.py` shape-first, starting with scalar shared kernels.
7. Implement model/layer shape tests.
8. Implement `data.py` manufactured dataset.
9. Implement `trainer.py`, `runner.py`, and `cli/train.py`.
10. Implement `visualizer.py` and `io.py`.
11. Add smoke training test.
12. Update README.
13. Run tests/lint/type-check/smoke training.
14. Report what passed and what failed.

---

## 22. Important Mathematical Clarification

Do not describe this method as learning the exact 2D Green's function. The correct interpretation is:

> The model injects a Green-function-inspired one-dimensional axial kernel structure into neural operator layers. The resulting operator composes x-direction and y-direction Green-wrapped 1D integral paths to propagate information over a 2D field.

Use terms such as:

- axis-wise Green-wrapped kernel;
- Green-structured integral layer;
- parametrix-inspired axial kernel;
- directional Green-type propagation.

Avoid claiming exact full 2D Green representation.
