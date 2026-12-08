# CPC 815: Physics-based Machine Learning

> **Private working copy.** This repository holds the hands-on notebooks of the
> companion notes *Physics-Based Machine Learning: Weighted Residual Methods,
> PINNs and Neural Operators* and the data toolkit for the course assignments.

Civil Engineering Program (PEC), COPPE — Federal University of Rio de Janeiro (UFRJ)

`pbml-data` is the data-generation and data-loading toolkit for the course's
operator-learning exercises (DeepONet / FNO). It produces parametric training
data for two PDE problems: given a random **input field**, predict the
corresponding **solution field**.

| Problem | Input field | Output field | Type | Solver |
|---|---|---|---|---|
| Elasticity | Young's modulus `E(x, y)` | out-of-plane displacement `w(x, y)` | 2D, steady | Devito + conjugate gradient |
| CFD (Burgers) | initial velocity `(u0, v0)(x, y)` | velocity `(u, v)(x, y, T)` | 2D + time | NumPy (explicit finite differences) |

It is managed with [`uv`](https://docs.astral.sh/uv/) and uses
[Devito](https://www.devitoproject.org/) for the elasticity solver.

---

## Quick start

You need [`uv`](https://docs.astral.sh/uv/), the Python package and project
manager. Install it with one of:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# or via Homebrew
brew install uv
```

See <https://docs.astral.sh/uv/getting-started/installation/> for other options
(Windows, pip, etc.).

Then, from the project folder:

```bash
# 1. Install dependencies (uv picks up the pinned Python automatically)
uv sync
```

> **Python version.** The project pins Python 3.12 (see `.python-version`):
> Devito does not yet build against newer Pythons, and JAX 0.12 needs at least
> 3.12. `uv` installs 3.12 for you automatically.

```bash
# 2. Generate data
uv run pbml-generate elasticity --n-samples 500 --nx 64 --out data/elasticity_train.npz
uv run pbml-generate burgers    --n-samples 500 --nx 64 --out data/burgers_train.npz
```

Each `--out` is a single `.npz` file. Generation is fast (tens of ms per sample),
so hundreds of samples take seconds to a minute or two.

Load and sample the data in your notebook (JAX):

```python
import jax
from pbml_data.dataloader import load_dataset, FNOSampler, DeepONetSampler

data, meta = load_dataset("data/elasticity_train.npz")
q, u, x, y = data["q"], data["u"], data["x"], data["y"]

# FNO: random batches of (input, output) fields
sampler = FNOSampler(q, u, batch_size=20, rng_key=jax.random.PRNGKey(0))
batch = next(iter(sampler))            # {"q": (20, H, W), "u": (20, H, W)}

# DeepONet: random functions + random query points
sampler = DeepONetSampler(q, u, x, y, batch_size_f=64, batch_size_p=256,
                          n_sensors=16, rng_key=jax.random.PRNGKey(0))
batch = next(iter(sampler))            # {"q": (64, 256), "x": (64, 256), "u": (64, 256)}
```

A complete walkthrough (generate → plot → load → sample) is in
[`docs/tutorial.md`](docs/tutorial.md).

---

## The two problems

### 1. Elasticity: anti-plane shear (2D, steady)

We solve the static **anti-plane shear** (mode III) of a heterogeneous, linearly
elastic solid on the clamped domain `[-1, 1]^2`:

```
div(mu grad w) + f = 0,      w = 0 on the boundary,
```

where `w(x, y)` is the out-of-plane displacement and
`mu(x, y) = E(x, y) / (2 (1 + nu))` is the shear modulus, with `E` the Young's
modulus field and `nu` the (constant) Poisson ratio. `f` is a fixed body force.
The operator to learn is `E(x, y) -> w(x, y)`.

**Input field** — the Young's modulus `E(x, y)` can be generated in two ways (choose
with `field_kind` / `--field`):

- **`binary`** (the *default*): a discontinuous two-phase composite — `E` takes
  exactly two values `e_lo` / `e_hi` with sharp interfaces.
- **`lognormal`**: a smooth log-normal field `E = e_mean * exp(e_std * g)`.

In both cases the **correlation length** is set *independently* in each direction
(`length_scale_x`, `length_scale_y`), so the field can be anisotropic (elongated
features).

### 2. CFD: viscous Burgers (2D + time)

We solve the 2D viscous Burgers equations for a velocity field `(u, v)`:

```
du/dt + u du/dx + v du/dy = nu (d2u/dx2 + d2u/dy2)
dv/dt + u dv/dx + v dv/dy = nu (d2v/dx2 + d2v/dy2)
```

on the doubly-periodic domain `[-1, 1]^2`, from a random smooth initial
condition, up to a **fixed** final time `T` (`t_final`). Every sample is
integrated to the *same* time `T`, so the dataset is "initial condition → state
at time `T`" for all samples. The operator to learn is
`(u0, v0)(x, y) -> (u, v)(x, y, T)`; input and output are both two-channel
fields (one channel per velocity component). The initial-condition correlation
length is set with `length_scale_x` / `length_scale_y`.

### Example input/output pairs

**Elasticity** — Young's modulus `E(x, y)` (left) and displacement `w(x, y)` (right), two samples:

![Elasticity: E(x,y) -> w(x,y)](figures/tutorial_elasticity_pairs.png)

**Burgers** — initial velocity `(u0, v0)` (left two) and the velocity at time `T` (right two), two samples:

![Burgers: (u0,v0) -> (u,v)(T)](figures/tutorial_burgers_pairs.png)

---

## Data format

Each `.npz` file contains:

- `q` — the input field(s):
  - elasticity: `(N, ny, nx)` (the Young's modulus field)
  - burgers: `(N, ny, nx, 2)` (two velocity components on the last axis)
- `u` — the output field(s), same shape as `q`
- `x`, `y` — the 1-D grid coordinates (length `nx`, `ny`)
- `meta` — a JSON string with the configuration (problem, resolution, physics
  parameters, `n_samples`)

Everything is stored as `float32`. The field convention is
`field[j, i] = f(x_i, y_j)` (y on axis 0, x on axis 1). The `x`/`y` coordinates
are `linspace(-1, 1, n)` for elasticity and `linspace(-1, 1, n, endpoint=False)`
for the periodic Burgers grid.

---

## Dataloader

- `load_dataset(path)` — reads an `.npz` file back as JAX arrays (plus the `meta`
  dict).
- `FNOSampler(q, u, batch_size, rng_key)` — returns random batches of whole
  `(input, output)` fields, for grid-to-grid models.
- `DeepONetSampler(q, u, x, y, batch_size_f, batch_size_p, n_sensors, rng_key)`
  — returns random functions *and* random query points: the branch sees the input
  field at a coarse `n_sensors × n_sensors` grid (flattened), the trunk sees
  `(x, y)`, and the target is the output interpolated at those points.
- `sensors(q, n_sensors)` — downsamples an input field to a coarse sensor grid
  (the DeepONet branch input).

To rebuild the coordinate grid (for grid-to-grid models):
`x_grid, y_grid = jnp.meshgrid(x, y)`.

See [`docs/tutorial.md`](docs/tutorial.md) for a full worked example and
[`src/pbml_data/dataloader.py`](src/pbml_data/dataloader.py) for the exact
signatures.

---

## Notebooks

The notebooks in [`notebooks/`](notebooks/) follow Section 7 of the companion
notes, from a JAX primer to operator learning. Each one runs on a laptop CPU:

```bash
uv sync
uv run jupyter lab notebooks/
```

See [`notebooks/README.md`](notebooks/README.md) for the list and the order.

## Repository layout

```
notebooks/         hands-on notebooks (jupytext .py source + executed .ipynb)
results/           headline numbers of the canonical runs (results.json)
scripts/           run all notebooks, generate LaTeX tables and figures
src/pbml_data/     the package (fields, solvers, generation, dataloader, CLI)
tests/             pytest suite (manufactured solutions, periodicity, shapes)
docs/              tutorial (markdown + PDF)
figures/           example input/output pairs used by the tutorial
```

## Configuration

Every physical and numerical parameter lives in a `dataclass`
(`ElasticityConfig`, `BurgersConfig`), so it is explicit and reproducible. The
CLI exposes the most common ones; the Python API accepts a config object
directly. See `uv run pbml-generate <problem> --help` for the flags.
