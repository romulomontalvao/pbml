---
title: "pbml-data: a step-by-step tutorial"
subtitle: "Generate, plot and load parametric PDE data for DeepONet / FNO"
date: ""
---

# 0. What is this?

This package generates the **training data** for two *operator learning* problems.
In both cases the network must learn a map from a whole *input field* to a whole
*output field* (that is what a DeepONet or an FNO does):

| Problem | Input | Output | Type |
|---|---|---|---|
| **Elasticity** (anti-plane shear) | Young's modulus field $E(x,y)$ | displacement field $w(x,y)$ | steady, 2D |
| **CFD** (viscous Burgers) | initial velocity $\mathbf{u}_0(x,y)=(u_0,v_0)$ | velocity $\mathbf{u}(x,y,T)=(u,v)$ | 2D + time |

The elasticity problem solves $\nabla\cdot(\mu\,\nabla w) + f = 0$ with
$\mu = E/(2(1+\nu))$: a clamped, heterogeneous sheet is loaded, and stiff regions
move less. The Burgers problem solves

$$\partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\,\mathbf{u} = \nu\,\nabla^2 \mathbf{u},
\qquad \mathbf{u} = (u, v),$$

from a random smooth initial condition up to time $T$. Both live on $[-1,1]^2$.

There is no cheap formula for either map, so the package *solves the PDE* for
each random input to produce the ground-truth output.

---

# 1. Install

Clone the repository:

```bash
git clone https://github.com/romulomontalvao/physics-based-ml-coppe-ufrj
cd physics-based-ml-coppe-ufrj
```

You need [uv](https://docs.astral.sh/uv/). Install it with
`curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or
`brew install uv` — see <https://docs.astral.sh/uv/getting-started/installation/>
for other options. Then, from the project folder:

```bash
uv sync
```

That installs everything (including the correct Python 3.12) into a local
`.venv`. You are done — no other setup.

---

# 2. Generate a dataset (the easy way)

Run one command per problem. This writes a single `.npz` file:

```bash
uv run pbml-generate elasticity --n-samples 200 --nx 64 --out data/elasticity_train.npz
uv run pbml-generate burgers    --n-samples 200 --nx 64 --out data/burgers_train.npz
```

That is it. `--n-samples` is how many examples you want (hundreds are fine and
fast), `--nx` is the grid size, `--out` is where to save.

Useful flags (both problems):

| flag | meaning | default |
|---|---|---|
| `--n-samples` | number of examples | `500` |
| `--nx`, `--ny` | grid size | `64` |
| `--length-scale-x`, `--length-scale-y` | correlation length of the random field (smaller = finer/grainier) | `6.0` |
| `--seed` | random seed (same seed $\Rightarrow$ same data) | `0` |

Elasticity-only flags:

| flag | meaning | default |
|---|---|---|
| `--field binary` | discontinuous two-phase material (the default; `--field lognormal` for smooth) | `binary` |
| `--e-lo`, `--e-hi` | the two Young's modulus values for `binary` | `0.5`, `5.0` |
| `--e-std` | contrast of the smooth field | `0.3` |
| `--nu` | Poisson ratio | `0.3` |
| `--n-iter` | solver iterations | `500` |

Burgers-only flags:

| flag | meaning | default |
|---|---|---|
| `--nu` | viscosity | `0.02` |
| `--t-final` | integration time | `1.0` |
| `--ic-amplitude` | size of the initial velocity | `0.5` |

Run `uv run pbml-generate elasticity --help` to see them all.

---

# 3. Generate a dataset (Python API)

If you prefer to drive it from code:

```python
from pbml_data import (
    ElasticityConfig, BurgersConfig,
    generate_elasticity_dataset, generate_burgers_dataset, save_dataset,
)

# Elasticity: a discontinuous two-phase material (hard inclusions in a soft matrix)
ecfg = ElasticityConfig(
    nx=64, ny=64, field_kind="binary",
    e_lo=0.3, e_hi=8.0,
    length_scale_x=4.0, length_scale_y=4.0,
    seed=0,
)
data, meta = generate_elasticity_dataset(100, ecfg)
save_dataset("data/elasticity.npz", data, meta)

# Burgers
bcfg = BurgersConfig(
    nx=64, ny=64, nu=0.02, t_final=1.0,
    length_scale_x=6.0, length_scale_y=6.0,
    seed=0,
)
data, meta = generate_burgers_dataset(100, bcfg)
save_dataset("data/burgers.npz", data, meta)
```

---

# 4. What is inside the `.npz` file

Every dataset has the same layout:

```python
import numpy as np

d = np.load("data/elasticity.npz")
print(d["q"].shape)            # (N, 64, 64)  input field(s)
print(d["u"].shape)            # (N, 64, 64)  output field(s)
print(d["x"].shape, d["y"].shape)  # (64,) (64,)  grid coordinates on [-1, 1]
print(d["meta"])               # a JSON string describing the configuration
```

- `q` is the input, `u` is the output. For elasticity both are scalar fields of
  shape `(N, ny, nx)`. For Burgers both have an extra trailing channel axis,
  shape `(N, ny, nx, 2)` (component 0 and 1).
- `field[j, i]` is the value at `(x[i], y[j])`, i.e. `y` runs along axis 0 and
  `x` along axis 1 — the same convention as the course's `grid_eval`.

---

# 5. Plot the data

To look at one example (elasticity):

```python
import numpy as np
import matplotlib.pyplot as plt

d = np.load("data/elasticity.npz")
x, y = d["x"], d["y"]
i = 0                                  # which sample to look at

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].contourf(x, y, d["q"][i], levels=64, cmap="viridis")
axes[0].set_title("input  $E(x,y)$")
axes[1].contourf(x, y, d["u"][i], levels=64, cmap="plasma")
axes[1].set_title("output  $w(x,y)$")
for ax in axes:
    ax.set_aspect("equal")
plt.show()
```

For Burgers, plot each channel with `d["q"][i, ..., 0]` and `d["q"][i, ..., 1]`
(and the same for `u`).

---

# 6. Use the dataloader (train a model)

The package ships JAX samplers that match the course notebooks exactly, so you
can drop them into the existing training loops.

```python
import jax
from pbml_data.dataloader import load_dataset, FNOSampler, DeepONetSampler

data, meta = load_dataset("data/elasticity.npz")
q, u, x, y = data["q"], data["u"], data["x"], data["y"]

# --- FNO: random batches of (input, output) fields -----------------------------
sampler = FNOSampler(q, u, batch_size=20, rng_key=jax.random.PRNGKey(0))
batch = next(iter(sampler))
print(batch["q"].shape, batch["u"].shape)   # (20, 64, 64) each

# --- DeepONet: random functions + random query points -------------------------
sampler = DeepONetSampler(q, u, x, y,
                          batch_size_f=64,      # functions per batch
                          batch_size_p=256,     # query points per function
                          n_sensors=16,         # coarse grid for the branch
                          rng_key=jax.random.PRNGKey(0))
batch = next(iter(sampler))
print(batch["q"].shape)   # (64, 256)  branch input: field sampled at 16x16 sensors
print(batch["x"].shape)   # (64, 256)  query x
print(batch["u"].shape)   # (64, 256)  target at the query points
```

- `FNOSampler` returns `{"q": ..., "u": ...}` — the whole fields.
- `DeepONetSampler` returns `{"q": ..., "x": ..., "y": ..., "u": ...}` — the
  branch sees the field at a coarse sensor grid, the trunk sees `(x, y)`, and
  `u` is interpolated at the query points.

**Burgers (two channels).** Everything is the same, but the fields have a
trailing channel axis: `q` is `(N, ny, nx, 2)`, and the DeepONet sampler returns
`u` of shape `(batch_size_f, batch_size_p, 2)`.

To rebuild the coordinate grid the course FNO expects:

```python
import jax.numpy as jnp
x_grid, y_grid = jnp.meshgrid(x, y)   # both (ny, nx)
```

---

# 7. The input $\to$ output pairs

Here are two examples of each mapping.

**Elasticity** — input Young's modulus `E(x,y)` on the left, output displacement
`w(x,y)` on the right:

![Elasticity pairs](../figures/tutorial_elasticity_pairs.png)

**Burgers** — the two components of the initial velocity $\mathbf{u}_0=(u_0,v_0)$
on the left, the evolved velocity $\mathbf{u}=(u,v)$ at time $T$ on the right:

![Burgers pairs](../figures/tutorial_burgers_pairs.png)
