# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Adding the physics
#
# *Companion notes, Section 7.3. Theory: Sections 5.1 to 5.4.*
#
# **What changes from notebook 01.** Same function, $u(x) = \sin(6x)$ on
# $[0, 6]$; same 8 sparse measurements; same network. This time we also know a
# differential equation the system obeys,
#
# $$\frac{du}{dx} = 6\cos(6x),$$
#
# and we add its residual to the loss. That turns plain regression into a
# physics-informed neural network (PINN).
#
# **What to look for.** The error on the whole interval, which stayed near 1.4 in
# notebook 01, should now fall by more than three orders of magnitude. Watch also the
# two parts of the loss: they start at very different sizes, which is why the
# data term carries a weight.

# %%
# Only on Google Colab: install the course dependencies. Locally, `uv sync` has already installed them.
try:
    import google.colab  # noqa: F401

    # %pip install --quiet flax optax scienceplots
except ImportError:
    pass

# %%
import json
import os
import pathlib
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import scienceplots  # noqa: F401  (registers the "science" styles)
from flax import linen as nn
from flax.training.train_state import TrainState
from jax import grad, jit, random, value_and_grad, vmap

plt.style.use(["science", "no-latex"])
SMOKE = os.environ.get("PBML_SMOKE") == "1"  # short runs for the automatic tests
NUM_STEPS = 50 if SMOKE else 20_000

# %% [markdown]
# ## The problem
#
# Two kinds of information now: the 8 measurements, and the equation
# $du/dx = 6\cos(6x)$, which we can check anywhere in $[0, 6]$. We check it at
# 101 evenly spaced **collocation points**. They need no measurement: the
# residual only involves the network and the known right-hand side.

# %%
def u_true_fn(x):
    return np.sin(6.0 * x)


x = np.linspace(0.0, 6.0, 1001)  # fine grid, used only to measure the error
u_true = u_true_fn(x)

x_meas = np.arange(0.0, 6.0, 0.8)  # the same 8 measurements as in notebook 01
u_meas = u_true_fn(x_meas)
x_col = np.linspace(0.0, 6.0, 101)  # collocation points for the residual

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, label="true $u(x)$")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.plot(x_col, np.full_like(x_col, -1.25), "|", color="C2", label="collocation points")
ax.set_xlabel("$x$")
ax.set_ylim(-1.4, 1.4)
ax.legend(loc="upper right", ncols=3)
plt.show()

# %% [markdown]
# ## The network
#
# Unchanged from notebook 01: 2 hidden layers of 32 $\tanh$ neurons, input
# rescaled from $[0, 6]$ to $[-1, 1]$.

# %%
class Mlp(nn.Module):
    """Fully connected tanh network. Inputs are scalars, rescaled from [lb, ub] to [-1, 1]."""

    num_layers: int
    layer_size: int
    lb: Sequence[float]
    ub: Sequence[float]
    out_dim: int = 1

    @nn.compact
    def __call__(self, *inputs):
        lb, ub = jnp.asarray(self.lb), jnp.asarray(self.ub)
        h = 2.0 * (jnp.stack(inputs) - lb) / (ub - lb) - 1.0
        for _ in range(self.num_layers):
            h = jnp.tanh(nn.Dense(self.layer_size, kernel_init=nn.initializers.glorot_normal())(h))
        out = nn.Dense(self.out_dim, kernel_init=nn.initializers.glorot_normal())(h)
        return out[0] if self.out_dim == 1 else out


model = Mlp(num_layers=2, layer_size=32, lb=[0.0], ub=[6.0])

rng_key = random.PRNGKey(42)
rng_key, init_key = random.split(rng_key)
params = model.init(init_key, 0.0)
lr = optax.exponential_decay(init_value=1e-3, transition_steps=5000, decay_rate=0.98)
state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(lr))
n_params = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
print("trainable parameters:", n_params)

# %% [markdown]
# ## The loss
#
# The loss now has two terms (Section 5.2 of the notes):
#
# $$\mathcal{J}(\theta) = \lambda_d\,\mathcal{J}_d + \lambda_r\,\mathcal{J}_r,
# \qquad
# \mathcal{J}_d = \frac{1}{N_d}\sum_{i=1}^{N_d}\big(u_\theta(x_i) - u_i\big)^2,
# \qquad
# \mathcal{J}_r = \frac{1}{N_r}\sum_{j=1}^{N_r} R(x_j)^2,$$
#
# with the residual $R(x) = \dfrac{du_\theta}{dx}(x) - 6\cos(6x)$ evaluated at
# the collocation points. The derivative $du_\theta/dx$ comes from `grad` taken
# with respect to the **input** $x$ (argument 1 of `apply_fn`); the training step
# then takes `value_and_grad` of the whole loss with respect to the
# **parameters**. This is the double use of automatic differentiation of
# Section 5.3.
#
# The weights are $\lambda_d = 20$ and $\lambda_r = 1$. Why 20? Evaluate both
# terms on the untrained network:

# %%
def residual(params, x):
    """R(x) = du/dx - 6 cos(6x) for the network with parameters `params`."""
    du_dx = grad(model.apply, argnums=1)(params, x)
    return du_dx - 6.0 * jnp.cos(6.0 * x)


def loss_terms(params, batch):
    u_pred = vmap(model.apply, in_axes=(None, 0))(params, batch["x_meas"])
    r = vmap(residual, in_axes=(None, 0))(params, batch["x_col"])
    return jnp.mean((u_pred - batch["u_meas"]) ** 2), jnp.mean(r**2)


batch = {"x_meas": jnp.asarray(x_meas), "u_meas": jnp.asarray(u_meas), "x_col": jnp.asarray(x_col)}
init_data_loss, init_pde_loss = (float(v) for v in loss_terms(state.params, batch))
print(f"initial data loss     J_d = {init_data_loss:.2f}")
print(f"initial residual loss J_r = {init_pde_loss:.2f}")

# %% [markdown]
# The residual term starts about 40 times larger than the data term, so without a
# weight the optimizer would attend almost only to the equation and neglect the
# data. A weight of 20 brings the two to a similar size. This is the loss
# imbalance of Section 5.5; here the weight is set by hand, and the "Try this"
# section explores how much it matters.

# %%
LAMBDA_D, LAMBDA_R = 20.0, 1.0


@jit
def train_step(state, batch):
    def loss_fn(params):
        data_loss, pde_loss = loss_terms(params, batch)
        total = LAMBDA_D * data_loss + LAMBDA_R * pde_loss
        return total, (data_loss, pde_loss)

    (total, (data_loss, pde_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), {"total": total, "data": data_loss, "pde": pde_loss}


@jit
def rel_l2_error(params, x, u):
    u_pred = vmap(model.apply, in_axes=(None, 0))(params, x)
    return jnp.linalg.norm(u_pred - u) / jnp.linalg.norm(u)


# %% [markdown]
# ## Training

# %%
log = {"step": [], "total": [], "data": [], "pde": [], "error": []}
t0 = time.perf_counter()
for step in range(NUM_STEPS):
    state, losses = train_step(state, batch)
    if step % 100 == 0 or step == NUM_STEPS - 1:
        log["step"].append(step)
        for k in ("total", "data", "pde"):
            log[k].append(float(losses[k]))
        log["error"].append(float(rel_l2_error(state.params, x, u_true)))
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.1f} s")
print(f"final data loss {log['data'][-1]:.2e}, residual loss {log['pde'][-1]:.2e}")
print(f"relative L2 error on [0, 6]: {log['error'][-1]:.2e}")

# %% [markdown]
# ## Results

# %%
u_pred = vmap(model.apply, in_axes=(None, 0))(state.params, x)

fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
axs[0].plot(x, u_true, label="true $u(x)$")
axs[0].plot(x, u_pred, "--", label="PINN")
axs[0].plot(x_meas, u_meas, "o", color="C3", ms=3, label="measurements")
axs[0].set_xlabel("$x$")
axs[0].legend(loc="upper right", ncols=3)
axs[1].semilogy(log["step"], log["data"], label=r"data loss $\mathcal{J}_d$")
axs[1].semilogy(log["step"], log["pde"], label=r"residual loss $\mathcal{J}_r$")
axs[1].semilogy(log["step"], log["error"], label="relative $L^2$ error")
axs[1].set_xlabel("training step")
axs[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# With the same network and the same 8 measurements, the error is now more than
# three orders of magnitude smaller than in notebook 01 (compare the 1.44 there), and this time it falls
# together with the loss.
#
# Why does this work so well? The equation fixes the slope $du/dx$ everywhere in
# $[0, 6]$, so it determines $u$ up to a constant. A first-order equation cannot
# fix that constant; the measurements do. In principle one measurement would be
# enough, and the "Try this" section asks you to check.
#
# **What to take away.** Physics enters the loss as a residual evaluated at
# points where no data are needed, through derivatives of the network with
# respect to its input. The data and the equation supply complementary
# information, and their relative weight matters.
#
# ## Try this
#
# 1. Set $\lambda_d$ to 1 and to 100 and compare the error curves with the
#    run above.
# 2. Keep a single measurement, for example at $x = 0$. Is the error still
#    small?
# 3. Remove the data term altogether ($\lambda_d = 0$). The solution is then
#    determined only up to a constant: which constant does the network pick, and
#    how large is the error?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "init_data_loss": init_data_loss,
    "init_pde_loss": init_pde_loss,
    "final_data_loss": log["data"][-1],
    "final_pde_loss": log["pde"][-1],
    "rel_l2": log["error"][-1],
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "02_toy_physics_informed.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "02_toy_physics_informed.npz", x=x, u_true=u_true, u_pred=u_pred, x_meas=x_meas,
         step=log["step"], data=log["data"], pde=log["pde"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
