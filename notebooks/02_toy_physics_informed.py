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
# # 02 · Adding the physics: the same data plus a differential equation
#
# *Companion notes, Section 7.3. Theory: Sections 5.1 to 5.5.*
#
# **What changes from notebook 01.** Same function, $u(x) = \sin(6x)$ on
# $[0, 6]$; same 8 sparse measurements; same network. This time we also know a
# differential equation the system obeys,
#
# $$\frac{du}{dx} = 6\cos(6x),$$
#
# and we add its residual to the loss. That turns plain regression into a
# physics-informed neural network (PINN). This equation can of course be
# integrated by hand; it was chosen so that the exact answer is known. The
# equations of Section 5 cannot, and the method below does not care.
#
# **What to look for.** The error on the whole interval, which rose to about 1.4
# in notebook 01, should now fall by about three orders of magnitude. Also watch
# the two parts of the loss, and how much their relative weight matters.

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
plt.rcParams.update({"figure.dpi": 150, "figure.constrained_layout.use": True})  # larger inline figures
QUICK = os.environ.get("PBML_QUICK") == "1"  # short runs for the automatic tests
NUM_STEPS = 50 if QUICK else 20_000

# %% [markdown]
# ## The problem
#
# We now have two kinds of information: the 8 measurements and the equation
# $du/dx = 6\cos(6x)$, which we can check anywhere in $[0, 6]$. We check it at
# 101 evenly spaced **collocation points**. They need no measurement: the
# residual involves only the network and the known right-hand side. Their
# spacing, 0.06, gives about 17 points per period of $\sin(6x)$, comfortably
# above the 5 to 10 per wavelength that notebook 01 found necessary.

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
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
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
# The loss now has two terms (Section 5.2 of the notes): the misfit of notebook
# 01, now called the **data term** $\mathcal{J}_d$, and the **residual term**
# $\mathcal{J}_r$,
#
# $$\mathcal{J}(\theta) = \lambda_d\,\mathcal{J}_d + \lambda_r\,\mathcal{J}_r,
# \qquad
# \mathcal{J}_d = \frac{1}{N_d}\sum_{i=1}^{N_d}\big(u_\theta(x_i) - u_i\big)^2,
# \qquad
# \mathcal{J}_r = \frac{1}{N_r}\sum_{j=1}^{N_r} R(x_j)^2,$$
#
# with the residual $R(x) = \dfrac{du_\theta}{dx}(x) - 6\cos(6x)$ evaluated at
# the collocation points. The derivative $du_\theta/dx$ comes from `grad` taken
# with respect to the **input** $x$ (argument 1 of `apply_fn`). The training step
# then differentiates the whole loss with respect to the **parameters**. JAX
# differentiates straight through the inner `grad`, as in the residual check at
# the end of notebook 00. This twofold use of automatic differentiation is the
# one described in Section 5.3.

# %%
def residual(params, x):
    """R(x) = du/dx - 6 cos(6x) for the network with parameters `params`."""
    du_dx = grad(model.apply, argnums=1)(params, x)  # derivative in the INPUT x
    return du_dx - 6.0 * jnp.cos(6.0 * x)


def loss_terms(params, batch):
    """The data term J_d and the residual term J_r."""
    u_pred = vmap(model.apply, in_axes=(None, 0))(params, batch["x_meas"])
    r = vmap(residual, in_axes=(None, 0))(params, batch["x_col"])
    return jnp.mean((u_pred - batch["u_meas"]) ** 2), jnp.mean(r**2)


batch = {"x_meas": jnp.asarray(x_meas), "u_meas": jnp.asarray(u_meas), "x_col": jnp.asarray(x_col)}


def make_train_step(lambda_d, lambda_r=1.0):
    @jit
    def train_step(state, batch):
        def loss_fn(params):
            data_loss, res_loss = loss_terms(params, batch)
            # has_aux: loss_fn returns (the number to differentiate, extra values to log)
            return lambda_d * data_loss + lambda_r * res_loss, (data_loss, res_loss)

        (_, (data_loss, res_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), {"data": data_loss, "res": res_loss}

    return train_step


@jit
def rel_l2_error(params, x, u):
    u_pred = vmap(model.apply, in_axes=(None, 0))(params, x)
    return jnp.linalg.norm(u_pred - u) / jnp.linalg.norm(u)


# %% [markdown]
# The weights are $\lambda_d = 20$ and $\lambda_r = 1$, the values of the original
# example. A common heuristic chooses them so that the terms start at similar
# sizes. Here is what the two terms are for the untrained network:

# %%
init_data_loss, init_res_loss = (float(v) for v in loss_terms(state.params, batch))
print(f"initial data term     J_d = {init_data_loss:.2f}")
print(f"initial residual term J_r = {init_res_loss:.2f}")

# %% [markdown]
# The untrained network is nearly flat, so these values are set by the problem,
# not by the network: $\mathcal{J}_r \approx \text{mean}\,(6\cos 6x)^2 \approx 18$
# and $\mathcal{J}_d \approx \text{mean}\,\sin^2(6x_i) \approx 0.5$. Their ratio
# mostly reflects the units of the two terms (a slope against a value), which is
# why a weight of order 20 to 40 looks natural. But the optimizer does not see
# the sizes of the terms; it sees their **gradients** with respect to the
# parameters. Those tell a different story:

# %%
grad_data = jax.grad(lambda p: loss_terms(p, batch)[0])(state.params)
grad_res = jax.grad(lambda p: loss_terms(p, batch)[1])(state.params)
init_grad_data, init_grad_res = float(optax.global_norm(grad_data)), float(optax.global_norm(grad_res))
print(f"gradient norm of J_d: {init_grad_data:.2f}")
print(f"gradient norm of J_r: {init_grad_res:.2f}")

# %% [markdown]
# Although $\mathcal{J}_r$ is about 40 times larger, its gradient is the smaller
# one, so the data term was never at risk of being ignored. We keep the original
# weight for now and test the choice at the end of the notebook.

# %% [markdown]
# ## Training

# %%
def train(state, train_step, num_steps, log_every=100):
    log = {"step": [], "data": [], "res": [], "error": []}
    for step in range(num_steps):
        state, losses = train_step(state, batch)
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["data"].append(float(losses["data"]))
            log["res"].append(float(losses["res"]))
            log["error"].append(float(rel_l2_error(state.params, x, u_true)))
    return state, log


LAMBDA_D = 20.0
t0 = time.perf_counter()
state, log = train(state, make_train_step(LAMBDA_D), NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.1f} s")
print(f"final data term {log['data'][-1]:.2e}, residual term {log['res'][-1]:.2e}")
print(f"relative L2 error on [0, 6]: {log['error'][-1]:.2e}")

# %% [markdown]
# The two terms need not end up equal; what we judge the result by is the error.

# %% [markdown]
# ## Results

# %%
u_pred = vmap(model.apply, in_axes=(None, 0))(state.params, x)

fig, axs = plt.subplots(2, 1, figsize=(6, 5))
axs[0].plot(x, u_true, label="true $u(x)$")
axs[0].plot(x, u_pred, "--", label="PINN")
axs[0].plot(x_meas, u_meas, "o", color="C3", ms=3, label="measurements")
axs[0].set_xlabel("$x$")
axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
axs[1].semilogy(log["step"], log["data"], label=r"data loss $\mathcal{J}_d$")
axs[1].semilogy(log["step"], log["res"], label=r"residual loss $\mathcal{J}_r$")
axs[1].semilogy(log["step"], log["error"], label="relative $L^2$ error")
axs[1].set_xlabel("training step")
axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# With the same network and the same 8 measurements, the error is now about
# three orders of magnitude below the 1.4 of notebook 01, and this time it falls
# along with the loss.
#
# Why does this work so well? The equation fixes the slope $du/dx$ everywhere in
# $[0, 6]$, so it determines $u$ up to a constant of integration, and the
# measurements fix that constant. Because the right-hand side does not involve
# $u$, the measurement at $x = 0$ alone would do: this is really an initial value
# problem, $u' = 6\cos 6x$ with $u(0) = 0$. Item 2 of "Try this" asks you to
# check.
#
# ## How much do the weights matter?
#
# We retrain with $\lambda_d = 1$, 20 and 100, each from three initializations,
# and compare the final errors.

# %%
weight_seeds = random.split(random.PRNGKey(0), 1 if QUICK else 3)
weights = [1.0, 20.0, 100.0]
weight_errors = {}
for lam in weights:
    step_fn = make_train_step(lam)
    weight_errors[lam] = []
    for key in weight_seeds:
        st = TrainState.create(apply_fn=model.apply, params=model.init(key, 0.0), tx=optax.adam(lr))
        weight_errors[lam].append(train(st, step_fn, NUM_STEPS, log_every=NUM_STEPS)[1]["error"][-1])
    print(f"lambda_d = {lam:5.0f}: final errors " + ", ".join(f"{e:.1e}" for e in weight_errors[lam]))

# %% [markdown]
# The loss-size heuristic is not a reliable guide: $\lambda_d = 1$ does at least
# as well as 20, and 100 is clearly worse, as the gradient norms suggested. Section 5.5 of the notes discusses
# this loss imbalance in terms of gradients, which is what the optimizer
# actually sees, and mentions schemes that adapt the weights during training.
#
# **What to take away.** Physics enters the loss as a residual evaluated at
# points where no data are needed, through derivatives of the network with
# respect to its input. The data and the equation supply complementary
# information, and their relative weight is a real tuning parameter. The next
# notebook makes the solution oscillate five times faster, and the same network
# runs into a new obstacle.
#
# ## Try this
#
# 1. Use 51, 31 and 21 collocation points instead of 101. How many points per
#    period of $\sin(6x)$ does the residual need?
# 2. Keep a single measurement, at $x = 0$ and then at $x = 3$. Is the error still
#    small? Which location is better, and why?
# 3. Remove the data term altogether ($\lambda_d = 0$). The solution is then
#    determined only up to a constant: which constant does the network pick? Try
#    a few initializations; does the residual always reach the same level?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "init_data_loss": init_data_loss,
    "init_res_loss": init_res_loss,
    "init_grad_data": init_grad_data,
    "init_grad_res": init_grad_res,
    "final_data_loss": log["data"][-1],
    "final_res_loss": log["res"][-1],
    "rel_l2": log["error"][-1],
}
for lam in weights:
    results[f"weight_{int(lam)}_median"] = float(np.median(weight_errors[lam]))
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "02_toy_physics_informed.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "02_toy_physics_informed.npz", x=x, u_true=u_true, u_pred=u_pred, x_meas=x_meas,
         step=log["step"], data=log["data"], res=log["res"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
