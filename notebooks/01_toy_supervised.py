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
# # 01 · Learning a function from data alone
#
# *Companion notes, Section 7.2. Theory: Section 4.2 and Check Question 4(a).*
#
# **The setting.** A system behaves as $u(x) = \sin(6x)$ on $[0, 6]$, but we do
# not know that. All we have are 8 measurements of $u$, taken every 0.8 units of
# $x$. We fit a small neural network to them by plain regression: no physics
# yet.
#
# **What to look for.** The network will match the 8 measurements almost exactly
# and still be wrong almost everywhere else. Keep an eye on two curves during
# training: the loss (the misfit at the measurements) and the error against the
# true function on the whole interval.
#
# The example is taken from Bu and Karpatne (2021),
# [arXiv:2101.08366](https://arxiv.org/abs/2101.08366).

# %%
# Only on Google Colab: install the course dependencies. Locally, `uv sync` already did.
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
from jax import jit, random, value_and_grad, vmap

plt.style.use(["science", "no-latex"])
SMOKE = os.environ.get("PBML_SMOKE") == "1"  # short runs for the automatic tests
NUM_STEPS = 50 if SMOKE else 20_000

# %% [markdown]
# ## The problem
#
# The true function and the measurements. The period of $\sin(6x)$ is
# $\pi/3 \approx 1.05$, so a spacing of 0.8 gives fewer than two samples per
# period. That is below the Nyquist rate: a spacing of at most
# $\pi/6 \approx 0.52$ is needed to pin down a sinusoid of this frequency.

# %%
def u_true_fn(x):
    return np.sin(6.0 * x)


x = np.linspace(0.0, 6.0, 1001)  # fine grid, used only to measure the error
u_true = u_true_fn(x)

x_meas = np.arange(0.0, 6.0, 0.8)  # 8 measurements, spacing 0.8
u_meas = u_true_fn(x_meas)
print("number of measurements:", x_meas.size)

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, label="true $u(x)$")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.set_xlabel("$x$")
ax.legend(loc="upper right", ncols=2)
plt.show()

# %% [markdown]
# ## The network
#
# A multilayer perceptron with 2 hidden layers of 32 neurons and $\tanh$
# activations. Its input is first rescaled from $[0, 6]$ to $[-1, 1]$, which keeps
# the $\tanh$ units away from saturation. This is the class introduced at the end
# of notebook 00; it accepts several scalar inputs, which the 2D notebooks use.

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


def create_state(key):
    """Initial parameters and the Adam optimizer, bundled in a TrainState."""
    params = model.init(key, 0.0)
    lr = optax.exponential_decay(init_value=1e-3, transition_steps=5000, decay_rate=0.98)
    return TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(lr))


rng_key = random.PRNGKey(42)
rng_key, init_key = random.split(rng_key)
state = create_state(init_key)
n_params = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
print("trainable parameters:", n_params)

# %% [markdown]
# ## The loss and the training step
#
# The loss is the mean squared misfit at the measurements,
# $\mathcal{J}_d(\theta) = \frac{1}{N_d}\sum_i \big(u_\theta(x_i) - u_i\big)^2$.
# Accuracy is measured separately, by the relative $L^2$ error against the true
# function on the fine grid; the network never sees that grid.

# %%
@jit
def train_step(state, batch):
    def loss_fn(params):
        u_pred = vmap(state.apply_fn, (None, 0))(params, batch["x"])
        return jnp.mean((u_pred - batch["u"]) ** 2)

    loss, grads = value_and_grad(loss_fn)(state.params)
    return loss, state.apply_gradients(grads=grads)


@jit
def rel_l2_error(params, x, u):
    u_pred = vmap(model.apply, (None, 0))(params, x)
    return jnp.linalg.norm(u_pred - u) / jnp.linalg.norm(u)


def train(state, x_meas, u_meas, num_steps, log_every=100):
    """Run the training loop; return the final state and the logged history."""
    batch = {"x": jnp.asarray(x_meas), "u": jnp.asarray(u_meas)}
    log = {"step": [], "loss": [], "error": []}
    for step in range(num_steps):
        loss, state = train_step(state, batch)
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["loss"].append(float(loss))
            log["error"].append(float(rel_l2_error(state.params, x, u_true)))
    return state, log


# %% [markdown]
# ## Training

# %%
t0 = time.perf_counter()
state, log = train(state, x_meas, u_meas, NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.1f} s")
print(f"final loss (misfit at the 8 measurements): {log['loss'][-1]:.2e}")
print(f"relative L2 error on [0, 6]:               {log['error'][-1]:.2f}")

# %% [markdown]
# ## Results
#
# The prediction passes through every measurement and misses the function in
# between.

# %%
u_pred = vmap(model.apply, (None, 0))(state.params, x)

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, label="true $u(x)$")
ax.plot(x, u_pred, "--", label="network")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.set_xlabel("$x$")
ax.legend(loc="upper right", ncols=3)
plt.show()

# %% [markdown]
# The two curves below are the heart of this notebook. The loss keeps falling, by
# many orders of magnitude, while the error stays near 1: a small loss says the
# network fits the **data**, not that it has learned the **function**.

# %%
fig, ax = plt.subplots(figsize=(6, 2.5))
ax.semilogy(log["step"], log["loss"], label="loss (misfit at measurements)")
ax.semilogy(log["step"], log["error"], label="relative $L^2$ error on $[0, 6]$")
ax.set_xlabel("training step")
ax.legend()
plt.show()

# %% [markdown]
# A relative error above 1 means the prediction is further from the truth than
# the zero function is. Training did not fail: the data are too sparse. Many
# functions pass through the 8 points, and the network picks one according to
# its own preferences, its *inductive bias*.
#
# ## Denser data
#
# Is the Nyquist rate enough? We train the same network, from the same initial
# parameters, on measurements with spacings from 0.8 down to 0.1, and record the
# final error for each.

# %%
spacings = [0.8, 0.6, 0.4, 0.3, 0.2, 0.1]
sweep_error, sweep_pred = [], {}
for spacing in spacings:
    xm = np.arange(0.0, 6.0, spacing)
    state_s, log_s = train(create_state(init_key), xm, u_true_fn(xm), NUM_STEPS)
    sweep_error.append(log_s["error"][-1])
    sweep_pred[spacing] = vmap(model.apply, (None, 0))(state_s.params, x)
    print(f"spacing {spacing:.1f} ({xm.size:2d} measurements): final loss {log_s['loss'][-1]:.1e}, "
          f"relative L2 error {sweep_error[-1]:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
axs[0].semilogy(spacings, sweep_error, "o-")
axs[0].axvline(np.pi / 6, color="gray", ls=":", label=r"Nyquist limit $\pi/6$")
axs[0].set_xlabel("measurement spacing")
axs[0].set_ylabel("relative $L^2$ error")
axs[0].invert_xaxis()
axs[0].legend()
axs[1].plot(x, u_true, color="k", lw=0.8, label="true $u(x)$")
for spacing in (0.4, 0.1):
    axs[1].plot(x, sweep_pred[spacing], "--", label=f"spacing {spacing}")
axs[1].set_xlabel("$x$")
axs[1].legend(loc="lower left", ncols=3)
plt.tight_layout()
plt.show()

# %% [markdown]
# Sampling above the Nyquist rate (spacing 0.4) is not enough: the error is still
# large. The Nyquist argument assumes the reconstruction is a band-limited
# sinusoid, and a $\tanh$ network is not restricted to those; between the points
# it is free to do whatever its inductive bias suggests. The error becomes small
# only when the measurements are dense, about ten per period at spacing 0.1.
#
# **What to take away.** With sparse data, fitting the measurements is easy and
# says little about the function between them. Dense data fixes that, but
# measurements are often expensive. The next notebook keeps the 8 sparse
# measurements and adds what we know about the physics instead.
#
# ## Try this
#
# 1. `np.arange(0, 6, spacing)` never places a measurement at $x = 6$, so the
#    network extrapolates near the right end. Use `np.linspace(0, 6, n)` instead
#    and see how much of the error came from there.
# 2. Add Gaussian noise with standard deviation 0.05 to the measurements at
#    spacing 0.1. Does the network fit the noise?
# 3. Make the network wider (64 or 128 neurons) at spacing 0.8. Does a larger
#    network help, or does it fit the 8 points just as well and stay as wrong?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "final_loss": log["loss"][-1],
    "rel_l2": log["error"][-1],
    "rel_l2_spacing04": sweep_error[spacings.index(0.4)],
    "rel_l2_spacing01": sweep_error[spacings.index(0.1)],
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "01_toy_supervised.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "01_toy_supervised.npz", x=x, u_true=u_true, u_pred=u_pred, x_meas=x_meas,
         step=log["step"], loss=log["loss"], error=log["error"], spacings=spacings, sweep_error=sweep_error,
         u_pred_04=sweep_pred[0.4], u_pred_01=sweep_pred[0.1])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
