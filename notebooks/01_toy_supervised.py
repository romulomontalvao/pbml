# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · Supervised regression: learning a function from data alone
#
# *Companion notes, Section 7.2. Theory: Section 4.2 and Check Question 4(a),
# which asks what is left of a PINN once the differential equation is removed
# from the loss: ordinary regression.*
#
# **The setting.** A system behaves as $u(x) = \sin(6x)$ on $[0, 6]$, but we do
# not know that. All we have are 8 measurements of $u$, taken every 0.8 units of
# $x$. We fit a small neural network to them by plain regression: no physics
# yet.
#
# **What to look for.** The network will match the 8 measurements almost exactly
# and still be wrong almost everywhere else. Two quantities are logged during
# training: the loss (the misfit at the measurements) and the error against the
# true function on the whole interval.
#
# The example is taken from Bu and Karpatne (2021),
# [arXiv:2101.08366](https://arxiv.org/abs/2101.08366).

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
from jax import jit, random, value_and_grad, vmap
from scipy.interpolate import CubicSpline

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "figure.constrained_layout.use": True})  # larger inline figures
SMOKE = os.environ.get("PBML_SMOKE") == "1"  # short runs for the automatic tests
NUM_STEPS = 50 if SMOKE else 20_000

# %% [markdown]
# ## The problem
#
# The true function and the measurements. The period of $\sin(6x)$ is
# $\pi/3 \approx 1.05$, so a spacing of 0.8 gives fewer than two measurements
# per period. The sampling theorem asks for more than two per period, that is, a
# spacing $h < \pi/6 \approx 0.52$ (the *Nyquist spacing*). Spacing 0.8 is well
# above it.

# %%
def u_true_fn(x):
    return np.sin(6.0 * x)


x = np.linspace(0.0, 6.0, 1001)  # fine grid, used only to measure the error
u_true = u_true_fn(x)

x_meas = np.arange(0.0, 6.0, 0.8)  # 8 measurements: 0, 0.8, ..., 5.6
u_meas = u_true_fn(x_meas)
print("number of measurements:", x_meas.size)

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, label="true $u(x)$")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.set_xlabel("$x$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# ## The network
#
# A multilayer perceptron with 2 hidden layers of 32 neurons and $\tanh$
# activations, 1,153 parameters for 8 measurements. Its input is first rescaled
# from $[0, 6]$ to $[-1, 1]$. This is the class built at the end of notebook 00;
# it also accepts several scalar inputs, which the 2D notebooks need. The
# optimizer is Adam with a slowly decaying learning rate, as in notebook 00;
# those details do not matter for this notebook's lesson.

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
# ## The loss, the error and the training step
#
# The loss is the mean squared misfit at the measurements,
#
# $$\mathcal{J}_d(\theta) = \frac{1}{N_d}\sum_{i=1}^{N_d} \big(u_\theta(x_i) - u_i\big)^2 .$$
#
# Accuracy is measured separately, by the **relative $L^2$ error** against the
# true function on the 1,001 points $z_k$ of the fine grid,
#
# $$e = \frac{\big(\sum_k (u_\theta(z_k) - u(z_k))^2\big)^{1/2}}{\big(\sum_k u(z_k)^2\big)^{1/2}},$$
#
# a discrete approximation of $\|u_\theta - u\|_{L^2}/\|u\|_{L^2}$. Predicting
# zero everywhere gives $e = 1$. The network never sees the fine grid.

# %%
@jit
def train_step(state, batch):
    def loss_fn(params):
        u_pred = vmap(state.apply_fn, in_axes=(None, 0))(params, batch["x"])
        return jnp.mean((u_pred - batch["u"]) ** 2)

    loss, grads = value_and_grad(loss_fn)(state.params)
    return loss, state.apply_gradients(grads=grads)


@jit
def rel_l2_error(params, x, u):
    u_pred = vmap(model.apply, in_axes=(None, 0))(params, x)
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
# The two curves below are the heart of this notebook. The loss falls by many
# orders of magnitude while the error **rises**, from 1 (the untrained network
# outputs nearly zero) to about 1.4. A small loss says the network fits the
# **data**, not that it has learned the **function**.

# %%
fig, ax = plt.subplots(figsize=(6, 2.5))
ax.semilogy(log["step"], log["loss"], label="loss (misfit at measurements)")
ax.semilogy(log["step"], log["error"], label="relative $L^2$ error on $[0, 6]$")
ax.set_xlabel("training step")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# What did the network learn? Sampling $\sin(6x)$ every $h = 0.8$ cannot tell it
# apart from a slower sinusoid: since $6x_i$ and $(6 - 2\pi/h)\,x_i$ differ by a
# multiple of $2\pi$ at every measurement $x_i = 0.8\,i$, the 8 measurements are
# also exactly the samples of
#
# $$u_\text{alias}(x) = \sin\big((6 - 2\pi/0.8)\,x\big) = -\sin(1.854\,x).$$
#
# This is **aliasing**. The network prefers smooth, slowly varying functions (its
# *inductive bias*, the spectral bias of Section 5.5), and it finds the alias.

# %%
u_alias = -np.sin((2.0 * np.pi / 0.8 - 6.0) * x)
u_pred = vmap(model.apply, in_axes=(None, 0))(state.params, x)
err_vs_alias = float(np.linalg.norm(u_pred - u_alias) / np.linalg.norm(u_alias))
print(f"relative L2 distance between the network and the alias: {err_vs_alias:.2f}")

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, label="true $u(x)$")
ax.plot(x, u_alias, ":", color="gray", label=r"alias $-\sin(1.854x)$")
ax.plot(x, u_pred, "--", label="network")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.set_xlabel("$x$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# The network is close to the alias and unrelated to the true function. Two
# unrelated sinusoids of the same amplitude are about $\sqrt{2} \approx 1.41$
# apart in relative $L^2$ error, which is why the error ended near 1.4, above the
# value 1 of predicting zero. Training did not fail; the data are too sparse to
# single out $\sin(6x)$.
#
# ## Denser data
#
# Would sampling faster than the Nyquist rate be enough? To find out, we retrain
# the same network on measurements with spacings from 0.75 down to 0.1. Two
# changes make the comparison fair. The measurements now include both ends of
# the interval (`np.linspace`), so no part of $[0, 6]$ is extrapolated. And each
# spacing is trained from 5 different initializations, because a single run can
# be lucky or unlucky. A cubic spline through the same measurements serves as a
# classical baseline.

# %%
spacings = [0.75, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
n_seeds = 2 if SMOKE else 5
seed_keys = random.split(random.PRNGKey(0), n_seeds)
sweep = {"median": [], "min": [], "max": [], "spline": []}
sweep_pred = {}
for h in spacings:
    xm = np.linspace(0.0, 6.0, round(6.0 / h) + 1)
    um = u_true_fn(xm)
    errors = []
    for k, key in enumerate(seed_keys):
        state_s, log_s = train(create_state(key), xm, um, NUM_STEPS, log_every=NUM_STEPS)
        errors.append(log_s["error"][-1])
        if k == 0:
            sweep_pred[h] = vmap(model.apply, in_axes=(None, 0))(state_s.params, x)
    spline_err = float(np.linalg.norm(CubicSpline(xm, um)(x) - u_true) / np.linalg.norm(u_true))
    sweep["median"].append(float(np.median(errors)))
    sweep["min"].append(float(np.min(errors)))
    sweep["max"].append(float(np.max(errors)))
    sweep["spline"].append(spline_err)
    print(f"h = {h:.2f} ({xm.size:2d} measurements): network error median {np.median(errors):.3f} "
          f"(range {np.min(errors):.3f} to {np.max(errors):.3f}), cubic spline {spline_err:.3f}")

# %%
fig, axs = plt.subplots(2, 1, figsize=(6, 5))
med, lo, hi = (np.array(sweep[k]) for k in ("median", "min", "max"))
axs[0].errorbar(spacings, med, yerr=[med - lo, hi - med], fmt="o-", capsize=2, label="network (median, range)")
axs[0].semilogy(spacings, sweep["spline"], "s--", label="cubic spline")
axs[0].axvline(np.pi / 6, color="gray", ls=":", label=r"Nyquist spacing $\pi/6$")
axs[0].set_yscale("log")
axs[0].set_xlabel("measurement spacing $h$")
axs[0].set_ylabel("relative $L^2$ error")
axs[0].invert_xaxis()
axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
axs[1].plot(x, u_true, color="k", lw=0.8, label="true $u(x)$")
for h in (0.4, 0.1):
    axs[1].plot(x, sweep_pred[h], "--", label=f"network, $h$ = {h}")
axs[1].set_xlabel("$x$")
axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# Sampling just faster than the Nyquist rate is not enough: at $h = 0.5$ both
# the network and the spline are still about 70% wrong. The sampling theorem
# says that above that rate only one *band-limited* function (one with no
# frequencies above a maximum) passes through the measurements, and its
# reconstruction formula uses infinitely many of them. It is a condition for
# uniqueness, not a promise of accuracy from a few measurements on a finite
# interval, and a $\tanh$ network is not band-limited anyway.
#
# Both methods follow the familiar rule from finite differences and finite
# elements: a few percent of error needs some 5 to 10 points per wavelength
# ($h = 0.2$ gives about 5, $h = 0.1$ about 10). At coarse spacings the network
# does about as well as the spline; at fine spacings the spline is an order of
# magnitude more accurate. For interpolating clean data in one dimension, a
# classical method is hard to beat. The network earns its place when we add
# information a spline cannot use, such as a differential equation.
#
# The final *loss* values are not comparable across spacings (fitting 61 points
# exactly is harder than fitting 9), so only the error answers the question.
#
# **What to take away.** With sparse data, fitting the measurements is easy and
# says little about the function between them; the network fills the gaps with
# its own preferences. Dense data fix that, but measurements are often
# expensive. The next notebook keeps the 8 sparse measurements and adds what we
# know about the physics instead.
#
# ## Try this
#
# 1. Compute the alias frequency $|6 - 2\pi/h|$ for $h = 0.6$ and check, with a
#    plot, that the network trained at that spacing follows it.
# 2. Add Gaussian noise with standard deviation 0.05 to the measurements at
#    $h = 0.1$. Does the network fit the noise? Does the spline?
# 3. Make the network wider (64 or 128 neurons) at spacing 0.8. Does a larger
#    network help, or does it fit the 8 measurements just as well and remain
#    just as wrong between them?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "final_loss": log["loss"][-1],
    "rel_l2": log["error"][-1],
    "rel_l2_vs_alias": err_vs_alias,
}
for h in (0.4, 0.1):
    i = spacings.index(h)
    tag = f"h{round(10 * h):02d}"
    results.update({f"sweep_median_{tag}": sweep["median"][i], f"sweep_min_{tag}": sweep["min"][i],
                    f"sweep_max_{tag}": sweep["max"][i], f"spline_{tag}": sweep["spline"][i]})
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "01_toy_supervised.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "01_toy_supervised.npz", x=x, u_true=u_true, u_pred=u_pred, u_alias=u_alias, x_meas=x_meas,
         step=log["step"], loss=log["loss"], error=log["error"], spacings=spacings,
         **{f"sweep_{k}": v for k, v in sweep.items()}, u_pred_h04=sweep_pred[0.4], u_pred_h01=sweep_pred[0.1])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
