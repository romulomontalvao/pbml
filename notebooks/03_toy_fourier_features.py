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
# # 03 · High frequencies and Fourier features
#
# *Lecture notes, Section 7.4. Theory: Sections 5.5 (spectral bias) and 5.6.*
#
# **What changes from notebook 02.** We keep the physics-informed setup of
# notebook 02, but the function now oscillates five times faster:
# $u(x) = \sin(30x)$ on $[0, 6]$, with the equation
#
# $$\frac{du}{dx} = 30\cos(30x)$$
#
# and the same 8 measurements. We train two networks for the same number of
# steps: the plain network of notebook 02, and one whose input first passes
# through a **Fourier feature embedding**. We call the second one the *Fourier
# network*.
#
# **What to look for.** The plain network matches the 8 measurements quickly but
# struggles to produce the oscillation the equation asks for. This is *spectral
# bias* (Section 5.5): during training, a network fits the slowly varying part of
# a function quickly and the rapidly oscillating part very slowly. A $\tanh$
# network starts out smooth, and turning it into a function with 29 wiggles
# takes the optimizer a very long time. The embedding hands the network
# oscillating functions of its input from the start.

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
from typing import Optional, Sequence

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
# One period of $\sin(30x)$ is $2\pi/30 \approx 0.21$, so $[0, 6]$ holds about 29
# periods. The residual is checked at 201 evenly spaced collocation points, about
# 7 per period, within the 5 to 10 per wavelength that notebook 01 found
# necessary.
#
# The 8 measurements, on the other hand, are hopelessly aliased: at
# $x = 0.8k$ they read $\sin(24k)$, which says nothing about the frequency. As in
# notebook 02, their only real job is to fix the constant of integration; the
# frequency must come from the residual.

# %%
OMEGA = 30.0


def u_true_fn(x):
    return np.sin(OMEGA * x)


x = np.linspace(0.0, 6.0, 1001)  # fine grid, used only to measure the error
u_true = u_true_fn(x)
x_meas = np.arange(0.0, 6.0, 0.8)  # the same 8 measurements as before
u_meas = u_true_fn(x_meas)
x_col = np.linspace(0.0, 6.0, 201)  # collocation points

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(x, u_true, lw=0.8, label="true $u(x)$")
ax.plot(x_meas, u_meas, "o", color="C3", label="measurements")
ax.set_xlabel("$x$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# ## Two networks
#
# The plain network is that of notebooks 01 and 02; the Fourier network inserts a
# Fourier feature embedding (Tancik et al., 2020) after the input rescaling:
#
# $$\gamma(s) = \big[\cos(b_1 s), \ldots, \cos(b_{16} s),\ \sin(b_1 s), \ldots, \sin(b_{16} s)\big],$$
#
# where $s \in [-1, 1]$ is the rescaled input and the 16 frequencies $\omega_k$ are
# trainable, initialized from a normal distribution with standard deviation
# $\sigma$ (`fourier_scale` in the code). The 32 features $\gamma(s)$ then go
# through the same two hidden layers.
#
# How large should $\sigma$ be? The $\omega_k$ multiply $s$, not $x$, so we must
# compare them with the frequency of the solution *in $s$*. Since
# $x = 3(s + 1)$, $\sin(30x) = \sin(90 s + 90)$: angular frequency 90 in $s$ (the
# constant phase 90 does not matter). The hidden layers combine the features
# into sums and differences of their frequencies, so the $\omega_k$ need not reach 90
# themselves, but they must not be far too low. We use $\sigma = 10$ and test
# the choice at the end of the notebook.

# %%
class FourierFeatures(nn.Module):
    """[cos(B s), sin(B s)] with a trainable frequency matrix B ~ N(0, scale^2)."""

    num_features: int
    scale: float

    @nn.compact
    def __call__(self, s):
        B = self.param("B", nn.initializers.normal(self.scale), (s.shape[-1], self.num_features // 2))
        return jnp.concatenate([jnp.cos(s @ B), jnp.sin(s @ B)], axis=-1)


class Mlp(nn.Module):
    """Fully connected tanh network with an optional Fourier feature embedding."""

    num_layers: int
    layer_size: int
    lb: Sequence[float]
    ub: Sequence[float]
    out_dim: int = 1
    fourier_scale: Optional[float] = None  # None: no embedding

    @nn.compact
    def __call__(self, *inputs):
        lb, ub = jnp.asarray(self.lb), jnp.asarray(self.ub)
        h = 2.0 * (jnp.stack(inputs) - lb) / (ub - lb) - 1.0
        if self.fourier_scale is not None:
            h = FourierFeatures(num_features=self.layer_size, scale=self.fourier_scale)(h)
        for _ in range(self.num_layers):
            h = jnp.tanh(nn.Dense(self.layer_size, kernel_init=nn.initializers.glorot_normal())(h))
        out = nn.Dense(self.out_dim, kernel_init=nn.initializers.glorot_normal())(h)
        return out[0] if self.out_dim == 1 else out


plain = Mlp(num_layers=2, layer_size=32, lb=[0.0], ub=[6.0])
FOURIER_SCALE = 10.0
fourier = Mlp(num_layers=2, layer_size=32, lb=[0.0], ub=[6.0], fourier_scale=FOURIER_SCALE)


def n_params_of(model, key):
    return sum(p.size for p in jax.tree_util.tree_leaves(model.init(key, 0.0)))


rng_key = random.PRNGKey(42)
rng_key, init_key = random.split(rng_key)
n_params = n_params_of(fourier, init_key)
print("parameters, plain network:  ", n_params_of(plain, init_key))
print("parameters, Fourier network:", n_params)
# Most of the difference is the first hidden layer, which now receives 32 features instead of 1 input.

# %% [markdown]
# ## Loss and training
#
# The loss is that of notebook 02 with its original weights,
# $\mathcal{J} = 20\,\mathcal{J}_d + \mathcal{J}_r$, with
# $R(x) = du_\theta/dx - 30\cos(30x)$. One function trains either network.

# %%
LAMBDA_D, LAMBDA_R = 20.0, 1.0
batch = {"x_meas": jnp.asarray(x_meas), "u_meas": jnp.asarray(u_meas), "x_col": jnp.asarray(x_col)}


def train(model, key, num_steps, log_every=100):
    """Train `model` with the physics-informed loss; return its parameters and history."""

    def residual(params, x):
        return grad(model.apply, argnums=1)(params, x) - OMEGA * jnp.cos(OMEGA * x)

    def loss_terms(params):
        u_pred = vmap(model.apply, in_axes=(None, 0))(params, batch["x_meas"])
        r = vmap(residual, in_axes=(None, 0))(params, batch["x_col"])
        return jnp.mean((u_pred - batch["u_meas"]) ** 2), jnp.mean(r**2)

    @jit
    def train_step(state):
        def loss_fn(params):
            data_loss, res_loss = loss_terms(params)
            return LAMBDA_D * data_loss + LAMBDA_R * res_loss, (data_loss, res_loss)

        (_, (data_loss, res_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), data_loss, res_loss

    @jit
    def rel_l2_error(params):
        u_pred = vmap(model.apply, in_axes=(None, 0))(params, x)
        return jnp.linalg.norm(u_pred - u_true) / jnp.linalg.norm(u_true)

    lr = optax.exponential_decay(init_value=1e-3, transition_steps=5000, decay_rate=0.98)
    state = TrainState.create(apply_fn=model.apply, params=model.init(key, 0.0), tx=optax.adam(lr))
    log = {"step": [], "data": [], "res": [], "error": []}
    for step in range(num_steps):
        state, data_loss, res_loss = train_step(state)
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["data"].append(float(data_loss))
            log["res"].append(float(res_loss))
            log["error"].append(float(rel_l2_error(state.params)))
    return state.params, log


t0 = time.perf_counter()
params_plain, log_plain = train(plain, init_key, NUM_STEPS)
params_ff, log_ff = train(fourier, init_key, NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"both networks trained in {wall_time:.1f} s")
for name, log in (("plain network", log_plain), ("Fourier network", log_ff)):
    print(f"{name:16s}: relative L2 error {log['error'][-1]:.2e}, residual term {log['res'][-1]:.2e}")

# %% [markdown]
# For scale: a network that predicts $u = 0$ everywhere has relative error
# exactly 1 and residual term $\text{mean}\,(30\cos 30x)^2 = 450$. The plain
# network has done little better than that.
#
# Is the plain network simply too small? Here is a wider and deeper one,
# 4 hidden layers of 64 neurons, with several times more parameters than the
# Fourier network:

# %%
wide = Mlp(num_layers=4, layer_size=64, lb=[0.0], ub=[6.0])
n_params_wide = n_params_of(wide, init_key)
_, log_wide = train(wide, init_key, NUM_STEPS, log_every=NUM_STEPS)
print(f"plain 4x64 network ({n_params_wide} parameters): relative L2 error {log_wide['error'][-1]:.2e}")

# %% [markdown]
# Size helps a little, but the larger plain network is still far less accurate
# than the Fourier network, which has about a sixth of its parameters. The
# difficulty is not that a plain network *cannot* represent $\sin(30x)$; it is
# that gradient descent takes a very long time to get there.

# %% [markdown]
# ## Results

# %%
u_plain = vmap(plain.apply, in_axes=(None, 0))(params_plain, x)
u_ff = vmap(fourier.apply, in_axes=(None, 0))(params_ff, x)
zoom = x <= 1.5

fig, axs = plt.subplots(2, 1, figsize=(6, 4.5), sharex=True)
for ax, u_pred, name in ((axs[0], u_plain, "plain network"), (axs[1], u_ff, "Fourier network")):
    ax.plot(x[zoom], u_true[zoom], color="k", lw=0.8, label="true $u(x)$")
    ax.plot(x[zoom], u_pred[zoom], "--", label=name)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
axs[1].set_xlabel("$x$ (first quarter of the interval)")
plt.show()

# %% [markdown]
# The plain network stays close to a slowly varying curve; the Fourier network
# follows every oscillation. The training histories show where the difficulty
# lies. For both networks the data term drops within a few hundred steps:
# matching 8 numbers is easy. The residual term is what tells them apart.

# %%
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True, sharey=True)
for ax, log, name in ((axs[0], log_plain, "plain network"), (axs[1], log_ff, "Fourier network")):
    ax.semilogy(log["step"], log["data"], label=r"data loss $\mathcal{J}_d$")
    ax.semilogy(log["step"], log["res"], label=r"residual loss $\mathcal{J}_r$")
    ax.semilogy(log["step"], log["error"], label="relative $L^2$ error")
    ax.set_title(name)
axs[1].set_xlabel("training step")
axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# ## Choosing $\sigma$
#
# The embedding adds one hyperparameter, $\sigma$. We train the Fourier network
# with seven values, each from three different initializations, and record the
# final error. We also record how far the frequencies $\omega_k$ move during training.

# %%
scales = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
scale_seeds = random.split(random.PRNGKey(0), 1 if QUICK else 3)
scale_errors = []
for scale in scales:
    m = Mlp(num_layers=2, layer_size=32, lb=[0.0], ub=[6.0], fourier_scale=scale)
    errs = [train(m, k, NUM_STEPS, log_every=NUM_STEPS)[1]["error"][-1] for k in scale_seeds]
    scale_errors.append(errs)
    print(f"sigma = {scale:5.0f}: final errors " + ", ".join(f"{e:.1e}" for e in errs))

B_init = np.abs(np.asarray(fourier.init(init_key, 0.0)["params"]["FourierFeatures_0"]["B"]))
B_final = np.abs(np.asarray(params_ff["params"]["FourierFeatures_0"]["B"]))
print(f"\nsigma = {FOURIER_SCALE:.0f}, largest |omega_k|: {B_init.max():.1f} before training, {B_final.max():.1f} after")

fig, ax = plt.subplots(figsize=(4.5, 3))
for i, scale in enumerate(scales):
    ax.semilogy([scale] * len(scale_errors[i]), scale_errors[i], "o", color="C0", alpha=0.7)
ax.semilogy(scales, [np.median(e) for e in scale_errors], "-", color="C0", label="median of 3 runs")
ax.set_xscale("log")
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel("relative $L^2$ error")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# Three regimes appear.
#
# - **$\sigma$ too small (1 or 2).** The features vary too slowly, and the
#   network is back to the plain network's problem. Training the $\omega_k$ does not
#   rescue it: as the printout shows, they hardly move. Adam changes each
#   parameter by at most about the learning rate, $10^{-3}$, per step.
# - **$\sigma$ from about 5 to 20.** Every run succeeds. None of the initial
#   $\omega_k$ is anywhere near 90; the hidden layers build the oscillation by
#   combining features.
# - **$\sigma$ too large.** At 50 the error is already larger, and at 100 the fit
#   fails. Some features now oscillate faster than the 201 collocation points can
#   resolve, so the residual is small *at* the points but uncontrolled between
#   them: the aliasing of notebook 01 in a new guise.
#
# A practical rule for this problem: $\sigma$ about a tenth of the frequency of
# the solution in the rescaled variable, and always well below what the
# collocation points resolve.
#
# **What to take away.** A plain $\tanh$ network fits slowly varying functions
# quickly and fast oscillations only very slowly, and making it bigger does not
# help. Embedding the input in sines and cosines puts oscillating functions
# within easy reach, provided the embedding's frequencies are of the right
# order. Its scale is a new hyperparameter, to be chosen with the solution's
# frequency and the collocation spacing in mind. The next notebook leaves toy
# problems behind: a two-dimensional PDE with boundary conditions and no data
# at all.
#
# ## Try this
#
# 1. Freeze the frequencies: in `FourierFeatures.__call__`, replace `s @ B` by
#    `s @ jax.lax.stop_gradient(B)`. Does training them matter at $\sigma = 2$?
#    At $\sigma = 10$?
# 2. At $\sigma = 100$, double the number of collocation points. Does the noisy
#    fit go away?
# 3. Return to the $\sin(6x)$ of notebook 02 with the Fourier network. Does the
#    embedding help or hurt on a slowly varying solution?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "n_params_plain": int(n_params_of(plain, init_key)),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "rel_l2_ff": log_ff["error"][-1],
    "rel_l2_noff": log_plain["error"][-1],
    "final_res_loss_ff": log_ff["res"][-1],
    "final_res_loss_noff": log_plain["res"][-1],
    "fourier_scale": FOURIER_SCALE,
    "n_params_wide": int(n_params_wide),
    "rel_l2_wide": log_wide["error"][-1],
    "b_max_init": float(B_init.max()),
    "b_max_final": float(B_final.max()),
}
for scale, errs in zip(scales, scale_errors):
    results[f"scale_{int(scale)}_median"] = float(np.median(errs))
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "03_toy_fourier_features.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "03_toy_fourier_features.npz", x=x, u_true=u_true, u_plain=u_plain, u_ff=u_ff,
         step=log_ff["step"], error_ff=log_ff["error"], error_plain=log_plain["error"],
         res_ff=log_ff["res"], res_plain=log_plain["res"], data_ff=log_ff["data"], data_plain=log_plain["data"],
         scales=scales, scale_errors=np.array(scale_errors))
for k, v in results.items():
    print(f"RESULT {k} = {v}")
