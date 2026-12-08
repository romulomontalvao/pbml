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
# *Companion notes, Section 7.4. Theory: Section 5.5 (spectral bias).*
#
# **What changes from notebook 02.** The same physics-informed setup, but the
# function now oscillates five times faster: $u(x) = \sin(30x)$ on $[0, 6]$, with
# the equation
#
# $$\frac{du}{dx} = 30\cos(30x)$$
#
# and the same 8 measurements. We train two networks with the same budget: the
# plain network of notebook 02, and one whose input first passes through a
# **Fourier feature embedding**.
#
# **What to look for.** The plain network matches the 8 measurements quickly but
# struggles to produce the oscillation the equation asks for. This is *spectral
# bias*: networks learn low frequencies first and high frequencies slowly. The
# embedding hands the network oscillating functions of its input from the start.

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
SMOKE = os.environ.get("PBML_SMOKE") == "1"  # short runs for the automatic tests
NUM_STEPS = 50 if SMOKE else 20_000

# %% [markdown]
# ## The problem
#
# One period of $\sin(30x)$ is $2\pi/30 \approx 0.21$, so $[0, 6]$ holds about 29
# periods. The residual is checked at 201 evenly spaced collocation points, about
# 7 per period.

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
ax.legend(loc="upper right", ncols=2)
plt.show()

# %% [markdown]
# ## Two networks
#
# The plain network is the one of notebooks 01 and 02. The second one inserts a
# Fourier feature embedding (Tancik et al., 2020) after the input rescaling:
#
# $$\gamma(s) = \big[\cos(b_1 s), \ldots, \cos(b_{16} s),\ \sin(b_1 s), \ldots, \sin(b_{16} s)\big],$$
#
# where $s \in [-1, 1]$ is the rescaled input and the 16 frequencies $b_k$ are
# trainable, initialized from a normal distribution with standard deviation
# `fourier_scale`. The 32 features $\gamma(s)$ then go through the same two
# hidden layers.
#
# How large should the initial frequencies be? In the rescaled variable,
# $x = 3(s + 1)$, so $\sin(30x) = \sin(90 s + 90)$: the solution oscillates with
# angular frequency 90 in $s$. Frequencies drawn with a standard deviation of 1
# or 2 are far below that and must grow a lot during training. We use
# `fourier_scale = 10`, and test the choice at the end of the notebook.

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

# %% [markdown]
# ## Loss and training
#
# The loss is that of notebook 02, $\mathcal{J} = 20\,\mathcal{J}_d +
# \mathcal{J}_r$, with $R(x) = du_\theta/dx - 30\cos(30x)$. One function trains
# either network.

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
            data_loss, pde_loss = loss_terms(params)
            return LAMBDA_D * data_loss + LAMBDA_R * pde_loss, (data_loss, pde_loss)

        (_, (data_loss, pde_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), data_loss, pde_loss

    @jit
    def rel_l2_error(params):
        u_pred = vmap(model.apply, in_axes=(None, 0))(params, x)
        return jnp.linalg.norm(u_pred - u_true) / jnp.linalg.norm(u_true)

    lr = optax.exponential_decay(init_value=1e-3, transition_steps=5000, decay_rate=0.98)
    state = TrainState.create(apply_fn=model.apply, params=model.init(key, 0.0), tx=optax.adam(lr))
    log = {"step": [], "data": [], "pde": [], "error": []}
    for step in range(num_steps):
        state, data_loss, pde_loss = train_step(state)
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["data"].append(float(data_loss))
            log["pde"].append(float(pde_loss))
            log["error"].append(float(rel_l2_error(state.params)))
    return state.params, log


t0 = time.perf_counter()
params_plain, log_plain = train(plain, init_key, NUM_STEPS)
params_ff, log_ff = train(fourier, init_key, NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"both networks trained in {wall_time:.1f} s")
print(f"relative L2 error, plain network:   {log_plain['error'][-1]:.2e}")
print(f"relative L2 error, Fourier network: {log_ff['error'][-1]:.2e}")

# %% [markdown]
# ## Results

# %%
u_plain = vmap(plain.apply, in_axes=(None, 0))(params_plain, x)
u_ff = vmap(fourier.apply, in_axes=(None, 0))(params_ff, x)
zoom = x <= 1.5

fig, axs = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
for ax, u_pred, name in ((axs[0], u_plain, "plain network"), (axs[1], u_ff, "Fourier network")):
    ax.plot(x[zoom], u_true[zoom], color="k", lw=0.8, label="true $u(x)$")
    ax.plot(x[zoom], u_pred[zoom], "--", label=name)
    ax.legend(loc="upper right", ncols=2)
axs[1].set_xlabel("$x$ (first quarter of the interval)")
plt.tight_layout()
plt.show()

# %% [markdown]
# The training histories show where the difficulty lies. For both networks the
# data loss drops within a few hundred steps: matching 8 numbers is easy. The
# residual loss is what tells them apart.

# %%
fig, axs = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for ax, log, name in ((axs[0], log_plain, "plain network"), (axs[1], log_ff, "Fourier network")):
    ax.semilogy(log["step"], log["data"], label=r"data loss $\mathcal{J}_d$")
    ax.semilogy(log["step"], log["pde"], label=r"residual loss $\mathcal{J}_r$")
    ax.semilogy(log["step"], log["error"], label="relative $L^2$ error")
    ax.set_xlabel("training step")
    ax.set_title(name)
axs[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Choosing the scale
#
# The embedding adds one hyperparameter, `fourier_scale`. We train the Fourier
# network with five scales, each from three different initializations, and
# record the final error.

# %%
scales = [1.0, 2.0, 5.0, 10.0, 20.0]
scale_seeds = random.split(random.PRNGKey(0), 1 if SMOKE else 3)
scale_errors = []
for scale in scales:
    m = Mlp(num_layers=2, layer_size=32, lb=[0.0], ub=[6.0], fourier_scale=scale)
    errs = [train(m, k, NUM_STEPS, log_every=NUM_STEPS)[1]["error"][-1] for k in scale_seeds]
    scale_errors.append(errs)
    print(f"fourier_scale = {scale:4.0f}: final errors " + ", ".join(f"{e:.1e}" for e in errs))

fig, ax = plt.subplots(figsize=(4.5, 3))
for i, scale in enumerate(scales):
    ax.semilogy([scale] * len(scale_errors[i]), scale_errors[i], "o", color="C0", alpha=0.7)
ax.semilogy(scales, [np.median(e) for e in scale_errors], "-", color="C0", label="median of 3 runs")
ax.set_xscale("log")
ax.set_xlabel("fourier_scale")
ax.set_ylabel("relative $L^2$ error")
ax.legend()
plt.show()

# %% [markdown]
# With a scale of 1 or 2 most runs stay inaccurate: the initial frequencies are
# too low, and training raises them only slowly, which is spectral bias again,
# one level up. Once the scale is comparable to the frequency content of the
# solution, every run succeeds. A sensible rule is to estimate the highest
# frequency you expect in the rescaled variable and pick a scale of that order or
# a few times smaller.
#
# **What to take away.** A plain $\tanh$ network represents slowly varying
# functions easily and fast oscillations only with difficulty, so training
# reduces the residual slowly when the solution oscillates. Embedding the input
# in sines and cosines puts oscillating functions within easy reach, provided
# the embedding's frequencies are of the right order.
#
# ## Try this
#
# 1. Push `fourier_scale` to 50 and 100. Does the error keep improving, or does
#    the fit become noisy between the collocation points?
# 2. Make the frequencies $b_k$ fixed instead of trainable (wrap `B` in
#    `jax.lax.stop_gradient`). Does training them matter at scale 2? At scale 10?
# 3. Return to $\omega = 6$ (notebook 02) with the Fourier network. Does the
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
    "final_pde_loss_ff": log_ff["pde"][-1],
    "final_pde_loss_noff": log_plain["pde"][-1],
    "fourier_scale": FOURIER_SCALE,
}
for scale, errs in zip(scales, scale_errors):
    results[f"scale_{int(scale)}_median"] = float(np.median(errs))
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "03_toy_fourier_features.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "03_toy_fourier_features.npz", x=x, u_true=u_true, u_plain=u_plain, u_ff=u_ff,
         step=log_ff["step"], error_ff=log_ff["error"], error_plain=log_plain["error"],
         pde_ff=log_ff["pde"], pde_plain=log_plain["pde"], data_ff=log_ff["data"], data_plain=log_plain["data"],
         scales=scales, scale_errors=np.array(scale_errors))
for k, v in results.items():
    print(f"RESULT {k} = {v}")
