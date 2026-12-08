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
# # 05 · An inverse problem: estimating $k^2$ from sensors
#
# *Companion notes, Section 7.6. Theory: Sections 5.2 and 5.4.*
#
# **What changes from notebook 04.** The equation is the same,
#
# $$\Delta u + k^2 u = q \quad \text{in } \Omega = [-1, 1]^2, \qquad u = 0 \quad \text{on } \partial\Omega,$$
#
# with the same forcing $q$, but now the coefficient $k^2$ is **unknown**. In
# exchange, the solution is measured at a few fixed **sensors** inside the
# domain. The PINN must find both the field $u$ and the number $k^2$ (the true
# value is 1).
#
# **What to look for.** Turning the forward solver into an inverse one takes a
# single change: $k^2$ becomes one more trainable parameter. We also act on the
# lesson of notebook 04, where most of the error came from the boundary
# penalty: here the boundary condition is built into the network exactly. Watch its value
# during training, and see how the estimate depends on how many sensors there
# are, where they are, and how noisy they are.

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
NUM_STEPS = 50 if QUICK else 40_000
LEGEND = {"loc": "center left", "bbox_to_anchor": (1.02, 0.5)}

# %% [markdown]
# ## The problem and the sensors
#
# The manufactured solution and forcing of notebook 04, built with the true
# value $k^2 = 1$. The network sees the forcing $q$, the boundary condition, and
# the readings of 64 sensors on a fixed $8 \times 8$ grid inside the domain. Unlike
# the collocation points, the sensors never move: they are instruments bolted to
# the plate.

# %%
K2_TRUE = 1.0
LB, UB = [-1.0, -1.0], [1.0, 1.0]


def u_true_fn(x, y):
    return (x + y) * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def laplacian(f, x, y):
    """u_xx + u_yy of a scalar function f(x, y), by nested automatic differentiation."""
    f_xx = grad(grad(f, argnums=0), argnums=0)(x, y)
    f_yy = grad(grad(f, argnums=1), argnums=1)(x, y)
    return f_xx + f_yy


def q_fn(x, y):
    return laplacian(u_true_fn, x, y) + K2_TRUE * u_true_fn(x, y)


def on_grid(f, xs, ys):
    """Evaluate f(x, y) on the tensor grid; result[j, i] = f(xs[i], ys[j]) (rows are y)."""
    return vmap(vmap(f, in_axes=(0, None)), in_axes=(None, 0))(xs, ys)


def sensor_grid(n, lo=-1.0, hi=1.0):
    """n x n sensors, evenly spaced strictly inside [lo, hi]^2, as flat arrays."""
    s = np.linspace(lo, hi, n + 2)[1:-1]
    X, Y = np.meshgrid(s, s)
    return X.ravel(), Y.ravel()


xs = jnp.linspace(-1.0, 1.0, 101)  # evaluation grid, used only to measure the error
ys = jnp.linspace(-1.0, 1.0, 101)
u_true = on_grid(u_true_fn, xs, ys)

x_sens, y_sens = sensor_grid(8)
u_sens = np.asarray(vmap(u_true_fn)(x_sens, y_sens))
print("number of sensors:", x_sens.size)

fig, ax = plt.subplots(figsize=(5, 3.4))
vmax = float(jnp.abs(u_true).max())
im = ax.contourf(xs, ys, u_true, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
fig.colorbar(im, ax=ax, shrink=0.8, label="$u$")
ax.plot(x_sens, y_sens, "k.", ms=4, label="sensors")
ax.set_aspect("equal")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.show()

# %% [markdown]
# ## The unknowns
#
# The network $\mathcal{N}$ is that of notebook 04, but the field is now
#
# $$u_\theta(x, y) = (1 - x^2)(1 - y^2)\,\mathcal{N}(x, y; \theta),$$
#
# which vanishes on the four edges whatever the weights are (Section 5.5). The
# boundary condition holds exactly, and the boundary term disappears from the
# loss.
#
# The trainable parameters are a dictionary with two entries: the network
# weights, and the number $k^2$, whose initial guess is drawn at random in
# $[0, 3)$. From the optimizer's point of view, $k^2$ is just one more entry of
# $\theta$ (Section 5.4).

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


model = Mlp(num_layers=4, layer_size=32, lb=LB, ub=UB)


def u_hard(net, x, y):
    """Field with the boundary condition built in: zero on the edges of [-1, 1]^2."""
    return (1.0 - x**2) * (1.0 - y**2) * model.apply(net, x, y)


def u_soft(net, x, y):
    """Plain network output, as in notebook 04 (boundary condition only through a penalty)."""
    return model.apply(net, x, y)


def init_params(key):
    net_key, k2_key = random.split(key)
    return {"net": model.init(net_key, 0.0, 0.0), "k2": random.uniform(k2_key, (), minval=0.0, maxval=3.0)}


rng_key = random.PRNGKey(42)
init_key, _ = random.split(rng_key)  # the same split train() makes below, so this is the guess it starts from
n_params = sum(p.size for p in jax.tree_util.tree_leaves(init_params(init_key)))
print("trainable parameters (network + k^2):", n_params)
print(f"initial guess for k^2: {float(init_params(init_key)['k2']):.2f}")

# %% [markdown]
# ## The loss
#
# Two terms: the **data term** at the sensors and the **residual term**, in
# which $k^2$ now appears as a parameter,
#
# $$\mathcal{J} = \lambda_d\,\mathcal{J}_d + \mathcal{J}_r, \qquad
# R = \Delta u_\theta + k^2 u_\theta - q, \qquad \lambda_d = 20 .$$
#
# The gradient of $\mathcal{J}$ with respect to $k^2$ comes out of the same
# `value_and_grad` call as the gradients with respect to the weights. So that we
# can compare with the approach of notebook 04, the code also supports the
# plain network with a boundary term $\lambda_b \mathcal{J}_b$, $\lambda_b = 20$.

# %%
LAMBDA_D, LAMBDA_B = 20.0, 20.0
BATCH = 256


@jit
def sample_batch(key):
    """256 random interior collocation points (reused on the edges when there is a boundary term)."""
    kx, ky = random.split(key)
    return {"x": random.uniform(kx, (BATCH,), minval=-1.0, maxval=1.0),
            "y": random.uniform(ky, (BATCH,), minval=-1.0, maxval=1.0)}


def make_train_step(u_fn, boundary_term):
    """Training step for the field u_fn(net, x, y), with or without a boundary term."""

    def residual(params, x, y):
        u = lambda x_, y_: u_fn(params["net"], x_, y_)
        return laplacian(u, x, y) + params["k2"] * u(x, y) - q_fn(x, y)

    def loss_terms(params, batch, sensors):
        net, x, y = params["net"], batch["x"], batch["y"]
        u_at_sensors = vmap(u_fn, in_axes=(None, 0, 0))(net, sensors["x"], sensors["y"])
        data_loss = jnp.mean((u_at_sensors - sensors["u"]) ** 2)
        res_loss = jnp.mean(vmap(residual, in_axes=(None, 0, 0))(params, x, y) ** 2)
        if not boundary_term:
            return data_loss, 0.0, res_loss
        u_edges = jnp.concatenate([
            vmap(u_fn, in_axes=(None, None, 0))(net, -1.0, y),  # west
            vmap(u_fn, in_axes=(None, None, 0))(net, 1.0, y),   # east
            vmap(u_fn, in_axes=(None, 0, None))(net, x, -1.0),  # south
            vmap(u_fn, in_axes=(None, 0, None))(net, x, 1.0),   # north
        ])
        return data_loss, jnp.mean(u_edges**2), res_loss

    @jit
    def train_step(state, batch, sensors):
        def loss_fn(params):
            data_loss, bc_loss, res_loss = loss_terms(params, batch, sensors)
            # has_aux: loss_fn returns (the number to differentiate, extra values to log)
            return LAMBDA_D * data_loss + LAMBDA_B * bc_loss + res_loss, (data_loss, bc_loss, res_loss)

        (_, (data_loss, bc_loss, res_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), {"data": data_loss, "bc": bc_loss, "res": res_loss}

    @jit
    def rel_l2_error(params):
        u_pred = on_grid(lambda x, y: u_fn(params["net"], x, y), xs, ys)
        return jnp.linalg.norm(u_pred - u_true) / jnp.linalg.norm(u_true)

    return train_step, rel_l2_error


# %% [markdown]
# ## Training
#
# As in notebook 04, the learning rate decays to almost zero over the run
# (cosine schedule). The training function takes the sensors as an argument, so
# we can reuse it below with other sensor layouts.

# %%
def train(key, sensors, num_steps, u_fn=u_hard, boundary_term=False, log_every=100):
    """Train from initialization `key` with the given sensors; return the final state and the history."""
    train_step, rel_l2_error = make_train_step(u_fn, boundary_term)
    init_key, sample_key = random.split(key)
    lr = optax.cosine_decay_schedule(init_value=1e-3, decay_steps=num_steps, alpha=1e-3)
    state = TrainState.create(apply_fn=model.apply, params=init_params(init_key), tx=optax.adam(lr))
    sensors = {k: jnp.asarray(v) for k, v in sensors.items()}
    log = {"step": [], "data": [], "res": [], "error": [], "k2": []}
    for step in range(num_steps):
        sample_key, k = random.split(sample_key)
        state, losses = train_step(state, sample_batch(k), sensors)
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["data"].append(float(losses["data"]))
            log["res"].append(float(losses["res"]))
            log["error"].append(float(rel_l2_error(state.params)))
            log["k2"].append(float(state.params["k2"]))
    return state, log


sensors = {"x": x_sens, "y": y_sens, "u": u_sens}
t0 = time.perf_counter()
state, log = train(rng_key, sensors, NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.0f} s")
print(f"estimated k^2 = {log['k2'][-1]:.4f} (true value {K2_TRUE}), relative L2 error of u: {log['error'][-1]:.2e}")

# %% [markdown]
# ## Results

# %%
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
axs[0].plot(log["step"], log["k2"], label="estimated $k^2$")
axs[0].axhline(K2_TRUE, color="k", ls=":", label="true value")
axs[0].set_ylabel("$k^2$")
axs[0].legend(**LEGEND)
axs[1].semilogy(log["step"], log["data"], label=r"data loss $\mathcal{J}_d$")
axs[1].semilogy(log["step"], log["res"], label=r"residual loss $\mathcal{J}_r$")
axs[1].semilogy(log["step"], log["error"], label="relative $L^2$ error")
axs[1].set_xlabel("training step")
axs[1].legend(**LEGEND)
plt.show()

# %% [markdown]
# The estimate moves from its initial guess to within about 1% of the true value,
# and the field is recovered at the same time. Note what made this possible: for every value of $k^2$ the equation and the
# boundary condition determine *some* field $u$; only the sensor readings say
# which one is right. Without them, $k^2$ cannot be identified at all, since
# $u = 0$ on the boundary for every $k$.
#
# ## Why build in the boundary condition?
#
# Here is the same inverse problem solved the way notebook 04 solved the forward
# one: the plain network, with the boundary condition as a penalty term.

# %%
_, log_soft = train(rng_key, sensors, NUM_STEPS, u_fn=u_soft, boundary_term=True, log_every=NUM_STEPS)
print(f"boundary penalty: k^2 = {log_soft['k2'][-1]:.4f}, relative L2 error of u {log_soft['error'][-1]:.1e}")
print(f"exact boundary:   k^2 = {log['k2'][-1]:.4f}, relative L2 error of u {log['error'][-1]:.1e}")

# %% [markdown]
# With the penalty, the field is off by a couple of percent near the boundary,
# as in notebook 04, and $k^2$ absorbs part of that error: the estimate is
# biased. An error in the forward model becomes an error in the inferred
# parameter. That is why the inverse problem deserves the more accurate
# formulation. (With 120,000 steps the penalty version also reaches
# $k^2 \approx 0.99$, at three times the cost.)
#
# ## Which sensors?
#
# An estimate is only as good as the measurements behind it. We retrain with
# three other layouts: the same 64 sensors with 5% noise added to their
# readings, a coarse $3 \times 3$ grid, and 9 sensors crowded into one corner of
# the plate.

# %%
noise_key = random.PRNGKey(7)
x9, y9 = sensor_grid(3)
xc, yc = sensor_grid(3, lo=0.5, hi=0.9)
layouts = {
    "8x8": sensors,
    "8x8, 5% noise": {"x": x_sens, "y": y_sens,
                      "u": u_sens + 0.05 * np.abs(u_sens).max() * np.asarray(random.normal(noise_key, u_sens.shape))},
    "3x3": {"x": x9, "y": y9, "u": np.asarray(vmap(u_true_fn)(x9, y9))},
    "3x3 in a corner": {"x": xc, "y": yc, "u": np.asarray(vmap(u_true_fn)(xc, yc))},
}
layout_results = {"8x8": (log["k2"][-1], log["error"][-1])}
for name, layout in list(layouts.items())[1:]:
    _, lg = train(rng_key, layout, NUM_STEPS, log_every=NUM_STEPS)
    layout_results[name] = (lg["k2"][-1], lg["error"][-1])
for name, (k2, err) in layout_results.items():
    print(f"{name:18s}: k^2 = {k2:.4f} (error {abs(k2 - K2_TRUE):.1e}), relative L2 error of u {err:.1e}")

fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
for ax, (name, layout) in zip(axs, layouts.items()):
    ax.contourf(xs, ys, u_true, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.plot(layout["x"], layout["y"], "k.", ms=4)
    ax.set_title(f"{name}\n$k^2$ = {layout_results[name][0]:.3f}", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

# %% [markdown]
# With exact readings, the number and placement of the sensors hardly matter
# here: even 9 sensors crowded into one corner give $k^2$ within about 1%. The
# equation does most of the work. For each value of $k^2$ it allows exactly one
# field, and a handful of exact readings are enough to tell which value fits.
# The small remaining bias is about the same for every layout, so it comes from
# the approximate solution rather than from the sensors.
#
# Noise is a different matter: with 5% noise the field error grows several times,
# and $k^2$ absorbs part of the misfit. Real sensors are noisy, and then their
# number does matter (item 2 of "Try this").
#
# **What to take away.** In a PINN, an unknown coefficient is just one more
# trainable parameter, and the same loss and the same optimizer recover it
# together with the field. Whether it *can* be recovered is decided by the data:
# the sensors must carry information that the equation and the boundary
# condition alone do not.
#
# ## Try this
#
# 1. Remove the sensors altogether ($\lambda_d = 0$). What does the optimizer do
#    with $k^2$?
# 2. Repeat the noisy run with 1% and 10% noise, with several noise draws, and
#    with the $3 \times 3$ grid instead of $8 \times 8$. How does the error in
#    $k^2$ depend on the noise level and on the number of sensors?
# 3. Make the problem harder: build $q$ with $k^2 = 10$ (`K2_TRUE`) and start the
#    guess in $[0, 3)$. Is the estimate still found?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "n_sensors": int(x_sens.size),
    "k2_init": float(init_params(init_key)["k2"]),
    "k2_final": log["k2"][-1],
    "rel_l2": log["error"][-1],
    "k2_soft": log_soft["k2"][-1],
    "rel_l2_soft": log_soft["error"][-1],
}
for name, key in (("8x8, 5% noise", "noise"), ("3x3", "coarse"), ("3x3 in a corner", "corner")):
    results[f"k2_{key}"] = float(layout_results[name][0])
    results[f"rel_l2_{key}"] = float(layout_results[name][1])
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "05_helmholtz_inverse.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "05_helmholtz_inverse.npz", step=log["step"], k2=log["k2"], error=log["error"],
         data=log["data"], res=log["res"], x_sens=x_sens, y_sens=y_sens)
for k, v in results.items():
    print(f"RESULT {k} = {v}")
