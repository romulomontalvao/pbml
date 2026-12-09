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
# # 04 · A complete PINN: the 2D Helmholtz equation
#
# *Companion notes, Section 7.5. Theory: Sections 5.1 to 5.5.*
#
# **What changes from notebook 03.** Everything so far was one-dimensional and
# first order, with measurements inside the domain. Now we solve a genuine
# boundary value problem: a second-order PDE in two dimensions, with boundary conditions
# and **no data at all**,
#
# $$\Delta u + k^2 u = q \quad \text{in } \Omega = [-1, 1]^2, \qquad
# u = 0 \quad \text{on } \partial\Omega, \qquad k = 1 .$$
#
# Three things are new: second derivatives in two variables, collocation points
# drawn at random at every step, and a boundary term in the loss.
#
# **What to look for.** The network learns the solution from the equation and
# the boundary condition only, to an accuracy of a few percent. Notice where the
# remaining error sits.
#
# The example is taken from Jagtap, Kawaguchi and Karniadakis (2020),
# [arXiv:1906.01170](https://arxiv.org/abs/1906.01170).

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
# ## The problem: a manufactured solution
#
# To measure the error we need the exact solution, so we *manufacture* one, as
# one does to verify a CFD or finite-element code: choose
#
# $$u(x, y) = (x + y)\,\sin(\pi x)\,\sin(\pi y),$$
#
# which vanishes on the boundary, and define the forcing as whatever makes it a
# solution, $q = \Delta u + k^2 u$. Automatic differentiation computes $q$ for
# us, so there is no formula to derive or mistype. The network only ever sees
# $q$ and the boundary condition.
#
# Is the problem well posed? The operator $-\Delta$ with $u = 0$ on the boundary
# of $[-1, 1]^2$ has eigenvalues $\frac{\pi^2}{4}(m^2 + n^2)$, $m, n \ge 1$, the
# smallest being $\pi^2/2 \approx 4.93$. With $k^2 = 1$ below it, the problem has
# exactly one solution, and it depends continuously on $q$.

# %%
K = 1.0
LB, UB = [-1.0, -1.0], [1.0, 1.0]


def u_true_fn(x, y):
    return (x + y) * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def laplacian(f, x, y):
    """u_xx + u_yy of a scalar function f(x, y), by nested automatic differentiation.

    f takes two scalars and returns a scalar, so grad applies directly; vmap supplies the batch.
    Each second derivative costs about two extra passes through f: this is where training time goes.
    """
    f_xx = grad(grad(f, argnums=0), argnums=0)(x, y)
    f_yy = grad(grad(f, argnums=1), argnums=1)(x, y)
    return f_xx + f_yy


def q_fn(x, y):
    return laplacian(u_true_fn, x, y) + K**2 * u_true_fn(x, y)


def on_grid(f, xs, ys):
    """Evaluate f(x, y) on the tensor grid; result[j, i] = f(xs[i], ys[j]).

    Same as f(X, Y) with X, Y = np.meshgrid(xs, ys): the inner vmap runs over x (columns),
    the outer over y (rows), the layout contourf expects.
    """
    return vmap(vmap(f, in_axes=(0, None)), in_axes=(None, 0))(xs, ys)


xs = jnp.linspace(-1.0, 1.0, 101)  # evaluation grid, used only to measure the error
ys = jnp.linspace(-1.0, 1.0, 101)
u_true = on_grid(u_true_fn, xs, ys)
q_grid = on_grid(q_fn, xs, ys)
edges = np.r_[u_true[0], u_true[-1], u_true[:, 0], u_true[:, -1]]
print(f"largest |u| on the boundary: {np.abs(edges).max():.1e}")  # zero up to rounding

fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, field, title in ((axs[0], u_true, "solution $u(x, y)$"), (axs[1], q_grid, "forcing $q(x, y)$")):
    vmax = float(jnp.abs(field).max())
    im = ax.contourf(xs, ys, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

# %% [markdown]
# ## The network
#
# The plain $\tanh$ network of notebooks 01 to 03, now with two inputs
# $(x, y)$, already in $[-1, 1]$, and 4 hidden layers of 32 neurons instead of 2.
# The solution is smooth, so no Fourier features are needed.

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

rng_key = random.PRNGKey(42)
rng_key, init_key = random.split(rng_key)
n_params = sum(p.size for p in jax.tree_util.tree_leaves(model.init(init_key, 0.0, 0.0)))
print("trainable parameters:", n_params)

# %% [markdown]
# ## Random collocation points
#
# Instead of a fixed set of collocation points, every training step draws 256
# fresh points uniformly in $\Omega$. The residual term of each step is then a
# Monte Carlo estimate of the mean squared residual over the domain,
#
# $$\frac{1}{N_r}\sum_{j=1}^{N_r} R(x_j, y_j)^2 \;\approx\; \frac{1}{|\Omega|}\int_\Omega R^2 \, dx\, dy$$
#
# (Section 5.2), and because the points change, no part of the domain is
# systematically missed. A fixed set of points, by contrast, can be fitted
# well while the residual between them stays large.
#
# For the boundary we reuse the same random coordinates: the west and east edges
# take the $y$ values, the south and north edges the $x$ values. That gives
# $4 \times 256$ boundary points per step, uniformly spread along each edge.

# %%
BATCH = 256


@jit
def sample_batch(key):
    """256 random interior points (x, y); loss_terms reuses them on the four edges."""
    kx, ky = random.split(key)
    return {"x": random.uniform(kx, (BATCH,), minval=-1.0, maxval=1.0),
            "y": random.uniform(ky, (BATCH,), minval=-1.0, maxval=1.0)}


rng_key, sample_key = random.split(rng_key)
example = sample_batch(sample_key)
ones = np.ones(BATCH)
x_edges = np.r_[-ones, ones, example["x"], example["x"]]  # west, east, south, north
y_edges = np.r_[example["y"], example["y"], -ones, ones]
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(example["x"], example["y"], ".", ms=3, label="collocation points")
ax.plot(x_edges, y_edges, ".", ms=3, color="C3", label="boundary points")
ax.set_aspect("equal")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("one training batch")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# ## The loss
#
# The residual is $R = \Delta u_\theta + k^2 u_\theta - q$, with the Laplacian
# obtained by nesting `grad` twice in each variable: the most expensive step in
# the pipeline of Section 5.3. The boundary condition enters as a penalty, the
# **boundary term** $\mathcal{J}_b$, and the loss is
#
# $$\mathcal{J} = \lambda_b\,\mathcal{J}_b + \mathcal{J}_r, \qquad
# \mathcal{J}_b = \text{mean of } u_\theta^2 \text{ on the four edges},$$
#
# with $\lambda_b = 20$, the value of the original example (untuned; notebook 02
# showed how to question such a choice).

# %%
LAMBDA_B = 20.0


def residual(params, x, y):
    u = lambda x_, y_: model.apply(params, x_, y_)
    return laplacian(u, x, y) + K**2 * u(x, y) - q_fn(x, y)


def loss_terms(params, batch):
    x, y = batch["x"], batch["y"]
    r = vmap(residual, in_axes=(None, 0, 0))(params, x, y)
    u_edges = jnp.concatenate([
        vmap(model.apply, in_axes=(None, None, 0))(params, -1.0, y),  # west
        vmap(model.apply, in_axes=(None, None, 0))(params, 1.0, y),   # east
        vmap(model.apply, in_axes=(None, 0, None))(params, x, -1.0),  # south
        vmap(model.apply, in_axes=(None, 0, None))(params, x, 1.0),   # north
    ])
    return jnp.mean(u_edges**2), jnp.mean(r**2)


@jit
def train_step(state, batch):
    def loss_fn(params):
        bc_loss, res_loss = loss_terms(params, batch)
        # has_aux: loss_fn returns (the number to differentiate, extra values to log)
        return LAMBDA_B * bc_loss + res_loss, (bc_loss, res_loss)

    (_, (bc_loss, res_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), {"bc": bc_loss, "res": res_loss}


@jit
def rel_l2_error(params):
    u_pred = on_grid(lambda x, y: model.apply(params, x, y), xs, ys)
    return jnp.linalg.norm(u_pred - u_true) / jnp.linalg.norm(u_true)


# %% [markdown]
# ## Training
#
# One change from the earlier notebooks: the learning rate now decays to almost
# zero over the run (a cosine schedule). The slow exponential decay used so far
# leaves the rate at $0.9 \times 10^{-3}$ after 20,000 steps; with random
# collocation points, every step then follows a noisy gradient with a sizable
# step, and the error keeps fluctuating noticeably until the end. Letting the
# step size shrink lets the parameters settle.

# %%
def train(key, num_steps, log_every=100):
    """Train from initialization `key`; return the final state and the history."""
    init_key, sample_key = random.split(key)
    lr = optax.cosine_decay_schedule(init_value=1e-3, decay_steps=num_steps, alpha=1e-3)
    state = TrainState.create(apply_fn=model.apply, params=model.init(init_key, 0.0, 0.0), tx=optax.adam(lr))
    log = {"step": [], "bc": [], "res": [], "error": []}
    for step in range(num_steps):
        sample_key, k = random.split(sample_key)
        state, losses = train_step(state, sample_batch(k))
        if step % log_every == 0 or step == num_steps - 1:
            log["step"].append(step)
            log["bc"].append(float(losses["bc"]))
            log["res"].append(float(losses["res"]))
            log["error"].append(float(rel_l2_error(state.params)))
    return state, log


t0 = time.perf_counter()
state, log = train(rng_key, NUM_STEPS)
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.0f} s; relative L2 error {log['error'][-1]:.2e}")

# %% [markdown]
# How much of that number is luck? We repeat the training from two other
# initializations (and other collocation points).

# %%
seed_errors = [log["error"][-1]]
for key in random.split(random.PRNGKey(0), 0 if QUICK else 2):
    seed_errors.append(train(key, NUM_STEPS, log_every=NUM_STEPS)[1]["error"][-1])
print("final errors over initializations: " + ", ".join(f"{e:.2e}" for e in seed_errors))

# %% [markdown]
# ## Results

# %%
u_pred = on_grid(lambda x, y: model.apply(state.params, x, y), xs, ys)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
vmax = float(jnp.abs(u_true).max())
for ax, field, title in ((axs[0], u_true, "exact $u$"), (axs[1], u_pred, r"PINN $u_\theta$")):
    im = ax.contourf(xs, ys, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
err = u_pred - u_true  # signed error: white where it is zero, as in the solution plots
emax = float(jnp.abs(err).max())
im = axs[2].contourf(xs, ys, err, levels=64, cmap="RdBu_r", vmin=-emax, vmax=emax)
fig.colorbar(im, ax=axs[2], shrink=0.8, format="%.0e")
axs[2].set_title(r"error $u_\theta - u$")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.semilogy(log["step"], log["bc"], label=r"boundary loss $\mathcal{J}_b$")
ax.semilogy(log["step"], log["res"], label=r"residual loss $\mathcal{J}_r$")
ax.semilogy(log["step"], log["error"], label="relative $L^2$ error")
ax.set_xlabel("training step")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# The loss terms stay noisy to the end, because each step evaluates them on a
# different random batch: they are estimates, not exact integrals. The error,
# computed on the fixed grid, settles as the learning rate decays.
#
# Where is the error? Compare the error map with the boundary: the network is
# not exactly zero there, and the boundary values it misses are of the same size
# as the error inside. The penalty enforces the boundary condition only
# approximately.

# %%
u_edges_pred = np.r_[u_pred[0], u_pred[-1], u_pred[:, 0], u_pred[:, -1]]
print(f"largest |u_theta| on the boundary: {np.abs(u_edges_pred).max():.1e}")
print(f"largest |u_theta - u| in the domain: {float(jnp.abs(u_pred - u_true).max()):.1e}")

# %% [markdown]
# **What to take away.** A PINN needs no solution data: the residual at random
# collocation points and a boundary term define the loss. The boundary
# condition is then enforced only approximately, and its weight is one more
# choice to make. The next notebook turns the problem around: the solution is
# measured at a few sensors, and the unknown is the coefficient $k^2$.
#
# ## Try this
#
# 1. Impose the boundary condition exactly with
#    $u_\theta = (1 - x^2)(1 - y^2)\,\mathcal{N}(x, y; \theta)$, drop
#    $\mathcal{J}_b$ (Section 5.5), and compare with the penalty version for
#    $\lambda_b$ = 1, 20 and 100.
# 2. After the Adam phase, continue with a few hundred steps of L-BFGS
#    (`optax.lbfgs`) on a *fixed* set of at least 2,000 collocation points (fewer
#    points will be overfitted). The line search needs the loss value:
#    see `optax.value_and_grad_from_state` in the Optax documentation.
# 3. Raise $k$ to 4 or 6; `q_fn` follows automatically. Avoid
#    $k^2 = \frac{\pi^2}{4}(m^2 + n^2)$ (for example $k = \pi/\sqrt{2}$): there the
#    problem has no unique solution; $k = 5$, 7 and 8 are all within 0.4 of one.
#    Note that only the operator changes; the solution is the same smooth
#    function.

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "rel_l2": log["error"][-1],
    "rel_l2_seed_median": float(np.median(seed_errors)),
    "rel_l2_seed_min": float(np.min(seed_errors)),
    "rel_l2_seed_max": float(np.max(seed_errors)),
    "max_abs_boundary": float(np.abs(u_edges_pred).max()),
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "04_helmholtz_forward.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "04_helmholtz_forward.npz", xs=xs, ys=ys, u_true=u_true, u_pred=u_pred, q=q_grid,
         step=log["step"], bc=log["bc"], res=log["res"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
