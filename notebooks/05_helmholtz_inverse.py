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
# return, the solution is measured, as in notebooks 01 to 03, at a few fixed
# **sensors** inside the domain. The PINN must find both the field $u$ and the number $k^2$ (the true
# value is 1).
#
# **What to look for.** Turning the forward solver into an inverse one takes a
# single change: $k^2$ becomes one more trainable parameter. We also act on the
# lesson of notebook 04, where most of the error came from the boundary
# penalty: here the boundary condition is built into the field exactly. Watch
# the estimate of $k^2$ during training, and see how it depends on how many sensors there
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
# the collocation points, the sensors never move: they stand for instruments
# installed at fixed positions.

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
# which vanishes on the four edges for any weights (Section 5.5). The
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
# plain network with the boundary term (penalty) of notebook 04,
# $\lambda_b \mathcal{J}_b$ with $\lambda_b = 20$.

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
    """Training step for the field u_fn(net, x, y), with or without a boundary term.

    A function that builds functions: u_fn and boundary_term are fixed Python values
    when jit compiles the step, so each choice gets its own compiled version.
    """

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
axs[1].semilogy(log["step"], log["data"], label=r"data term $\mathcal{J}_d$")
axs[1].semilogy(log["step"], log["res"], label=r"residual term $\mathcal{J}_r$")
axs[1].semilogy(log["step"], log["error"], label="relative $L^2$ error")
axs[1].set_xlabel("training step")
axs[1].legend(**LEGEND)
plt.show()

# %% [markdown]
# The estimate moves from its initial guess to within about 1% of the true value,
# and the field is recovered at the same time.
#
# Why are the sensors needed at all? For every value of $k^2$ (except the
# eigenvalues of $-\Delta$, notebook 04), the equation and the boundary condition
# have exactly one solution. Without sensors, every $k^2$ would therefore allow a
# zero residual, and nothing in the loss would single out the true one (item 1
# of "Try this"). The sensors say which of all these fields is the real one.
#
# How sensitive are the readings to $k^2$? Not very. Write the solution in the
# sine modes $\sin\big(m\pi(x+1)/2\big)\sin\big(n\pi(y+1)/2\big)$, which vanish
# on the boundary; mode $(m, n)$ has eigenvalue $\mu = \frac{\pi^2}{4}(m^2 + n^2)$
# of $-\Delta$. Its amplitude in the solution is $\hat q / (k^2 - \mu)$, so
# changing $k^2$ by $\delta$ changes it by the fraction $\delta / (\mu - k^2)$.
# This solution has about half its energy in the modes with
# $\mu = 5\pi^2/4 \approx 12.3$ and half in those with $\mu = 13\pi^2/4 \approx 32.1$;
# overall, changing $k^2$ by $\delta$ changes the field by about $\delta / 16$.
# A 1% error in $k^2$ shows up as a change of less than 0.1% in the readings.
# That is why small errors elsewhere, in the field or in the data, become much
# larger errors in $k^2$. The 1% bias above is a case in point: a field error of
# $8 \times 10^{-4}$, multiplied by about 15.
#
# ## Why build in the boundary condition?
#
# Here is the same inverse problem solved the way notebook 04 solved the forward
# one: the plain network, with the boundary condition as a penalty, from two
# initializations.

# %%
soft_k2 = []
for key in (rng_key, random.PRNGKey(0)):
    _, lg = train(key, sensors, NUM_STEPS, u_fn=u_soft, boundary_term=True, log_every=NUM_STEPS)
    soft_k2.append(lg["k2"][-1])
    print(f"penalty:            k^2 = {lg['k2'][-1]:.4f}, relative L2 error of u {lg['error'][-1]:.1e}")
print(f"exact boundary condition: k^2 = {log['k2'][-1]:.4f}, relative L2 error of u {log['error'][-1]:.1e}")

# %% [markdown]
# With the penalty, the field is off by a percent or two near the boundary, as in
# notebook 04, and the low sensitivity just described turns that into an error of
# several percent in $k^2$, by an amount that depends on the initialization. An
# error in the forward model becomes a bias in the inferred parameter, which is
# why the inverse problem deserves the more accurate formulation. (The penalty
# version also gets closer with more training, at several times the cost.)
#
# ## Which sensors?
#
# An estimate is only as good as the readings behind it. First, exact readings
# from two other layouts: a coarse $3 \times 3$ grid, and 3 sensors on the
# diagonal $x + y = 0$.

# %%
x9, y9 = sensor_grid(3)
x_diag = np.array([-0.5, 0.0, 0.5])
y_diag = -x_diag
layouts = {
    "8x8": sensors,
    "3x3": {"x": x9, "y": y9, "u": np.asarray(vmap(u_true_fn)(x9, y9))},
    "3 on the diagonal": {"x": x_diag, "y": y_diag, "u": np.asarray(vmap(u_true_fn)(x_diag, y_diag))},
}
layout_k2 = {"8x8": log["k2"][-1]}
for name in ("3x3", "3 on the diagonal"):
    _, lg = train(rng_key, layouts[name], NUM_STEPS, log_every=NUM_STEPS)
    layout_k2[name] = lg["k2"][-1]
for name, k2 in layout_k2.items():
    print(f"{name:18s}: k^2 = {k2:.4f}")

fig, axs = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
for ax, (name, layout) in zip(axs, layouts.items()):
    ax.contourf(xs, ys, u_true, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.plot(layout["x"], layout["y"], "k.", ms=4)
    ax.set_title(f"{name}: $k^2$ = {layout_k2[name]:.3f}", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

# %% [markdown]
# Nine exact readings do as well as 64. The 3 diagonal sensors, however, give a
# meaningless estimate. The reason is that $u = (x + y)\sin(\pi x)\sin(\pi y)$ is
# zero on that diagonal for *every* $k^2$: the problem is antisymmetric about
# the line, so the readings are zero whatever $k^2$ is, and they carry no
# information about it. Where the sensors are matters more than how many there
# are.
#
# Now noise. Real readings are never exact. We add 5% Gaussian noise (relative
# to the largest reading) to the $8 \times 8$ and $3 \times 3$ layouts, with five
# different noise draws each.

# %%
noise_keys = random.split(random.PRNGKey(7), 1 if QUICK else 5)
noise_k2 = {}
for name in ("8x8", "3x3"):
    layout = layouts[name]
    noise_k2[name] = []
    for key in noise_keys:
        noise = 0.05 * np.abs(u_sens).max() * np.asarray(random.normal(key, layout["u"].shape))
        _, lg = train(rng_key, {**layout, "u": layout["u"] + noise}, NUM_STEPS, log_every=NUM_STEPS)
        noise_k2[name].append(lg["k2"][-1])
    print(f"{name}, 5% noise: k^2 = " + ", ".join(f"{k:.3f}" for k in noise_k2[name]))

# %% [markdown]
# With noise the estimate scatters by tens of percent, even with 64 sensors.
# This is the low sensitivity at work: the readings change by only about 0.05%
# for a 1% change in $k^2$, so noise of a few percent in the readings
# overwhelms the signal. More sensors narrow the scatter only a little here.
# Real inverse problems are decided by this balance between noise, sensitivity
# and the amount of data.
#
# **What to take away.** In a PINN, an unknown coefficient is just one more
# trainable parameter, and the same loss and the same optimizer recover it
# together with the field. Whether it *can* be recovered, and how well, is
# decided by the data: the sensors must be sensitive to the unknown, and the
# noise in their readings is amplified by how weakly they depend on it. Each new
# forcing or coefficient still costs a full training run; the next notebooks
# learn the map from forcing to solution once, for a whole family of forcings.
#
# ## Try this
#
# 1. Remove the sensors altogether ($\lambda_d = 0$). Every $k^2$ is then a
#    minimizer; what does the optimizer do with it?
# 2. Repeat the noisy runs with 1% and 10% noise. How does the scatter of $k^2$
#    depend on the noise level?
# 3. Build $q$ with $k^2 = 10$ (`K2_TRUE`) and start the guess in $[0, 3)$. Then
#    try $k^2 = 12$, close to the eigenvalue $5\pi^2/4 \approx 12.3$. What
#    happens?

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
    "k2_soft_min": float(min(soft_k2)),
    "k2_soft_max": float(max(soft_k2)),
    "k2_coarse": float(layout_k2["3x3"]),
    "k2_diag": float(layout_k2["3 on the diagonal"]),
    "k2_noise_fine_min": float(min(noise_k2["8x8"])),
    "k2_noise_fine_max": float(max(noise_k2["8x8"])),
    "k2_noise_coarse_min": float(min(noise_k2["3x3"])),
    "k2_noise_coarse_max": float(max(noise_k2["3x3"])),
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "05_helmholtz_inverse.json").write_text(json.dumps(results, indent=2))
u_pred = on_grid(lambda x, y: u_hard(state.params["net"], x, y), xs, ys)
np.savez(out_dir / "05_helmholtz_inverse.npz", step=log["step"], k2=log["k2"], error=log["error"],
         data=log["data"], res=log["res"], x_sens=x_sens, y_sens=y_sens, xs=xs, ys=ys, u_true=u_true, u_pred=u_pred)
for k, v in results.items():
    print(f"RESULT {k} = {v}")
