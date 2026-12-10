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
# # 07 · A physics-informed DeepONet: learning the operator without solutions
#
# *Companion notes, Section 7.8. Theory: Sections 6.4 and 6.7.*
#
# **What changes from notebook 06.** The DeepONet of notebook 06 needed 1,000
# solutions to learn from, and in practice each one would cost a solver run.
# Here the same network learns the same solution operator $\mathcal{G}: q \mapsto u$
# **without any solution data**. As in a PINN, the loss asks the output to satisfy
# the equation and the boundary condition, now for every forcing of the training
# set at once (Wang, Wang and Perdikaris, 2021). The loss is the residual term
# of the PINO loss (Section 6.7) plus a boundary term, with no data term.
#
# Why can this work without solutions? For $k^2 = 1$ the problem is well posed
# (notebook 04): $k^2$ is not an eigenvalue of the Laplacian on the square, so for
# each forcing exactly one function satisfies both the equation and the boundary
# condition. If both loss terms were zero, the output would have to be that
# function.
#
# **What to look for.** Compare two things with notebook 06: the accuracy,
# reached here without solutions, and the cost of a training step, which now
# includes second derivatives of the network.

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
LEGEND = {"loc": "center left", "bbox_to_anchor": (1.02, 0.5)}

# %% [markdown]
# ## The same family of problems
#
# The dataset of notebook 06, with one difference in how it is used: the
# solutions $u_c$ are computed only to *measure* the error after training. The
# network never sees them. The family, built as in notebook 04 from a
# six-parameter set of manufactured solutions, is
#
# $$u_c(x, y) = \big(c_0 + c_1 x + c_2 y + c_3 xy + c_4 x^2 + c_5 y^2\big)\sin(\pi x)\sin(\pi y),
# \qquad q_c = \Delta u_c + u_c,$$
#
# with the coefficients $c$ drawn from a standard normal distribution. Every
# member vanishes on the boundary, and the problem of notebooks 04 and 05 is the
# member $c = (0, 1, 1, 0, 0, 0)$.
#
# Keep in mind what kind of family this is: $u_c$ and $q_c$ depend *linearly* on
# the six numbers $c$, so all the forcings lie in a six-dimensional linear space.
# Notebook 06 showed what that implies: a linear least-squares fit is exact on it.

# %%
def poly_basis(x, y):
    return jnp.stack([jnp.ones_like(x), x, y, x * y, x**2, y**2])


def u_family_fn(c, x, y):
    return jnp.dot(c, poly_basis(x, y)) * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def q_family_fn(c, x, y):
    u = lambda x_, y_: u_family_fn(c, x_, y_)
    u_xx = grad(grad(u, argnums=0), argnums=0)(x, y)
    u_yy = grad(grad(u, argnums=1), argnums=1)(x, y)
    return u_xx + u_yy + u(x, y)


def on_grid(f, xs, ys):
    """Evaluate f(x, y) on the tensor grid; result[j, i] = f(xs[i], ys[j]) (rows are y)."""
    return vmap(vmap(f, in_axes=(0, None)), in_axes=(None, 0))(xs, ys)


C_ORIG = jnp.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])  # the problem of notebooks 04 and 05
xs = jnp.linspace(-1.0, 1.0, 101)  # evaluation grid
ys = jnp.linspace(-1.0, 1.0, 101)

# %% [markdown]
# The dataset: 1,000 training and 200 test functions. The input of the operator
# is the forcing read by **sensors** on a fixed $16 \times 16$ grid: 256 numbers
# per function (Section 6.4). Unlike the sensors of notebook 05, these read the
# input $q$, not the solution. A network needs an input vector of the same length,
# with the same meaning, for every function, so the sensors sit at the same
# places every time. Notebooks 06, 07 and 08 use the same coefficients, so the three
# operators are compared on exactly the same test functions.

# %%
N_TRAIN, N_TEST = 1000, 200
N_SENSORS = 16

rng_key = random.PRNGKey(42)
rng_key, key_train, key_test = random.split(rng_key, 3)
c_train = random.normal(key_train, (N_TRAIN, 6))
c_test = random.normal(key_test, (N_TEST, 6))

x_sens = jnp.linspace(-1.0, 1.0, N_SENSORS)
y_sens = jnp.linspace(-1.0, 1.0, N_SENSORS)


def q_at_sensors(c):
    return on_grid(lambda x, y: q_family_fn(c, x, y), x_sens, y_sens).ravel()


q_train = vmap(q_at_sensors)(c_train)  # (1000, 256)
q_test = vmap(q_at_sensors)(c_test)  # (200, 256)
q_orig = q_at_sensors(C_ORIG)
Q_SCALE = float(q_train.std())  # divides the branch input, so that the tanh units start unsaturated
print("training inputs:", q_train.shape, "| test inputs:", q_test.shape, f"| std of q: {Q_SCALE:.1f}")

fig, axs = plt.subplots(2, 3, figsize=(8, 5.2), sharex=True, sharey=True)
for j in range(3):
    c = c_train[j]
    q_img = on_grid(lambda x, y: q_family_fn(c, x, y), xs, ys)
    u_img = on_grid(lambda x, y: u_family_fn(c, x, y), xs, ys)
    for ax, img, name in ((axs[0, j], q_img, "input $q$"), (axs[1, j], u_img, "output $u$")):
        vmax = float(jnp.abs(img).max())
        ax.contourf(xs, ys, img, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"training function {j}: {name}", fontsize=8)
        ax.set_aspect("equal")
axs[0, 0].plot(*np.meshgrid(x_sens, y_sens), "k.", ms=1)
plt.show()

# %% [markdown]
# The dots on the first panel are the 256 sensors. The forcing varies much more
# than the solution: $q$ contains second derivatives of $u$.
#
# ## The DeepONet
#
# A DeepONet (Section 6.4) has two subnetworks.
#
# - The **branch** reads the 256 sensor values of $q$ and returns 64 numbers
#   $b_k(q)$.
# - The **trunk** reads a point $(x, y)$ and returns 64 numbers $t_k(x, y)$.
#
# The prediction is their inner product, plus a bias:
#
# $$u(x, y) \approx \sum_{k=1}^{64} b_k(q)\, t_k(x, y) + b_0 .$$
#
# One way to read it: the trunk learns 64 basis functions on the square, and the
# branch learns, for each forcing, the coefficients of the solution in that
# basis; $b_0$ is a constant offset. Both subnetworks have 4 hidden layers of 64
# neurons. The last layer of the trunk keeps its $\tanh$, so the basis functions
# are bounded; the branch output is left linear, so the coefficients can take any
# size. Nothing enforces $u = 0$ on the boundary: the network learns it from the
# boundary term of the loss, only approximately.

# %%
class DeepONet(nn.Module):
    """Branch on the sensor values of q, trunk on the point (x, y), inner product of the two."""

    width: int = 64
    depth: int = 4
    latent: int = 64
    q_scale: float = 1.0

    @nn.compact
    def __call__(self, q, x, y):
        glorot = nn.initializers.glorot_normal()
        b = q / self.q_scale  # branch: the forcing at the sensors, normalized
        for _ in range(self.depth):
            b = jnp.tanh(nn.Dense(self.width, kernel_init=glorot)(b))
        b = nn.Dense(self.latent, kernel_init=glorot)(b)
        t = jnp.stack([x, y])  # trunk: the point, already in [-1, 1]
        for _ in range(self.depth):
            t = jnp.tanh(nn.Dense(self.width, kernel_init=glorot)(t))
        t = jnp.tanh(nn.Dense(self.latent, kernel_init=glorot)(t))
        b0 = self.param("b0", nn.initializers.zeros, ())
        return jnp.dot(b, t) + b0


model = DeepONet(q_scale=Q_SCALE)
rng_key, init_key = random.split(rng_key)
params = model.init(init_key, q_orig, 0.0, 0.0)
n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
print("trainable parameters:", n_params)

# %% [markdown]
# ## The loss: residual and boundary terms, no data
#
# For each forcing $q^{(i)}$ of a batch, the output $u_\theta = \mathcal{G}_\theta(q^{(i)})$
# is a function of $(x, y)$ through the trunk. Its Laplacian comes from nesting
# `grad` with respect to the trunk inputs, exactly as in notebook 04; the branch
# input $q^{(i)}$ is just a vector of 256 numbers. The loss is
#
# $$\mathcal{J} = \frac{1}{N}\sum_{i=1}^{N}\Big[\frac{1}{N_r}\sum_{j}\big(\Delta u_\theta + u_\theta - q^{(i)}\big)^2(x_j, y_j)
# + \lambda_b\,\frac{1}{N_b}\sum_{j} u_\theta(x^b_j, y^b_j)^2\Big], \qquad \lambda_b = 20,$$
#
# with $N = 32$ forcings per step and $N_r = 128$ random collocation points per
# forcing. The boundary points reuse the same random coordinates, placed on the
# four edges ($N_b = 512$), as in notebook 04. We call the two terms the residual
# term $\mathcal{J}_r$ and the boundary term $\mathcal{J}_b$.
#
# The residual needs the forcing at the collocation points, not only at the
# sensors. Here $q$ is a known formula, so the batch carries the coefficients $c$
# of each forcing, and they are used **only to evaluate $q$**, never $u$. In an
# application $q$ would be known analytically or interpolated from the sensor
# values. For these smooth forcings that would cost little accuracy, as a cubic
# spline through the 256 sensor values shows:

# %%
from scipy.interpolate import RectBivariateSpline


def spline_error(c, q_sens):
    # relative L2 error of a cubic spline through the 16 x 16 sensor values of q, on the 101 x 101 grid
    spline = RectBivariateSpline(np.asarray(y_sens), np.asarray(x_sens), np.asarray(q_sens).reshape(N_SENSORS, N_SENSORS))
    q_spline = spline(np.asarray(ys), np.asarray(xs))  # rows are y, as in on_grid
    q_exact = np.asarray(on_grid(lambda x, y: q_family_fn(c, x, y), xs, ys))
    return np.linalg.norm(q_spline - q_exact) / np.linalg.norm(q_exact)


spline_errors = [spline_error(c_test[i], q_test[i]) for i in range(20)]
print(f"cubic spline through the sensors: relative L2 error of q, mean over 20 test forcings {np.mean(spline_errors):.1e}")

# %% [markdown]
# That is far below the error of the network, so evaluating $q$ from its
# formula does not flatter this notebook.

# %%
BATCH_F, BATCH_P = 32, 128
LAMBDA_B = 20.0


@jit
def sample_batch(key):
    k_idx, kx, ky = random.split(key, 3)
    idx = random.randint(k_idx, (BATCH_F,), 0, N_TRAIN)
    x = random.uniform(kx, (BATCH_F, BATCH_P), minval=-1.0, maxval=1.0)
    y = random.uniform(ky, (BATCH_F, BATCH_P), minval=-1.0, maxval=1.0)
    # c is used only to evaluate the forcing q at the collocation points; no solution values
    return {"q": q_train[idx], "c": c_train[idx], "x": x, "y": y}


def residual(params, q, c, x, y):
    """Delta u + u - q at one point, for the forcing with sensor values q and coefficients c."""
    u = lambda x_, y_: model.apply(params, q, x_, y_)
    u_xx = grad(grad(u, argnums=0), argnums=0)(x, y)
    u_yy = grad(grad(u, argnums=1), argnums=1)(x, y)
    return u_xx + u_yy + u(x, y) - q_family_fn(c, x, y)


# inner vmap: the 128 points of one forcing (same params, q and c)
# outer vmap: the 32 forcings; q (32, 256), c (32, 6), x and y (32, 128) -> residuals (32, 128)
residual_batch = vmap(vmap(residual, in_axes=(None, None, None, 0, 0)), in_axes=(None, 0, 0, 0, 0))
u_batch = vmap(vmap(model.apply, in_axes=(None, None, 0, 0)), in_axes=(None, 0, 0, 0))


def loss_terms(params, batch):
    q, x, y = batch["q"], batch["x"], batch["y"]
    res_loss = jnp.mean(residual_batch(params, q, batch["c"], x, y) ** 2)
    ones = jnp.ones_like(x)
    u_edges = jnp.concatenate([u_batch(params, q, -ones, y), u_batch(params, q, ones, y),
                               u_batch(params, q, x, -ones), u_batch(params, q, x, ones)], axis=1)
    return jnp.mean(u_edges**2), res_loss


@jit
def train_step(state, batch):
    def loss_fn(params):
        bc_loss, res_loss = loss_terms(params, batch)
        # has_aux: loss_fn returns (the number to differentiate, extra values to log)
        return LAMBDA_B * bc_loss + res_loss, (bc_loss, res_loss)

    (_, (bc_loss, res_loss)), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), {"bc": bc_loss, "res": res_loss}


def predict_on_grid(params, q):
    return on_grid(lambda x, y: model.apply(params, q, x, y), xs, ys)


def grid_solution(c):
    return on_grid(lambda x, y: u_family_fn(c, x, y), xs, ys)


@jit
def rel_l2_errors(params, q, c):
    """Relative L2 error of each function, on the 101 x 101 grid (uses the exact solutions)."""
    u_pred = vmap(predict_on_grid, in_axes=(None, 0))(params, q)
    u_ref = vmap(grid_solution)(c)
    diff = (u_pred - u_ref).reshape(len(c), -1)
    return jnp.linalg.norm(diff, axis=1) / jnp.linalg.norm(u_ref.reshape(len(c), -1), axis=1)


# %% [markdown]
# ## Training
#
# The learning rate schedule is that of notebook 06. The exact solutions of 20
# test forcings are used only to monitor the error.

# %%
lr = optax.exponential_decay(init_value=1e-3, transition_steps=2000, decay_rate=0.8)
state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(lr))
log = {"step": [], "bc": [], "res": [], "error": []}
t0 = time.perf_counter()
for step in range(NUM_STEPS):
    rng_key, k = random.split(rng_key)
    state, losses = train_step(state, sample_batch(k))
    if step % 200 == 0 or step == NUM_STEPS - 1:
        log["step"].append(step)
        log["bc"].append(float(losses["bc"]))
        log["res"].append(float(losses["res"]))
        log["error"].append(float(rel_l2_errors(state.params, q_test[:20], c_test[:20]).mean()))
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.0f} s ({1e3 * wall_time / NUM_STEPS:.1f} ms per step); "
      f"mean test error (20 forcings) {log['error'][-1]:.2e}")

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.semilogy(log["step"], log["bc"], label=r"boundary term $\mathcal{J}_b$")
ax.semilogy(log["step"], log["res"], label=r"residual term $\mathcal{J}_r$")
ax.semilogy(log["step"], log["error"], label="mean relative $L^2$ error,\n20 test forcings")
ax.set_xlabel("training step")
ax.legend(**LEGEND)
plt.show()

# %% [markdown]
# A step evaluates the residual at 4,096 points, each with second derivatives of
# the network, plus the network itself at 16,384 boundary points. Notebook 06
# evaluated the network, without derivatives, at 16,384 points per step. A step
# here takes about 1.7 times as long (wall time on a laptop CPU). The loss terms
# stay noisy because every step sees different forcings and points.
#
# ## Results on unseen forcings

# %%
u_orig = grid_solution(C_ORIG)
u_orig_pred = predict_on_grid(state.params, q_orig)
err_orig = float(rel_l2_errors(state.params, q_orig[None], C_ORIG[None])[0])
errors = np.asarray(rel_l2_errors(state.params, q_test, c_test))
print(f"problem of notebook 04: relative L2 error {err_orig:.2e}")
print(f"200 test forcings: mean error {errors.mean():.2e}, median {np.median(errors):.2e}, max {errors.max():.2e}")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
vmax = float(jnp.abs(u_orig).max())
for ax, field, title in ((axs[0], u_orig, "exact $u$"), (axs[1], u_orig_pred, "physics-informed DeepONet")):
    im = ax.contourf(xs, ys, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
err = u_orig_pred - u_orig  # signed error: white where it is zero, as in the solution plots
emax = float(jnp.abs(err).max())
im = axs[2].contourf(xs, ys, err, levels=64, cmap="RdBu_r", vmin=-emax, vmax=emax)
fig.colorbar(im, ax=axs[2], shrink=0.8, format="%.0e")
axs[2].set_title(r"error $u_\theta - u$")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.hist(errors, bins=30)
ax.set_xlabel("relative $L^2$ error")
ax.set_ylabel("number of test functions")
plt.show()

# %% [markdown]
# How much of the mean error is luck? A different initialization, and different
# random batches, give a different network. We train two more from other seeds,
# exactly as above, and compare their mean errors on the same 200 test forcings.
# This repeats the training twice, about ten more minutes; set `N_REPEATS = 0`
# to skip it.

# %%
N_REPEATS = 0 if QUICK else 2


def train_mean_error(key):
    """Train a fresh physics-informed DeepONet from `key` as above; return its mean test error."""
    key_init, key_batches = random.split(key)
    st = TrainState.create(apply_fn=model.apply, params=model.init(key_init, q_orig, 0.0, 0.0),
                           tx=optax.adam(lr))
    for _ in range(NUM_STEPS):
        key_batches, k = random.split(key_batches)
        st, _ = train_step(st, sample_batch(k))
    return float(rel_l2_errors(st.params, q_test, c_test).mean())


seed_means = [float(errors.mean())] + [train_mean_error(k) for k in random.split(random.PRNGKey(0), N_REPEATS)]
print("mean test error over initializations: " + ", ".join(f"{e:.2e}" for e in seed_means))

# %% [markdown]
# The accuracy is comparable to that of notebook 06: a little worse on average
# (the ranges over three trainings, 2.1 to 2.8% there and 2.9 to 3.1% here, do
# not overlap), a little better on the problem of notebook 04, with half as many
# forcings per step. But this network needs no solution data:
# everything it knows about $u$ comes from the equation and the boundary
# condition. Had the data of notebook 06 come from a solver, they would have cost
# 1,000 solves.
#
# Does knowing the equation help outside the training family? The same two tests
# as in notebook 06: coefficients three times larger, and the forcing of
# $u = x^3 \sin(\pi x)\sin(\pi y)$, which is outside the family.

# %%
errors_x3 = np.asarray(rel_l2_errors(state.params, vmap(q_at_sensors)(3.0 * c_test), 3.0 * c_test))
cubic = lambda x, y: x**3 * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)
q_cubic = on_grid(lambda x, y: grad(grad(cubic, 0), 0)(x, y) + grad(grad(cubic, 1), 1)(x, y) + cubic(x, y),
                  x_sens, y_sens).ravel()
u_cubic = on_grid(cubic, xs, ys)
err_cubic = float(jnp.linalg.norm(predict_on_grid(state.params, q_cubic) - u_cubic) / jnp.linalg.norm(u_cubic))
print(f"coefficients x 3: mean error {errors_x3.mean():.0%}")
print(f"cubic forcing (outside the family): error {err_cubic:.0%}")

# %% [markdown]
# Not in a single forward pass. With coefficients three times larger the exact
# answer is three times larger, since the equation is linear, but the network does
# not inherit that linearity: inputs three times larger than in training push the
# $\tanh$ units of the branch outside the range they were trained on, as in
# notebook 06. For the cubic forcing, the equation entered the *training* loss
# only for the forcings of the training set. At prediction time the network is
# again a function of 256 sensor values, and it is as blind as the network of
# notebook 06 to forcings unlike those it was trained on.
#
# The equation does offer something data could not: we can keep minimizing the
# residual **for the new forcing alone**, starting from the trained operator
# (Section 6.7). This is a PINN for one forcing, with a good initial guess.

# %%
q_cubic_fn = lambda x, y: grad(grad(cubic, 0), 0)(x, y) + grad(grad(cubic, 1), 1)(x, y) + cubic(x, y)


def residual_cubic(params, x, y):
    u = lambda x_, y_: model.apply(params, q_cubic, x_, y_)
    u_xx = grad(grad(u, argnums=0), argnums=0)(x, y)
    u_yy = grad(grad(u, argnums=1), argnums=1)(x, y)
    return u_xx + u_yy + u(x, y) - q_cubic_fn(x, y)


@jit
def refine_step(state, key):
    kx, ky = random.split(key)
    x = random.uniform(kx, (512,), minval=-1.0, maxval=1.0)
    y = random.uniform(ky, (512,), minval=-1.0, maxval=1.0)

    def loss_fn(params):
        res = vmap(residual_cubic, in_axes=(None, 0, 0))(params, x, y)
        u_b = vmap(model.apply, in_axes=(None, None, 0, 0))
        ones = jnp.ones_like(x)
        edges = jnp.concatenate([u_b(params, q_cubic, -ones, y), u_b(params, q_cubic, ones, y),
                                 u_b(params, q_cubic, x, -ones), u_b(params, q_cubic, x, ones)])
        return jnp.mean(res**2) + LAMBDA_B * jnp.mean(edges**2)

    return state.apply_gradients(grads=grad(loss_fn)(state.params))


REFINE_STEPS = 10 if QUICK else 1000
refined = TrainState.create(apply_fn=model.apply, params=state.params, tx=optax.adam(1e-3))
t0 = time.perf_counter()
for step in range(REFINE_STEPS):
    rng_key, k = random.split(rng_key)
    refined = refine_step(refined, k)
refine_time = time.perf_counter() - t0
err_cubic_refined = float(jnp.linalg.norm(predict_on_grid(refined.params, q_cubic) - u_cubic) / jnp.linalg.norm(u_cubic))
err_family_refined = float(rel_l2_errors(refined.params, q_test, c_test).mean())
print(f"after {REFINE_STEPS} refinement steps ({refine_time:.0f} s): cubic error {err_cubic_refined:.0%}, "
      f"mean error on the 200 test forcings {err_family_refined:.0%}")

# %% [markdown]
# A few seconds of refinement bring the cubic forcing within reach. The price is
# the operator itself: the refined network has specialized to this one input,
# and its error on the family's test forcings is now above 100%. Keep a copy of
# the trained operator and refine a copy for each new forcing. To handle a new kind of
# forcing for good, add it to the training set, which also needs no solutions
# (item 2 of "Try this").
#
# **What to take away.** A physics-informed DeepONet learns a solution operator
# from the equation and the boundary condition, with no solution data. It trades
# solution data for residual evaluations, which make each training step more
# expensive. In a single forward pass its reach is still limited to the forcings
# it was trained on; the residual allows a new forcing to be refined, or new kinds
# of forcing to be added to the training set, without solving for them.
#
# ## Try this
#
# 1. Set `N_TRAIN = 100` here and in notebook 06. Which network degrades more?
#    Then add the data term of notebook 06 to this loss, with those 100 solutions
#    and a weight of 1: this is the full PINO loss of Section 6.7.
# 2. Add $x^3$ to the polynomial basis (a seventh coefficient; no solutions are
#    needed) and retrain. Test on the cubic forcing, now in the family, and on
#    the localized bump of notebook 06, still outside it.
# 3. Impose the boundary condition exactly, as in notebook 05: inside the `u`
#    lambda of `residual`, multiply the network output by $(1 - x^2)(1 - y^2)$,
#    so that the Laplacian sees the factor, and drop the boundary term.
#
# Notebook 08 learns the same operator, on the same test forcings, with a
# Fourier neural operator.

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "ms_per_step": 1e3 * wall_time / NUM_STEPS,
    "err_mean_seed_min": min(seed_means),
    "err_mean_seed_max": max(seed_means),
    "n_seeds": len(seed_means),
    "err_mean": float(errors.mean()),
    "err_median": float(np.median(errors)),
    "err_max": float(errors.max()),
    "err_orig": err_orig,
    "err_mean_x3": float(errors_x3.mean()),
    "err_cubic": err_cubic,
    "q_spline_err": float(np.mean(spline_errors)),
    "err_cubic_refined": err_cubic_refined,
    "err_family_refined": err_family_refined,
    "refine_steps": REFINE_STEPS,
    "refine_time_s": refine_time,
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "07_helmholtz_pi_deeponet.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "07_helmholtz_pi_deeponet.npz", errors=errors, errors_x3=errors_x3, xs=xs, ys=ys,
         u_orig=u_orig, u_orig_pred=u_orig_pred, c_example=c_test[0], q_example=on_grid(lambda x, y: q_family_fn(c_test[0], x, y), xs, ys),
         u_example=grid_solution(c_test[0]).reshape(len(ys), len(xs)), u_example_pred=predict_on_grid(state.params, q_test[0]), step=log["step"], bc=log["bc"], res=log["res"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
