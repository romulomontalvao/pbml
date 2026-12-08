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
# # 06 · Operator learning with DeepONet
#
# *Companion notes, Section 7.7. Theory: Sections 6.1 to 6.3.*
#
# **What changes from notebook 05.** Notebooks 04 and 05 trained one network for
# *one* forcing $q$: a new forcing meant a new training run. Now we learn the
# **solution operator** $\mathcal{G}: q \mapsto u$ of
#
# $$\Delta u + u = q \quad \text{in } [-1, 1]^2, \qquad u = 0 \quad \text{on the boundary},$$
#
# from examples. After training, the solution for a new forcing costs a single
# forward pass. The input of the network is now a *function* (the forcing,
# sampled at fixed sensors), and so is its output (the solution, which can be
# evaluated at any point).
#
# **What to look for.** How accurate the learned operator is on forcings it has
# never seen, including the problem of notebook 04; how fast a prediction is;
# and what happens on forcings unlike those in the training set.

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
# ## A family of problems
#
# To learn an operator we need many input–output pairs $(q, u)$. In practice the
# outputs would come from a classical solver (Section 6.2). Here we manufacture
# them, as in notebook 04, from a six-parameter family of solutions,
#
# $$u_c(x, y) = \big(c_0 + c_1 x + c_2 y + c_3 xy + c_4 x^2 + c_5 y^2\big)\sin(\pi x)\sin(\pi y),
# \qquad q_c = \Delta u_c + u_c,$$
#
# with the coefficients $c$ drawn from a standard normal distribution. Every
# member vanishes on the boundary, and the problem of notebooks 04 and 05 is the
# member $c = (0, 1, 1, 0, 0, 0)$.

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
# per function (Section 6.3). Notebooks 07 and 08 use the same coefficients, so
# the three operators are compared on exactly the same test functions.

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
Q_SCALE = float(q_train.std())  # used to normalize the branch input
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
# A DeepONet (Section 6.3) has two subnetworks.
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
# basis. Both have 4 hidden layers of 64 neurons.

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
# ## Training
#
# Each step takes 64 functions of the training set and, for each, the exact
# solution at 256 random points, and minimizes the mean squared error
# (Section 6.3). There is no PDE residual: this network learns from data only.
# The learning rate decays by a factor of 0.8 every 2,000 steps.

# %%
BATCH_F, BATCH_P = 64, 256


@jit
def sample_batch(key):
    k_idx, kx, ky = random.split(key, 3)
    idx = random.randint(k_idx, (BATCH_F,), 0, N_TRAIN)
    x = random.uniform(kx, (BATCH_F, BATCH_P), minval=-1.0, maxval=1.0)
    y = random.uniform(ky, (BATCH_F, BATCH_P), minval=-1.0, maxval=1.0)
    u = vmap(vmap(u_family_fn, in_axes=(None, 0, 0)))(c_train[idx], x, y)
    return {"q": q_train[idx], "x": x, "y": y, "u": u}


# for each function of the batch (outer vmap), for each of its points (inner vmap)
predict_batch = vmap(vmap(model.apply, in_axes=(None, None, 0, 0)), in_axes=(None, 0, 0, 0))


@jit
def train_step(state, batch):
    def loss_fn(params):
        u_pred = predict_batch(params, batch["q"], batch["x"], batch["y"])
        return jnp.mean((u_pred - batch["u"]) ** 2)

    loss, grads = value_and_grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads), loss


def predict_on_grid(params, q):
    return on_grid(lambda x, y: model.apply(params, q, x, y), xs, ys)


def rel_l2_errors(params, q, c):
    """Relative L2 error of each function, on the 101 x 101 grid."""
    u_pred = vmap(predict_on_grid, in_axes=(None, 0))(params, q)
    u_ref = vmap(lambda c_: on_grid(lambda x, y: u_family_fn(c_, x, y), xs, ys))(c)
    diff = (u_pred - u_ref).reshape(len(c), -1)
    return jnp.linalg.norm(diff, axis=1) / jnp.linalg.norm(u_ref.reshape(len(c), -1), axis=1)


rel_l2_errors = jit(rel_l2_errors)

lr = optax.exponential_decay(init_value=1e-3, transition_steps=2000, decay_rate=0.8)
state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(lr))
log = {"step": [], "loss": [], "error": []}
t0 = time.perf_counter()
for step in range(NUM_STEPS):
    rng_key, k = random.split(rng_key)
    state, loss = train_step(state, sample_batch(k))
    if step % 200 == 0 or step == NUM_STEPS - 1:
        log["step"].append(step)
        log["loss"].append(float(loss))
        log["error"].append(float(rel_l2_errors(state.params, q_test[:20], c_test[:20]).mean()))
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.0f} s; mean test error (20 functions) {log['error'][-1]:.2e}")

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.semilogy(log["step"], log["loss"], label="training loss (MSE)")
ax.semilogy(log["step"], log["error"], label="mean relative $L^2$ error,\n20 test functions")
ax.set_xlabel("training step")
ax.legend(**LEGEND)
plt.show()

# %% [markdown]
# ## Results on unseen forcings
#
# First the problem of notebooks 04 and 05. It is one more member of the family,
# and it was **not** in the training set.

# %%
u_orig = on_grid(lambda x, y: u_family_fn(C_ORIG, x, y), xs, ys)
u_orig_pred = predict_on_grid(state.params, q_orig)
err_orig = float(rel_l2_errors(state.params, q_orig[None], C_ORIG[None])[0])
print(f"relative L2 error on the problem of notebook 04: {err_orig:.2e}")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
vmax = float(jnp.abs(u_orig).max())
for ax, field, title in ((axs[0], u_orig, "exact $u$"), (axs[1], u_orig_pred, "DeepONet")):
    im = ax.contourf(xs, ys, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
im = axs[2].contourf(xs, ys, jnp.abs(u_orig_pred - u_orig), levels=64, cmap="magma")
fig.colorbar(im, ax=axs[2], shrink=0.8, format="%.0e")
axs[2].set_title("absolute error")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
plt.show()

# %% [markdown]
# Now all 200 test functions. We also time the predictions: once trained, the
# operator solves 200 problems on a $101 \times 101$ grid in a fraction of a
# second, while the PINN of notebook 04 needed a full training run for one.

# %%
errors = np.asarray(rel_l2_errors(state.params, q_test, c_test))  # compiles once
t0 = time.perf_counter()
errors = np.asarray(jax.block_until_ready(rel_l2_errors(state.params, q_test, c_test)))
predict_time = time.perf_counter() - t0
print(f"200 test functions: mean error {errors.mean():.2e}, median {np.median(errors):.2e}, max {errors.max():.2e}")
print(f"time to predict and score all 200 on the 101 x 101 grid: {predict_time:.2f} s")

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.hist(errors, bins=30)
ax.set_xlabel("relative $L^2$ error")
ax.set_ylabel("number of test functions")
plt.show()

# %% [markdown]
# ## Outside the training distribution
#
# The training coefficients were drawn with standard deviation 1. What if a
# forcing is three times larger than anything seen in training? The PDE is
# linear, so the exact answer is simply three times larger too. The network,
# however, has no way of knowing that.

# %%
errors_x3 = np.asarray(rel_l2_errors(state.params, vmap(q_at_sensors)(3.0 * c_test), 3.0 * c_test))
print(f"coefficients x 3: mean error {errors_x3.mean():.2e} (in distribution: {errors.mean():.2e})")

# %% [markdown]
# The error grows sharply. A learned operator is reliable only on the kind of
# inputs it was trained on (Section 6.2): it learns the examples, not the
# equation. The next notebook puts the equation back into the loss.
#
# **What to take away.** A DeepONet learns a map between functions from
# examples. Once trained, it answers a new forcing with one forward pass, at a
# small fraction of the cost of solving the problem again. Its accuracy is
# that of interpolation within the training family, and it degrades outside it.
#
# ## Try this
#
# 1. Cut the training set to 100 functions. How much does the test error grow?
#    (Notebook 07 repeats this with the PDE residual in the loss.)
# 2. Test on a forcing outside the family, for example
#    $u = x^3 \sin(\pi x)\sin(\pi y)$, which no polynomial of degree two
#    reproduces.
# 3. Reduce the latent dimension from 64 to 8. The trunk then offers only 8
#    basis functions; how many does this family need?

# %%
# Save results: scripts/run_all.py collects them into results/results.json
results = {
    "n_params": int(n_params),
    "num_steps": NUM_STEPS,
    "wall_time_s": wall_time,
    "err_mean": float(errors.mean()),
    "err_median": float(np.median(errors)),
    "err_max": float(errors.max()),
    "err_orig": err_orig,
    "err_mean_x3": float(errors_x3.mean()),
    "predict_time_s": predict_time,
}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "06_helmholtz_deeponet.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "06_helmholtz_deeponet.npz", errors=errors, errors_x3=errors_x3, xs=xs, ys=ys,
         u_orig=u_orig, u_orig_pred=u_orig_pred, step=log["step"], loss=log["loss"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
