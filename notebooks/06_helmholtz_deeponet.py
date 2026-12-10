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
# *Companion notes, Section 7.7. Theory: Sections 6.1 to 6.4.*
#
# **What changes from notebook 05.** Notebooks 04 and 05 trained one network for
# *one* forcing $q$: a new forcing meant a new training run. Now we learn the
# **solution operator** $\mathcal{G}: q \mapsto u$ of the equation of notebook 04,
#
# $$\Delta u + k^2 u = q \quad \text{in } \Omega = [-1, 1]^2, \qquad u = 0 \quad \text{on } \partial\Omega, \qquad k^2 = 1,$$
#
# from examples. An operator is a map whose input and output are both functions:
# here it takes a forcing and returns the solution. After training, the solution
# for a new forcing costs a single forward pass. The input of the operator is the
# forcing, sampled at fixed sensors; its output is the solution, which can be
# evaluated at any point.
#
# **What to look for.** Watch how accurate the learned operator is on forcings it
# has never seen, including the problem of notebook 04, how fast a prediction
# is, and what happens on forcings unlike those in the training set.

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
#
# Keep in mind what kind of family this is: $u_c$ and $q_c$ depend *linearly* on
# the six numbers $c$, so all the forcings lie in a six-dimensional linear space.
# We will see below what that implies.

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
# places every time. Notebooks 07 and 08 use the same coefficients, so the three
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
# data, only approximately.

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
# Each step draws 64 training functions, evaluates the exact solution of each at
# 256 random points, and takes an Adam step on the mean squared error
# (Section 6.2). There is no PDE residual: this network learns from data only.
# The learning rate decays by a factor of 0.8 every 2,000 steps, to about
# $10^{-4}$ at the end: a schedule that, unlike the one notebook 04 replaced,
# does decay. All numbers below come from this training run, except the
# repeated trainings that follow the results.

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


# inner vmap: one function (same params and q), its 256 points x, y of shape (256,)
# outer vmap: the 64 functions; q has shape (64, 256), x and y (64, 256)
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
ax.set_title("two different quantities on one axis", fontsize=8)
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
print(f"relative L2 error on the problem of notebook 04: {err_orig:.2e} (the PINN of notebook 04 reached about 1.2e-02)")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
vmax = float(jnp.abs(u_orig).max())
for ax, field, title in ((axs[0], u_orig, "exact $u$"), (axs[1], u_orig_pred, "DeepONet")):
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

# %% [markdown]
# Now all 200 test functions. We also time the prediction alone: 200 solutions
# on the $101 \times 101$ grid.

# %%
errors = np.asarray(rel_l2_errors(state.params, q_test, c_test))
predict_all = jit(vmap(predict_on_grid, in_axes=(None, 0)))
jax.block_until_ready(predict_all(state.params, q_test))  # compile once
t0 = time.perf_counter()
jax.block_until_ready(predict_all(state.params, q_test))
predict_time = time.perf_counter() - t0
print(f"200 test functions: mean error {errors.mean():.2e}, median {np.median(errors):.2e}, max {errors.max():.2e}")
print(f"time to predict all 200 solutions: {1e3 * predict_time:.1f} ms (training took {wall_time:.0f} s)")

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.hist(errors, bins=30)
ax.set_xlabel("relative $L^2$ error")
ax.set_ylabel("number of test functions")
plt.show()

# %% [markdown]
# How much of the mean error is luck? A different initialization, and different
# random batches, give a different network. We train two more from other seeds,
# exactly as above, and compare their mean errors on the same 200 test forcings.
# This repeats the training twice, about six more minutes; set `N_REPEATS = 0`
# to skip it.

# %%
N_REPEATS = 0 if QUICK else 2


def train_mean_error(key):
    """Train a fresh DeepONet from `key` as above; return its mean test error."""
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
# A prediction takes milliseconds, but the training took minutes, about an order
# of magnitude longer than the PINN of notebook 04, and the 1,000 training solutions had to come
# from somewhere. Learning an operator pays off when it is used many times
# (Section 6.2). A classical solver can also be fast per forcing: factor the
# discretized operator once, and each new forcing costs one back-substitution.
#
# ## How hard is this family?
#
# Since the forcings form a six-dimensional linear space and the true operator
# is linear, a plain **linear least-squares fit** from the 256 sensor values to
# the solution on the grid should do very well. It is a useful baseline for any
# learned operator.

# %%
def grid_solution(c):
    return on_grid(lambda x, y: u_family_fn(c, x, y), xs, ys).ravel()


u_train_grid = vmap(grid_solution)(c_train)  # (1000, 10201)
W, *_ = jnp.linalg.lstsq(q_train, u_train_grid, rcond=1e-6)  # linear map: 256 sensor values -> 10201 grid values


def lstsq_errors(q, u_ref):
    diff = q @ W - u_ref
    return np.asarray(jnp.linalg.norm(diff, axis=1) / jnp.linalg.norm(u_ref, axis=1))


errors_ls = lstsq_errors(q_test, vmap(grid_solution)(c_test))
print(f"least squares on the 200 test functions: mean error {errors_ls.mean():.1e}")

# %% [markdown]
# The linear fit is essentially exact: on this family the operator-learning task
# is easy, and the DeepONet's 2% is optimization error, not a limit of what can be
# learned. The family was chosen to keep the example small and the exact answers
# available; the DeepONet shows the machinery, not a hard problem. What matters
# in practice is what happens outside the family.
#
# ## Outside the training family
#
# Two kinds of test. First, coefficients three times larger than in training:
# the same shapes, larger amplitudes. Then three forcings whose solutions are not
# in the family at all.

# %%
errors_x3 = np.asarray(rel_l2_errors(state.params, vmap(q_at_sensors)(3.0 * c_test), 3.0 * c_test))
errors_ls_x3 = lstsq_errors(vmap(q_at_sensors)(3.0 * c_test), vmap(grid_solution)(3.0 * c_test))
print(f"coefficients x 3: DeepONet mean error {errors_x3.mean():.1e}, least squares {errors_ls_x3.mean():.1e}")

S = lambda x, y: jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)
outside = {
    "cubic": lambda x, y: x**3 * S(x, y),
    "higher frequency": lambda x, y: jnp.sin(2 * jnp.pi * x) * jnp.sin(2 * jnp.pi * y),
    "localized bump": lambda x, y: (1 - x**2) * (1 - y**2) * jnp.exp(-10 * ((x - 0.3) ** 2 + (y + 0.2) ** 2)),
}
outside_errors = {}
fig, axs = plt.subplots(2, 3, figsize=(9, 5.6), sharex=True, sharey=True)
for j, (name, u_fn) in enumerate(outside.items()):
    q_fn = lambda x, y, u_fn=u_fn: (grad(grad(u_fn, 0), 0)(x, y) + grad(grad(u_fn, 1), 1)(x, y) + u_fn(x, y))
    q_s = on_grid(q_fn, x_sens, y_sens).ravel()
    u_ref = on_grid(u_fn, xs, ys)
    u_don = predict_on_grid(state.params, q_s)
    u_ls = (q_s @ W).reshape(u_ref.shape)
    rel = lambda u: float(jnp.linalg.norm(u - u_ref) / jnp.linalg.norm(u_ref))
    outside_errors[name] = (rel(u_don), rel(u_ls))
    vmax = float(jnp.abs(u_ref).max())
    for ax, field, title in ((axs[0, j], u_ref, f"{name}: exact"), (axs[1, j], u_don, f"DeepONet, error {rel(u_don):.0%}")):
        ax.contourf(xs, ys, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
plt.show()
for name, (e_don, e_ls) in outside_errors.items():
    print(f"{name:17s}: DeepONet error {e_don:.0%}, least squares {e_ls:.0%}")

# %% [markdown]
# The two tests fail for different reasons.
#
# - **Larger amplitudes.** The exact answer is simply three times larger, and the
#   linear fit gets it right. The DeepONet does not, because its branch is a
#   nonlinear network: the $\tanh$ units saturate on inputs larger than any seen
#   in training, so tripling $q$ does not triple the coefficients $b_k$. A
#   branch without activations or biases would be exactly linear.
# - **New shapes.** Both methods fail. Each can only produce solutions built
#   from what the training set contained; neither knows the equation. The
#   DeepONet's errors exceed 100%: predicting $u = 0$ would have done better.
#
# A learned operator is reliable only on the kind of inputs it was trained on
# (Section 6.2). The next notebook puts the equation back into the loss.
#
# **What to take away.** A DeepONet learns the solution operator from examples.
# Once trained, it answers a new forcing with one forward pass, at a small
# fraction of the cost of solving the problem again. Always compare it with a
# simple baseline, and test it outside the training family: there, its accuracy
# degrades.
#
# ## Try this
#
# 1. Cut the training set to 100 functions. How much does the test error grow?
#    (Notebook 07 repeats this with the PDE residual in the loss.)
# 2. Reduce the latent dimension from 64 to 8, 6 and 4. The family has six
#    degrees of freedom; what happens below six?
# 3. Add the three out-of-family forcings, or others like them, to the training
#    set. Does the DeepONet then handle similar shapes?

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
    "err_mean_lstsq": float(errors_ls.mean()),
    "err_mean_lstsq_x3": float(errors_ls_x3.mean()),
    "predict_time_s": predict_time,
    "predict_time_ms": 1e3 * predict_time,
    "ms_per_step": 1e3 * wall_time / NUM_STEPS,
    "err_mean_seed_min": min(seed_means),
    "err_mean_seed_max": max(seed_means),
    "n_seeds": len(seed_means),
}
for name, key in (("cubic", "cubic"), ("higher frequency", "freq"), ("localized bump", "bump")):
    results[f"err_{key}"], results[f"err_{key}_lstsq"] = outside_errors[name]
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "06_helmholtz_deeponet.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "06_helmholtz_deeponet.npz", errors=errors, errors_x3=errors_x3, xs=xs, ys=ys,
         u_orig=u_orig, u_orig_pred=u_orig_pred, c_example=c_test[0], q_example=on_grid(lambda x, y: q_family_fn(c_test[0], x, y), xs, ys),
         u_example=grid_solution(c_test[0]).reshape(len(ys), len(xs)), u_example_pred=predict_on_grid(state.params, q_test[0]), step=log["step"], loss=log["loss"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
