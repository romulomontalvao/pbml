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
# # 08 · A Fourier neural operator, and what discretization invariance means
#
# *Companion notes, Section 7.9. Theory: Sections 6.2 and 6.5.*
#
# **What changes from notebooks 06 and 07.** The DeepONet read the forcing at
# 256 fixed sensors and returned the solution at any point. A **Fourier neural
# operator** (FNO; Li et al., 2021) works with whole fields on a grid instead: its
# input is $q$ on an $n \times n$ grid and its output is $u$ on the same grid.
# Its layers act on Fourier modes, not on grid points, so the same trained
# weights can be applied to a grid of any size. It is trained on solution data,
# like the DeepONet of notebook 06.
#
# **What to look for.** Compare the FNO's accuracy on its training grid with its
# accuracy on other grids. That a network *runs* on a new grid does not mean it
# is accurate there.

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
NUM_STEPS = 20 if QUICK else 5_000
LEGEND = {"loc": "center left", "bbox_to_anchor": (1.02, 0.5)}

# %% [markdown]
# ## A family of problems
#
# We use the family of notebooks 06 and 07, with the same random coefficients,
# so the three operators are compared on exactly the same test forcings. In practice the
# solutions would come from a classical solver (Section 6.2); here they are
# manufactured, as in notebook 04, from a six-parameter family,
#
# $$u_c(x, y) = \big(c_0 + c_1 x + c_2 y + c_3 xy + c_4 x^2 + c_5 y^2\big)\sin(\pi x)\sin(\pi y),
# \qquad q_c = \Delta u_c + u_c,$$
#
# with the coefficients $c$ drawn from a standard normal distribution. Every
# member vanishes on the boundary, and the problem of notebooks 04 and 05 is the
# member $c = (0, 1, 1, 0, 0, 0)$.
#
# The forcings lie in a six-dimensional linear space, so a linear least-squares
# fit is exact on this family (notebook 06): the interesting tests are again
# those outside it.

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
# The dataset: every function is sampled on a $32 \times 32$ grid, both the input
# $q$ and the output $u$. The FNO also receives the coordinates $x$ and $y$ of
# the grid points, as two more input fields.

# %%
N_TRAIN, N_TEST = 1000, 200
RES = 32  # training grid: RES x RES points

rng_key = random.PRNGKey(42)
rng_key, key_train, key_test = random.split(rng_key, 3)
c_train = random.normal(key_train, (N_TRAIN, 6))
c_test = random.normal(key_test, (N_TEST, 6))


def make_dataset(c, res):
    """q (input) and u (output) on a res x res grid, for every row of c: two arrays of shape (len(c), res, res)."""
    g = jnp.linspace(-1.0, 1.0, res)
    q = vmap(lambda c_: on_grid(lambda x, y: q_family_fn(c_, x, y), g, g))(c)
    u = vmap(lambda c_: on_grid(lambda x, y: u_family_fn(c_, x, y), g, g))(c)
    return q, u


def coordinates(res):
    g = jnp.linspace(-1.0, 1.0, res)
    return jnp.meshgrid(g, g)  # x_grid[j, i] = g[i], y_grid[j, i] = g[j], as in on_grid


q_train, u_train = make_dataset(c_train, RES)
q_test, u_test = make_dataset(c_test, RES)
q_orig, u_orig = (a[0] for a in make_dataset(C_ORIG[None], RES))
x_grid, y_grid = coordinates(RES)
Q_SCALE = float(q_train.std())  # divides the input field, as in notebook 06
print("training inputs:", q_train.shape, "| outputs:", u_train.shape, f"| std of q: {Q_SCALE:.1f}")

# %% [markdown]
# ## The Fourier neural operator
#
# The FNO has three parts (Section 6.5).
#
# 1. **Lifting.** At every grid point, a linear map takes the three input values
#    $(q/q_s, x, y)$, with $q_s$ the standard deviation of $q$, to $d_v = 32$
#    channels: a field $v^{(0)}$ with 32 values per point.
# 2. **Fourier layers.** Four layers of the form
#
#    $$v^{(\ell+1)} = \sigma\big(W^{(\ell)} v^{(\ell)} + \mathcal{F}^{-1}\big[R^{(\ell)} \cdot \mathcal{F}[v^{(\ell)}]\big]\big),$$
#
#    where $\mathcal{F}$ is the discrete Fourier transform over the grid and
#    $W^{(\ell)}$ is a pointwise linear map of the channels, with a bias. A
#    *mode* is one complex exponential $e^{i(k_1 x + k_2 y)}$ of the transform;
#    mode $(k_1, k_2)$ oscillates $k_1$ times across the box in one direction
#    and $k_2$ times in the other. $R^{(\ell)}$ holds a learned complex
#    $32 \times 32$ matrix for each retained low mode, which mixes the channels
#    of that mode; all higher modes are discarded. $\sigma$ is the GELU
#    activation, a smooth relative of ReLU; the last layer has none.
# 3. **Projection.** At every grid point, a small network (128 hidden units) maps
#    the 32 channels to one value of $u$.
#
# The Fourier transform treats the field as periodic. The lifted channels are
# not: they contain $x$ and $y$, which are $-1$ on one edge and $+1$ on the
# other, and a periodic copy would jump there. So the channels are padded with
# zeros, by 12.5% of the grid on each side, before the Fourier layers, which
# gives the layers room to produce a non-periodic output in the original square;
# the padding is cut off afterwards.
#
# Which modes are kept? For a real field, the modes with $k_2 < 0$ are complex
# conjugates of those with $k_2 > 0$, so `rfft2` stores only $k_2 \ge 0$. Along
# the first axis both signs are needed. The layer therefore keeps
# $k_1 \in \{-12, \dots, 11\}$ and $k_2 \in \{0, \dots, 11\}$, with one weight
# block for each sign of $k_1$. The padded $32 \times 32$ grid has 40 points
# per direction, enough for these modes; a padded $16 \times 16$ grid has only
# 20 and cannot hold them. Twelve modes is a choice of cost against accuracy.

# %%
class SpectralConv2d(nn.Module):
    """The Fourier part of one layer: FFT, keep and mix the lowest modes, inverse FFT."""

    features: int
    modes: int

    @nn.compact
    def __call__(self, v):
        H, W, channels = v.shape
        scale = 1.0 / (channels * self.features)
        init = lambda key, shape: scale * random.uniform(key, shape)
        shape = (self.modes, self.modes, channels, self.features)
        # two blocks of complex weights: positive and negative frequencies along the first axis
        r_pos = self.param("r_pos_real", init, shape) + 1j * self.param("r_pos_imag", init, shape)
        r_neg = self.param("r_neg_real", init, shape) + 1j * self.param("r_neg_imag", init, shape)
        m1 = min(self.modes, H // 2)  # a coarse grid cannot hold more modes than this
        m2 = min(self.modes, W // 2 + 1)

        v_hat = jnp.fft.rfft2(v, axes=(0, 1))  # (H, W // 2 + 1, channels), complex
        out = jnp.zeros((H, W // 2 + 1, self.features), dtype=v_hat.dtype)
        out = out.at[:m1, :m2].set(jnp.einsum("xyi,xyio->xyo", v_hat[:m1, :m2], r_pos[:m1, :m2]))
        out = out.at[-m1:, :m2].set(jnp.einsum("xyi,xyio->xyo", v_hat[-m1:, :m2], r_neg[:m1, :m2]))
        return jnp.fft.irfft2(out, s=(H, W), axes=(0, 1))


GLOROT = nn.initializers.glorot_normal()


class FNO2d(nn.Module):
    width: int = 32
    modes: int = 12
    num_layers: int = 4
    pad_frac: float = 0.125
    q_scale: float = 1.0

    @nn.compact
    def __call__(self, q, x, y):
        """q, x, y: fields of shape (H, W). Returns u of shape (H, W)."""
        v = jnp.stack([q / self.q_scale, x, y], axis=-1)  # (H, W, 3)
        v = nn.Dense(self.width, kernel_init=GLOROT)(v)  # lifting: (H, W, 32)
        pad = int(round(self.pad_frac * q.shape[0]))
        v = jnp.pad(v, ((pad, pad), (pad, pad), (0, 0)))  # zero padding: the solution is not periodic
        for layer in range(self.num_layers):
            v = SpectralConv2d(self.width, self.modes)(v) + nn.Dense(self.width, kernel_init=GLOROT)(v)
            if layer < self.num_layers - 1:
                v = nn.gelu(v)
        v = v[pad:-pad, pad:-pad]  # remove the padding
        v = nn.gelu(nn.Dense(128, kernel_init=GLOROT)(v))  # projection
        return nn.Dense(1, kernel_init=GLOROT)(v)[..., 0]


model = FNO2d(q_scale=Q_SCALE)
rng_key, init_key = random.split(rng_key)
params = model.init(init_key, q_orig, x_grid, y_grid)
n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
print("trainable parameters:", n_params)

# %% [markdown]
# About 2.4 million parameters, almost fifty times the DeepONet. Nearly all of
# them are in the tensors $R^{(\ell)}$: $4 \text{ layers} \times 2 \text{ blocks}
# \times 12 \times 12 \text{ modes} \times 32 \times 32 \text{ channels} \times 2$
# (real and imaginary parts) $= 2{,}359{,}296$. The pointwise layers add the
# remaining 8,705.
#
# ## Training
#
# Each step takes 20 training pairs and minimizes the mean relative $L^2$ error
# on the grid, the measure we report. Unlike the mean squared error of
# notebook 06, a relative error weighs every function equally, whatever its size.

# %%
def rel_l2(u_pred, u):
    """Relative L2 error of each field of a batch; u_pred and u have shape (batch, H, W)."""
    diff = (u_pred - u).reshape(len(u), -1)
    return jnp.linalg.norm(diff, axis=1) / jnp.linalg.norm(u.reshape(len(u), -1), axis=1)


def predict(params, q, res):
    """The FNO prediction for a batch of input fields q of shape (batch, res, res)."""
    x_r, y_r = coordinates(res)
    return vmap(model.apply, in_axes=(None, 0, None, None))(params, q, x_r, y_r)


@jit
def train_step(state, q, u):
    def loss_fn(params):
        return rel_l2(predict(params, q, RES), u).mean()

    loss, grads = value_and_grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads), loss


test_error = jit(lambda params: rel_l2(predict(params, q_test, RES), u_test))

lr = optax.exponential_decay(init_value=1e-3, transition_steps=1000, decay_rate=0.9)
state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(lr))
log = {"step": [], "loss": [], "error": []}
t0 = time.perf_counter()
for step in range(NUM_STEPS):
    rng_key, k = random.split(rng_key)
    idx = random.randint(k, (20,), 0, N_TRAIN)
    state, loss = train_step(state, q_train[idx], u_train[idx])
    if step % 100 == 0 or step == NUM_STEPS - 1:
        log["step"].append(step)
        log["loss"].append(float(loss))
        log["error"].append(float(test_error(state.params).mean()))
wall_time = time.perf_counter() - t0
print(f"{NUM_STEPS} steps in {wall_time:.0f} s; mean test error {log['error'][-1]:.2e}")

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.semilogy(log["step"], log["loss"], label="training loss\n(batch of 20)")
ax.semilogy(log["step"], log["error"], label="mean relative $L^2$ error,\n200 test forcings")
ax.set_xlabel("training step")
ax.legend(**LEGEND)
plt.show()

# %% [markdown]
# The loss *is* a relative error here, so the two curves measure the same thing,
# on training pairs and on test forcings. They stay close: the network is not
# overfitting.
#
# ## Results on the training grid

# %%
errors = np.asarray(test_error(state.params))
u_orig_pred = predict(state.params, q_orig[None], RES)[0]
err_orig = float(rel_l2(u_orig_pred[None], u_orig[None])[0])
print(f"problem of notebook 04: relative L2 error {err_orig:.2e}")
print(f"200 test forcings: mean error {errors.mean():.2e}, median {np.median(errors):.2e}, max {errors.max():.2e}")

g = jnp.linspace(-1.0, 1.0, RES)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
vmax = float(jnp.abs(u_orig).max())
for ax, field, title in ((axs[0], u_orig, "exact $u$"), (axs[1], u_orig_pred, "FNO")):
    im = ax.contourf(g, g, field, levels=64, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
err = u_orig_pred - u_orig  # signed error: white where it is zero, as in the solution plots
emax = float(jnp.abs(err).max())
im = axs[2].contourf(g, g, err, levels=64, cmap="RdBu_r", vmin=-emax, vmax=emax)
fig.colorbar(im, ax=axs[2], shrink=0.8, format="%.0e")
axs[2].set_title(r"error $u_\theta - u$")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
axs[0].set_ylabel("$y$")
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
    """Train a fresh FNO from `key` as above; return its mean test error on the training grid."""
    key_init, key_batches = random.split(key)
    st = TrainState.create(apply_fn=model.apply, params=model.init(key_init, q_orig, x_grid, y_grid),
                           tx=optax.adam(lr))
    for _ in range(NUM_STEPS):
        key_batches, k = random.split(key_batches)
        idx = random.randint(k, (20,), 0, N_TRAIN)
        st, _ = train_step(st, q_train[idx], u_train[idx])
    return float(test_error(st.params).mean())


seed_means = [float(errors.mean())] + [train_mean_error(k) for k in random.split(random.PRNGKey(0), N_REPEATS)]
print("mean test error over initializations: " + ", ".join(f"{e:.2e}" for e in seed_means))

# %% [markdown]
# On its training grid the FNO has the smallest error of the three operators:
# well under 1%, compared with 2.2% for the DeepONet of notebook 06. Over three
# trainings the mean errors range from 0.57 to 0.67%, against 2.1 to 2.8% for the
# DeepONet, so the ranking does not depend on the initialization. Two caveats.
# The DeepONet's error is measured on a $101 \times 101$ grid, and the FNO's on
# its $32 \times 32$ grid; below we will see what happens when the FNO is asked
# for the $101 \times 101$ grid. And the comparison is not controlled: the FNO
# has almost fifty times as many parameters, sees the forcing at 1,024 points
# instead of 256, and is trained directly on the measure we report.
#
# ## Other grids
#
# The weights $R^{(\ell)}$ multiply Fourier modes, so the same trained network
# accepts a grid of any size: this is the *discretization invariance* of
# Section 6.5. It means that the network *accepts* any grid, not that it gives
# the same answer on every grid. Let us feed it the test forcings on coarser
# and finer grids, without retraining.

# %%
resolutions = [16, 32, 64, 101, 128]
res_errors = {}
for res in resolutions:
    q_r, u_r = make_dataset(c_test, res)
    e = np.asarray(jit(rel_l2)(predict(state.params, q_r, res), u_r))
    res_errors[res] = e
    print(f"grid {res:3d} x {res:<3d}: mean error {e.mean():.1e}, max {e.max():.1e}")

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.loglog(resolutions, [res_errors[r].mean() for r in resolutions], "o-", label="mean")
ax.loglog(resolutions, [res_errors[r].max() for r in resolutions], "s--", label="maximum")
ax.axvline(RES, color="gray", lw=0.8)
ax.set_xlabel("grid points per direction")
ax.set_ylabel("relative $L^2$ error")
ax.legend(**LEGEND)
plt.show()

# %% [markdown]
# The network runs on every grid, but it is accurate only on the one it was
# trained on. On the finer grids the error is about eight to eleven times larger. On
# the $16 \times 16$ grid, which cannot hold the 12 modes the layers were trained
# with, the prediction is useless. Discretization invariance is a property of the
# architecture, not a guarantee of accuracy (Section 6.5).
#
# Why does a finer grid hurt? A finer grid shows the network details of the input
# that the $32 \times 32$ grid never showed it, and the trained weights were never
# asked to handle them. Two candidates are discussed in the literature. The
# padded channels jump at the edge of the box, and the Fourier coefficients of a
# field with a jump depend on the grid. And the activations create frequencies
# that a coarse grid cannot represent, which fold onto lower ones (*aliasing*:
# on $N$ points, frequency $N - k$ looks exactly like frequency $k$), differently
# on each grid (Bartolucci et al., 2023). We have not isolated the cause here:
# in runs not included here, fewer modes, or padding before the lifting, left the finer grids about where
# they are.
#
# ## Outside the training family
#
# The same tests as in notebooks 06 and 07, on the training grid: coefficients
# three times larger, and the forcing of $u = x^3 \sin(\pi x)\sin(\pi y)$.

# %%
q_x3, u_x3 = make_dataset(3.0 * c_test, RES)
errors_x3 = np.asarray(jit(rel_l2)(predict(state.params, q_x3, RES), u_x3))
cubic = lambda x, y: x**3 * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)
q_cubic = on_grid(lambda x, y: grad(grad(cubic, 0), 0)(x, y) + grad(grad(cubic, 1), 1)(x, y) + cubic(x, y), g, g)
u_cubic = on_grid(cubic, g, g)
err_cubic = float(rel_l2(predict(state.params, q_cubic[None], RES), u_cubic[None])[0])
print(f"coefficients x 3: mean error {errors_x3.mean():.0%}")
print(f"cubic forcing (outside the family): error {err_cubic:.0%}")

# %% [markdown]
# With coefficients three times larger, the FNO's error grows about sevenfold, as
# the DeepONet's did (from 2.2% to 16%): its activations are nonlinear, so
# tripling the input does not triple the output. On the cubic forcing the FNO
# does much better than the DeepONets, whose errors exceeded 300%, although its
# error is still large. We have not isolated why. Its input is the whole field
# on 1,024 points rather than 256 sensor values, and its layers act on whole
# fields. The true operator does not act mode by mode in the Fourier basis of the
# padded box: for this Dirichlet problem it is diagonal in the sine basis
# $\sin\big(m\pi(x+1)/2\big)\sin\big(n\pi(y+1)/2\big)$, with eigenvalues
# $1 - (\pi/2)^2(m^2 + n^2)$, which one Fourier layer cannot represent.
#
# **What to take away.** An FNO maps a field on a grid to a field on the same
# grid, through layers that act on Fourier modes. On its training grid it is the
# most accurate of the three operators here. Its weights can be applied to any
# grid, but its accuracy must be checked on each one, and here it does not carry
# over.
#
# **Operator learning, in three notebooks.** The DeepONet learned the operator
# from 1,000 solutions. The physics-informed DeepONet learned it from the
# equation alone, at a higher cost per step. The FNO was the most accurate on its
# training grid, but tied to it. None of them extrapolates reliably outside its
# training family. The comparison table at the end of Section 7 of the notes collects the numbers; a fair comparison
# is a good closing exercise.
#
# ## Try this
#
# 1. Train on a mix of $32 \times 32$ and $64 \times 64$ grids (alternate the two
#    from step to step) and repeat the resolution study.
# 2. Reduce the number of modes from 12 to 8 or 6. How do the parameter count,
#    the training-grid error and the resolution study change? Which grid
#    benefits, and why?
# 3. Pad the input fields before the lifting, continuing the coordinates into the
#    padding, and repeat the resolution study.
# 4. Add a PDE residual, computed with finite differences on the grid, to the
#    loss: this is the PINO loss of Section 6.7. Evaluate it on grids finer than
#    the training data.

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
}
for res in resolutions:
    results[f"err_mean_res{res}"] = float(res_errors[res].mean())
    results[f"err_max_res{res}"] = float(res_errors[res].max())
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "08_helmholtz_fno.json").write_text(json.dumps(results, indent=2))
np.savez(out_dir / "08_helmholtz_fno.npz", errors=errors, grid=g, u_orig=u_orig, u_orig_pred=u_orig_pred,
         q_example=q_test[0], u_example=u_test[0], u_example_pred=predict(state.params, q_test[:1], RES)[0],
         resolutions=np.array(resolutions), res_mean=[res_errors[r].mean() for r in resolutions],
         res_max=[res_errors[r].max() for r in resolutions], step=log["step"], loss=log["loss"], error=log["error"])
for k, v in results.items():
    print(f"RESULT {k} = {v}")
