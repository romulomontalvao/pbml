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
# # 00 · A short introduction to JAX
#
# *Companion notes, Section 7.1.*
#
# Every notebook in this course is written in [JAX](https://docs.jax.dev), with
# [Flax](https://flax.readthedocs.io) for the networks and
# [Optax](https://optax.readthedocs.io) for the optimizers. This notebook covers
# the pieces of JAX the later notebooks use, in the order they need them:
#
# 1. JAX as NumPy, and why its arrays cannot be modified in place;
# 2. **`grad`**: derivatives of Python functions, including the second
#    derivatives a physics-informed neural network (PINN) needs to evaluate a
#    differential equation;
# 3. **`vmap`**: applying a function written for one point to many points;
# 4. **`jit`**: compiling a function so it runs fast;
# 5. random numbers with explicit keys;
# 6. pytrees: how JAX handles nested collections of parameters;
# 7. a small network trained by hand;
# 8. the same network with Flax and Optax: the training skeleton every later
#    notebook reuses, so it is worth reading slowly.
#
# The order follows the JAX tutorial of the TRIPODS Winter School 2022
# (Predictive Intelligence Lab, University of Pennsylvania); the code here is
# new.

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
from jax import grad, jit, random, vmap

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "figure.constrained_layout.use": True})  # larger inline figures
SMOKE = os.environ.get("PBML_SMOKE") == "1"  # short runs for the automatic tests
print("JAX", jax.__version__, "running on", jax.default_backend())

# %% [markdown]
# ## 1. JAX as NumPy
#
# `jax.numpy` (imported as `jnp`) mirrors the NumPy interface, so most NumPy code
# runs unchanged with `np` replaced by `jnp`.

# %%
x_np = np.linspace(0.0, 2.0 * np.pi, 5)
x_jnp = jnp.linspace(0.0, 2.0 * jnp.pi, 5)
print(np.sin(x_np), x_np.dtype)
print(jnp.sin(x_jnp), x_jnp.dtype)

# %% [markdown]
# The two results agree, but where the exact answer is zero NumPy prints about
# $10^{-16}$ and JAX about $10^{-7}$. JAX is not less accurate: it works in
# **single precision** (`float32`, about 7 significant digits) by default, while
# NumPy works in double precision (`float64`, about 16 digits). Single precision
# is faster, especially on GPUs, and is what all course notebooks use. Double
# precision can be switched on, before any array is created, with
# `jax.config.update("jax_enable_x64", True)`; it is worth trying when a
# residual refuses to go below $10^{-6}$ or so.
#
# A second difference matters from the start: **JAX arrays are immutable**.
# NumPy lets you overwrite an entry in place; JAX does not, and instead returns
# a new array with the change applied.

# %%
a = np.zeros(4)
a[1] = 5.0  # fine in NumPy
print("NumPy:", a)

b = jnp.zeros(4)
try:
    b[1] = 5.0
except TypeError as err:
    print("JAX refuses:", str(err).splitlines()[0])

b_new = b.at[1].set(5.0)  # a new array; b itself is unchanged
print("b     =", b)
print("b_new =", b_new)

# %% [markdown]
# **What to notice.** Immutability is what lets JAX treat a Python function as a
# mathematical function: same input, same output, no hidden changes. The
# transformations below (`grad`, `vmap`, `jit`) rely on that. It does not cost a
# copy per update inside compiled code (Section 4): the compiler updates arrays
# in place whenever it can.
#
# ## 2. `grad`: derivatives of Python functions
#
# `grad(f)` returns a new Python function that computes $f'(x)$. JAX records the
# elementary operations `f` performs (`tanh`, `*`, `+`, ...) and applies the
# chain rule to them. This is **automatic differentiation**: no formula is
# written out symbolically and no finite-difference step is chosen, so the result
# is exact up to rounding.
#
# Take $f(x) = \tanh(x)$. Its derivatives are $f' = 1 - \tanh^2 x$ and
# $f'' = -2\tanh x\,(1 - \tanh^2 x)$.

# %%
f = jnp.tanh
df = grad(f)
d2f = grad(grad(f))  # grad of grad: the second derivative

x0 = 0.5
print(f"f'(x0)  autodiff = {df(x0):.8f}   formula = {1 - jnp.tanh(x0)**2:.8f}")
print(f"f''(x0) autodiff = {d2f(x0):.8f}   formula = {-2 * jnp.tanh(x0) * (1 - jnp.tanh(x0)**2):.8f}")

# %% [markdown]
# Compare with a central finite difference, $f''(x) \approx
# [f(x+h) - 2f(x) + f(x-h)]/h^2$, the approximation a finite-difference solver
# would use. Its error first falls like $h^2$ (truncation), then grows again as
# $h$ shrinks, because the subtraction cancels digits (round-off). In single
# precision the best achievable error is poor. Automatic differentiation has
# neither problem.

# %%
hs = np.logspace(-4, 0, 30)
exact = float(-2 * np.tanh(x0) * (1 - np.tanh(x0) ** 2))
fd_error = [abs(float((f(x0 + h) - 2 * f(x0) + f(x0 - h)) / h**2) - exact) for h in hs]
ad_error = abs(float(d2f(x0)) - exact)

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.loglog(hs, fd_error, "o-", ms=3, label="central finite difference")
ax.axhline(max(ad_error, 1e-9), color="C1", label="automatic differentiation")
ax.set_xlabel("step $h$")
ax.set_ylabel(r"error in $f''(0.5)$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# **What to notice.** Nesting `grad` gives higher derivatives, each costing
# another pass through the recorded operations. This is how the
# physics-informed notebooks evaluate the derivatives in a differential
# equation, such as $u''(x)$ or $\Delta u(x,y)$, on a network: the network is a
# function of $x$, and `grad(grad(network))` is its second derivative (Section
# 5.3 of the notes).
#
# For a function of several inputs, `argnums` picks the variable to
# differentiate with respect to. Nesting it gives the second derivatives, and
# summing two of them gives a Laplacian.

# %%
def g(x, y):
    return jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


g_x = grad(g, argnums=0)
g_xx = grad(grad(g, argnums=0), argnums=0)
g_yy = grad(grad(g, argnums=1), argnums=1)
x1, y1 = 0.3, 0.2
print(f"g_x(0.3, 0.2)   = {g_x(x1, y1):.6f}   expected {jnp.pi * jnp.cos(jnp.pi * x1) * jnp.sin(jnp.pi * y1):.6f}")
print(f"Laplacian of g  = {g_xx(x1, y1) + g_yy(x1, y1):.6f}   expected {-2 * jnp.pi**2 * g(x1, y1):.6f}")

# %% [markdown]
# ## 3. `vmap`: from one point to many
#
# `grad` returns a function of a **single** point. To evaluate it on a whole grid
# you could loop in Python, but `vmap` (vectorizing map) evaluates every point in
# one call. It does not run a loop: it rewrites the single-point function into
# array operations on the whole batch. Readers who have written a finite-element
# code can think of it as writing the kernel for one point and getting the
# assembly over all points for free.

# %%
xs = jnp.linspace(-3.0, 3.0, 201)

t0 = time.perf_counter()
d2f_loop = jnp.array([d2f(xi) for xi in xs])  # Python loop over 201 points
t_loop = time.perf_counter() - t0
t0 = time.perf_counter()
d2f_vmap = vmap(d2f)(xs).block_until_ready()  # one vectorized call
t_vmap = time.perf_counter() - t0
print(f"same result: {jnp.allclose(d2f_loop, d2f_vmap)};  loop {1e3 * t_loop:.0f} ms, vmap {1e3 * t_vmap:.0f} ms")

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.plot(xs, f(xs), label=r"$\tanh x$")
ax.plot(xs, vmap(df)(xs), label="first derivative")
ax.plot(xs, d2f_vmap, label="second derivative")
ax.set_xlabel("$x$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()

# %% [markdown]
# `in_axes` tells `vmap` which arguments carry the batch; `None` means "the same
# value for every point". The later notebooks pass the network parameters this
# way: `vmap(apply_fn, in_axes=(None, 0))(params, xs)`.

# %%
def scaled_sin(a, x):
    return a * jnp.sin(x)


print(vmap(scaled_sin, in_axes=(None, 0))(2.0, jnp.array([0.0, jnp.pi / 2])))  # a = 2 for both points

# %% [markdown]
# ## 4. `jit`: compile once, run fast
#
# Without `jit`, JAX runs each operation of a function as soon as Python reaches
# it, one at a time. `jit` (just-in-time compilation) first **traces** the
# function: it runs it once with placeholder values to record the whole sequence
# of operations. XLA, JAX's compiler, then turns that record into a single
# optimized program, fusing operations so the data pass through memory fewer
# times. Later calls with arrays of the same shape and type reuse the compiled
# program; a new shape triggers a new compilation.
#
# The timing below takes the best of several runs, and uses
# `.block_until_ready()` because JAX runs asynchronously: without it you would
# time the launch, not the computation.

# %%
def selu(x, alpha=1.67, lam=1.05):
    return lam * jnp.where(x > 0, x, alpha * jnp.exp(x) - alpha)


def best_time(fn, arg, repeats=20):
    fn(arg).block_until_ready()  # untimed first call (compiles fn if it is jit-compiled)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(arg).block_until_ready()
        times.append(time.perf_counter() - t0)
    return min(times)


root_key = random.PRNGKey(42)  # the one key this notebook starts from (Section 5)
root_key, data_key = random.split(root_key)
x_big = random.normal(data_key, (2_000_000,))
selu_jit = jit(selu)
print(f"without jit: {1e3 * best_time(selu, x_big):6.2f} ms")
print(f"with jit:    {1e3 * best_time(selu_jit, x_big):6.2f} ms")

# %% [markdown]
# A jit-compiled function must be **pure**: its output may depend only on its
# inputs. Side effects such as `print` run once, while the function is traced,
# and then disappear from the compiled program (use `jax.debug.print` to print
# from inside compiled code).

# %%
@jit
def noisy_square(x):
    print("tracing!")  # runs only while JAX traces the function
    return x**2


print(noisy_square(2.0))
print(noisy_square(3.0))  # no "tracing!" this time: the compiled program is reused

# %% [markdown]
# ## 5. Random numbers with explicit keys
#
# NumPy keeps a hidden global random state. JAX cannot (that would be a side
# effect), so every random function takes a **key**, and the same key always
# gives the same numbers. To get new numbers you **split** a key: `split`
# returns fresh keys, one to use now and one to keep for later splits. Never use
# the same key for two different draws.

# %%
key = random.PRNGKey(0)
print(random.normal(key, (3,)))
print(random.normal(key, (3,)))  # same key, same numbers

key, subkey = random.split(key)  # keep `key` for later, use `subkey` now
print(random.normal(subkey, (3,)))  # new numbers

# %% [markdown]
# Every course notebook starts from one key, `PRNGKey(42)`, and splits it for each
# use: initializing the network, sampling points, drawing training functions.
# That is why the runs are reproducible. This notebook does the same with
# `root_key` (the cell above is only a demonstration).
#
# ## 6. Pytrees: nested collections of arrays
#
# A network's parameters form a nested structure: a list of layers, each a
# dictionary with a weight matrix and a bias vector. JAX calls any nesting of
# lists, tuples and dictionaries a **pytree**, and its transformations accept
# pytrees directly. `jax.tree_util.tree_map` applies a function to every array
# (every *leaf*) of a pytree.
#
# The weights below are drawn with standard deviation
# $\sqrt{2/(n_\text{in} + n_\text{out})}$, the Glorot (or Xavier) normal
# initialization, which keeps the size of the signal roughly constant from layer
# to layer.

# %%
def init_mlp(key, sizes):
    """Parameters of a fully connected network: a list of {'W', 'b'} dicts."""
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, subkey = random.split(key)
        params.append({
            "W": random.normal(subkey, (n_in, n_out)) * jnp.sqrt(2.0 / (n_in + n_out)),
            "b": jnp.zeros(n_out),
        })
    return params


root_key, init_key = random.split(root_key)
params = init_mlp(init_key, [1, 32, 32, 1])
print(jax.tree_util.tree_map(jnp.shape, params))
print("number of parameters:", sum(p.size for p in jax.tree_util.tree_leaves(params)))
print("  = (1*32 + 32) + (32*32 + 32) + (32*1 + 1)")

# %% [markdown]
# **What to notice.** `grad` of a function of a pytree returns a pytree of the
# same shape, so a single `tree_map` can update every parameter at once. Section
# 7 uses exactly that.
#
# ## 7. A network trained by hand
#
# A neural network is a function $u_\theta(x)$ built by repeating one step:
# multiply by a weight matrix $W$, add a bias vector $b$, apply a nonlinear
# function such as $\tanh$. The parameters $\theta$ are all the entries of the
# $W$s and $b$s. **Training** means choosing $\theta$ so that a **loss**, here
# the mean squared error against samples, is small. The simplest method is
# gradient descent: repeat $\theta \leftarrow \theta - \eta\,\partial
# \text{loss}/\partial\theta$ with a small step $\eta$ (the learning rate).
#
# We fit $u(x) = \sin(x)$ on $[-\pi, \pi]$ from 32 samples, using nothing but
# `grad`, `vmap`, `jit` and `tree_map`.

# %%
def mlp(params, x):
    """The network for a single scalar input x; returns a scalar."""
    h = jnp.atleast_1d(x) / jnp.pi  # rescale [-pi, pi] to [-1, 1]
    for layer in params[:-1]:
        h = jnp.tanh(h @ layer["W"] + layer["b"])
    return (h @ params[-1]["W"] + params[-1]["b"])[0]


def loss_fn(params, x, u):
    u_pred = vmap(mlp, in_axes=(None, 0))(params, x)
    return jnp.mean((u_pred - u) ** 2)


@jit
def gd_step(params, x, u, lr=0.05):
    grads = grad(loss_fn)(params, x, u)  # a pytree with the same shape as params
    return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)


x_train = jnp.linspace(-jnp.pi, jnp.pi, 32)
u_train = jnp.sin(x_train)
num_steps = 50 if SMOKE else 5000
params_gd = params
for step in range(num_steps):
    params_gd = gd_step(params_gd, x_train, u_train)
loss_gd = float(loss_fn(params_gd, x_train, u_train))
print(f"gradient descent, loss after {num_steps} steps: {loss_gd:.2e}")

# %% [markdown]
# **What to notice.** `grad(loss_fn)` differentiates with respect to the
# *parameters* (its first argument), while in Section 2 we differentiated with
# respect to the *input* $x$. A PINN does both: derivatives in $x$ build the
# residual of the differential equation, and the derivative in the parameters
# trains the network. Section 8 shows the first half on a trained network.
#
# ## 8. The same network with Flax and Optax: the course skeleton
#
# Writing networks and optimizers by hand does not scale. The later notebooks
# define the network with **Flax** (`flax.linen`) and the optimizer with
# **Optax**, held together by a `TrainState`. The network below is the one every
# later notebook uses: the inputs are rescaled to $[-1, 1]$, the weights use
# Glorot normal initialization, and it accepts several scalar inputs, which the
# 2D notebooks need.

# %%
class Mlp(nn.Module):
    """Fully connected tanh network. Inputs are scalars, rescaled from [lb, ub] to [-1, 1]."""

    num_layers: int
    layer_size: int
    lb: Sequence[float]
    ub: Sequence[float]
    out_dim: int = 1

    @nn.compact  # the layers are declared inline, the first time the network is called
    def __call__(self, *inputs):
        lb, ub = jnp.asarray(self.lb), jnp.asarray(self.ub)
        h = 2.0 * (jnp.stack(inputs) - lb) / (ub - lb) - 1.0  # inputs to [-1, 1]
        for _ in range(self.num_layers):
            # nn.Dense(n) is one "multiply by W, add b" step with n outputs
            h = jnp.tanh(nn.Dense(self.layer_size, kernel_init=nn.initializers.glorot_normal())(h))
        out = nn.Dense(self.out_dim, kernel_init=nn.initializers.glorot_normal())(h)
        return out[0] if self.out_dim == 1 else out


model = Mlp(num_layers=2, layer_size=32, lb=[-float(jnp.pi)], ub=[float(jnp.pi)])

# `init` runs the network once on a dummy input (0.0) to find the shapes of the
# layers, and returns the initial parameters as a pytree.
root_key, init_key = random.split(root_key)
variables = model.init(init_key, 0.0)

# Adam: gradient descent with a per-parameter step size adapted from the history
# of the gradients. The learning rate starts at 1e-3 and decays exponentially.
lr = optax.exponential_decay(init_value=1e-3, transition_steps=1000, decay_rate=0.9)

# A TrainState bundles the function to evaluate the network, the parameters,
# the optimizer and the optimizer's internal state.
state = TrainState.create(apply_fn=model.apply, params=variables, tx=optax.adam(lr))
n_params = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
print("parameters:", n_params)


@jit
def train_step(state, batch):
    def loss_fn(params):
        u_pred = vmap(state.apply_fn, in_axes=(None, 0))(params, batch["x"])
        return jnp.mean((u_pred - batch["u"]) ** 2)

    # value_and_grad returns the loss and its gradient in one pass
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    # apply_gradients takes one Adam step and returns the updated TrainState
    return loss, state.apply_gradients(grads=grads)


batch = {"x": x_train, "u": u_train}
loss_log = []
for step in range(num_steps):
    loss, state = train_step(state, batch)
    loss_log.append(float(loss))
print(f"Adam, loss after {num_steps} steps: {loss_log[-1]:.2e}   (gradient descent above: {loss_gd:.2e})")

# %% [markdown]
# Adam reaches a much smaller loss than plain gradient descent in the same
# number of steps. The two runs share the input rescaling and the initialization
# scheme, but not the step size (fixed 0.05 against Adam's adaptive, decaying
# one), so read this as "this Adam setup trains faster", not as a controlled
# comparison.

# %% [markdown]
# Derivatives in the input work on the Flax network exactly as in Section 2.
# Since $\sin x$ solves $u'' + u = 0$, the trained network should nearly satisfy
# that equation as well, even though the equation was never part of its loss:

# %%
u_of_x = lambda params, x: state.apply_fn(params, x)  # the network as a function of (params, x)
u_xx = grad(grad(u_of_x, argnums=1), argnums=1)       # second derivative in the INPUT x
residual = vmap(lambda x: u_xx(state.params, x) + u_of_x(state.params, x))(x_train)
print(f"mean |u'' + u| over the training points: {jnp.mean(jnp.abs(residual)):.2e}")

# %% [markdown]
# Putting `jnp.mean(residual**2)` inside the loss, and differentiating *that*
# with respect to the parameters, is exactly what notebook 02 does.

# %%
x_plot = jnp.linspace(-jnp.pi, jnp.pi, 400)
u_plot = vmap(state.apply_fn, in_axes=(None, 0))(state.params, x_plot)

fig, axs = plt.subplots(2, 1, figsize=(6, 4.5))
axs[0].plot(x_plot, jnp.sin(x_plot), label=r"$\sin x$")
axs[0].plot(x_plot, u_plot, "--", label="network")
axs[0].plot(x_train, u_train, "o", ms=3, label="training samples")
axs[0].set_xlabel("$x$")
axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
axs[1].semilogy(loss_log)
axs[1].set_xlabel("training step")
axs[1].set_ylabel("loss")
plt.show()

# %% [markdown]
# **What to notice.** Every later notebook follows this section almost line for
# line. What changes from one notebook to the next is mainly the **loss**: data
# only (notebook 01), data plus a differential equation (02 onwards), a family of
# functions instead of a single one (06 onwards).
#
# ## Try this
#
# 1. Replace `jnp.tanh` with `jax.nn.relu` in Section 2, where
#    $\mathrm{relu}(x) = \max(0, x)$ is a straight line on each side of zero.
#    Compute its second derivative. Why is it zero almost everywhere, and what
#    would that mean for a PINN that needs $u''$? (Section 4.4 of the notes.)
# 2. Remove `@jit` from `train_step` and time the training loop: put
#    `t0 = time.perf_counter()` before the loop and
#    `print(time.perf_counter() - t0)` after it.
# 3. Repeat the finite-difference comparison of Section 2 after enabling double
#    precision (`jax.config.update("jax_enable_x64", True)` in the first code
#    cell, then restart the kernel). How much smaller does the best error get?

# %%
# Save results (used by scripts/run_all.py; these numbers are not quoted in the notes)
results = {"n_params": int(n_params), "final_loss": loss_log[-1], "final_loss_gd": loss_gd,
           "num_steps": num_steps}
out_dir = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "00_jax_primer.json").write_text(json.dumps(results, indent=2))
for k, v in results.items():
    print(f"RESULT {k} = {v}")
