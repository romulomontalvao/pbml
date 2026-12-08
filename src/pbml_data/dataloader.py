"""JAX dataloader for the generated datasets.

This mirrors the structure of the course notebooks (``Helmholtz2DFNO.ipynb`` and
``Helmholtz2DDeepONet.ipynb``) so that the data can be dropped into the existing
training loops with almost no changes:

- ``load_dataset`` reads an ``.npz`` file produced by ``pbml_data.generate``.
- ``FNOSampler`` returns random batches of *functions* (grid field -> grid field),
  exactly like the FNO sampler in the course.
- ``DeepONetSampler`` returns random batches of *functions* and random *query
  points*: the branch sees the input field at a coarse grid of sensors, and the
  trunk sees the coordinates ``(x, y)``, exactly like the DeepONet sampler in the
  course.

The one difference from the course is that the course computes the target ``u``
on the fly from an analytic solution, whereas here ``u`` comes from the solver
and is stored on a grid; the sampler therefore *interpolates* ``u`` at the query
points (bilinear interpolation with ``jax.scipy.ndimage.map_coordinates``).
"""

from __future__ import annotations

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, random


def load_dataset(path: str) -> tuple[dict[str, jnp.ndarray], dict]:
    """Load a generated ``.npz`` dataset.

    Returns ``(data, meta)`` where ``data`` holds the arrays as ``jnp`` arrays
    and ``meta`` is the configuration dictionary that was saved alongside.
    """
    with np.load(path, allow_pickle=False) as npz:
        data = {k: jnp.asarray(npz[k]) for k in npz.files if k != "meta"}
        meta_raw = str(npz["meta"][()]) if "meta" in npz.files else "{}"
    return data, json.loads(meta_raw)


def sensors(q: jnp.ndarray, n_sensors: int) -> jnp.ndarray:
    """Downsample an input field to a coarse ``n_sensors x n_sensors`` grid.

    ``q`` has shape ``(N, H, W)`` (elasticity) or ``(N, H, W, C)`` (Burgers).
    The result is flattened to ``(N, n_sensors * n_sensors * C)``, which is the
    branch input of the DeepONet (the course calls this ``q_sens``).
    """
    if q.ndim == 3:
        qs = jax.image.resize(q, (q.shape[0], n_sensors, n_sensors), method="bilinear")
        return qs.reshape(q.shape[0], -1)
    # Channel-last: move the channel axis first, resize the two spatial axes.
    q_t = jnp.transpose(q, (0, 3, 1, 2))
    qs = jax.image.resize(q_t, (q_t.shape[0], q_t.shape[1], n_sensors, n_sensors),
                          method="bilinear")
    return qs.reshape(q.shape[0], -1)


def _interp(field: jnp.ndarray, xq: jnp.ndarray, yq: jnp.ndarray,
            x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Bilinear interpolation of ``field`` (H, W) or (H, W, C) at query points.

    ``xq``/``yq`` are arrays of query coordinates of the same shape ``(bf, bp)``;
    ``x``/``y`` are the 1-D grid coordinates of ``field``.
    """
    xi = (xq - x[0]) / (x[-1] - x[0]) * (x.shape[0] - 1)
    yi = (yq - y[0]) / (y[-1] - y[0]) * (y.shape[0] - 1)
    coords = jnp.stack([yi.reshape(-1), xi.reshape(-1)])  # (2, M)

    def sample(f: jnp.ndarray) -> jnp.ndarray:
        return jax.scipy.ndimage.map_coordinates(f, coords, order=1, mode="nearest")

    if field.ndim == 2:
        return sample(field).reshape(xq.shape)
    out = jax.vmap(sample, in_axes=-1, out_axes=-1)(field)  # (M, C)
    return out.reshape(xq.shape + (field.shape[-1],))


class FNOSampler(object):
    """Random batches of functions, for Fourier Neural Operator training.

    Identical in spirit to the course's ``FNOSampler``: each batch is a random
    subset of the ``(q, u)`` pairs.
    """

    def __init__(self, q, u, batch_size, rng_key):
        self.q = q
        self.u = u
        self.batch_size = batch_size
        self.key = rng_key

    def __getitem__(self, index):
        self.key, subkey = random.split(self.key)
        return self.data_generation(subkey)

    @partial(jit, static_argnums=(0,))
    def data_generation(self, key):
        idx = random.randint(key, (self.batch_size,), 0, self.q.shape[0])
        return {"q": self.q[idx], "u": self.u[idx]}


class DeepONetSampler(object):
    """Random batches of functions *and* query points, for DeepONet training.

    Parameters
    ----------
    q, u:
        The input and output fields of the whole dataset. ``q`` has shape
        ``(N, H, W)`` or ``(N, H, W, C)`` and ``u`` has the same shape as ``q``
        (elasticity) or ``(N, H, W)`` / ``(N, H, W, C)`` (Burgers).
    x, y:
        1-D grid coordinates (as saved in the ``.npz`` file).
    batch_size_f, batch_size_p:
        Number of functions per batch and number of query points per function.
    n_sensors:
        Coarse grid used for the branch input (flattened), like ``N_SENSORS``.
    rng_key:
        A ``jax.random`` key.
    """

    def __init__(self, q, u, x, y, batch_size_f, batch_size_p, n_sensors=16, rng_key=None):
        self.q = q
        self.u = u
        self.x = x
        self.y = y
        self.batch_size_f = batch_size_f
        self.batch_size_p = batch_size_p
        self.n_sensors = n_sensors
        self.key = rng_key
        self.q_sens = sensors(q, n_sensors)
        self.xmin, self.xmax = float(x[0]), float(x[-1])
        self.ymin, self.ymax = float(y[0]), float(y[-1])

    def __getitem__(self, index):
        self.key, subkey = random.split(self.key)
        return self.data_generation(subkey)

    def data_generation(self, key):
        key1, key2, key3 = random.split(key, 3)
        idx = random.randint(key1, (self.batch_size_f,), 0, self.q.shape[0])
        xq = random.uniform(key2, (self.batch_size_f, self.batch_size_p),
                            minval=self.xmin, maxval=self.xmax)
        yq = random.uniform(key3, (self.batch_size_f, self.batch_size_p),
                            minval=self.ymin, maxval=self.ymax)

        # u at the query points, one interpolation per function of the batch.
        u_pts = jax.vmap(lambda f, xx, yy: _interp(f, xx, yy, self.x, self.y))(
            self.u[idx], xq, yq
        )

        return {"q": self.q_sens[idx], "x": xq, "y": yq, "u": u_pts}
