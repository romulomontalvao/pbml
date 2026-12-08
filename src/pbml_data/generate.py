"""Batch data generation for the two problems.

This is the "classical solver" part: for each random input field it runs the PDE
solver once and records the input/output pair. The output is a plain
``.npz`` file that the JAX dataloader (``dataloader.py``) reads back, so data
generation and model training are cleanly separated.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .burgers import BurgersConfig, make_initial_condition, solve_burgers
from .elasticity import ElasticityConfig, make_material_field, solve_elasticity


def generate_elasticity_dataset(
    n_samples: int,
    cfg: ElasticityConfig | None = None,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict]:
    """Generate ``n_samples`` elasticity input/output pairs.

    The random seed is ``cfg.seed`` (set it for reproducible datasets).

    Returns ``(data, meta)`` where ``data`` maps

    - ``"q"`` -> ``E(x, y)`` (Young's modulus field), shape ``(n_samples, ny, nx)``
    - ``"u"`` -> ``w(x, y)`` (displacement),    shape ``(n_samples, ny, nx)``
    - ``"x"`` -> grid coordinates,              shape ``(nx,)``
    - ``"y"`` -> grid coordinates,              shape ``(ny,)``

    and ``meta`` is a small dict of scalars describing the configuration.
    """
    cfg = cfg or ElasticityConfig()
    rng = np.random.default_rng(cfg.seed)

    q = np.empty((n_samples, cfg.ny, cfg.nx), dtype=np.float64)
    u = np.empty((n_samples, cfg.ny, cfg.nx), dtype=np.float64)

    for i in range(n_samples):
        e_field = make_material_field(cfg, rng)
        u[i] = solve_elasticity(e_field, cfg)
        q[i] = e_field
        if verbose and (i + 1) % 50 == 0:
            print(f"  elasticity: {i + 1}/{n_samples} samples")

    x = np.linspace(-1.0, 1.0, cfg.nx)
    y = np.linspace(-1.0, 1.0, cfg.ny)
    data = {"q": q, "u": u, "x": x, "y": y}
    meta = {"problem": "elasticity", "n_samples": n_samples, **cfg.__dict__}
    return data, meta


def generate_burgers_dataset(
    n_samples: int,
    cfg: BurgersConfig | None = None,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict]:
    """Generate ``n_samples`` Burgers input/output pairs.

    The random seed is ``cfg.seed`` (set it for reproducible datasets).

    Returns ``(data, meta)`` where ``data`` maps

    - ``"q"`` -> initial velocity ``(u0, v0)``, shape ``(n_samples, ny, nx, 2)``
    - ``"u"`` -> final velocity ``(u, v)`` at the *same* time ``T = cfg.t_final``,
      shape ``(n_samples, ny, nx, 2)``
    - ``"x"`` -> grid coordinates,            shape ``(nx,)``
    - ``"y"`` -> grid coordinates,            shape ``(ny,)``

    Every sample is integrated to the same final time ``T``, so ``q`` is the
    initial condition and ``u`` is the state at ``t = T`` for all samples.

    The trailing axis is the channel (component) axis, so ``q[..., 0]`` is the
    first velocity component ``u0`` and ``q[..., 1]`` is ``v0``.
    """
    cfg = cfg or BurgersConfig()
    rng = np.random.default_rng(cfg.seed)

    q = np.empty((n_samples, cfg.ny, cfg.nx, 2), dtype=np.float64)
    u = np.empty((n_samples, cfg.ny, cfg.nx, 2), dtype=np.float64)

    for i in range(n_samples):
        u0, v0 = make_initial_condition(cfg, rng)
        u_f, v_f = solve_burgers(u0, v0, cfg)
        q[i, ..., 0] = u0
        q[i, ..., 1] = v0
        u[i, ..., 0] = u_f
        u[i, ..., 1] = v_f
        if verbose and (i + 1) % 50 == 0:
            print(f"  burgers: {i + 1}/{n_samples} samples")

    # Periodic grid: the endpoint is not duplicated.
    x = np.linspace(-1.0, 1.0, cfg.nx, endpoint=False)
    y = np.linspace(-1.0, 1.0, cfg.ny, endpoint=False)
    data = {"q": q, "u": u, "x": x, "y": y}
    meta = {"problem": "burgers", "n_samples": n_samples, **cfg.__dict__}
    return data, meta


def save_dataset(
    path: str,
    data: dict[str, np.ndarray],
    meta: dict,
    dtype: np.dtype = np.float32,
) -> None:
    """Write a generated dataset to a single ``.npz`` file.

    Fields are stored in ``dtype`` (default float32, the convention used by JAX
    and by the course notebooks) to keep files small. The configuration is kept
    as a JSON string under the ``"meta"`` key. The parent directory of ``path``
    is created if it does not exist.
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    arrays = {k: np.asarray(v, dtype=dtype) for k, v in data.items()}
    arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(path, **arrays)
