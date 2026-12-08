"""2D viscous Burgers equation solver (a simple, nonlinear fluid model).

Problem
-------
We solve the 2D viscous Burgers equations for a velocity field ``(u, v)``:

    du/dt + u du/dx + v du/dy = nu (d2u/dx2 + d2u/dy2)
    dv/dt + u dv/dx + v dv/dy = nu (d2v/dx2 + d2v/dy2)

on the doubly-periodic domain ``[-1, 1]^2``, from a random smooth initial
condition, up to a final time ``T``.

**Important:** every sample is integrated to the *same* final time ``T``
(``cfg.t_final``). The time step is adapted so that the last step lands exactly
on ``T``, so the dataset is ``initial condition -> solution at the same T`` for
all samples — this is what makes the operator ``(u0, v0) -> (u, v)(., T)``
well-defined for training.

Burgers is the Navier-Stokes momentum equation *without* the pressure and the
incompressibility constraint. It keeps the two ingredients that make fluid
problems interesting — nonlinear advection and viscous diffusion — while staying
short enough to read in one sitting and fast enough to generate hundreds of
samples.

The operator we want the network to learn is

    (u0, v0)(x, y)  ->  (u, v)(x, y, T),

i.e. "given the initial velocity, predict the velocity at time ``T``". The input
and output are both two-channel fields.

Solver
------
Explicit first-order-in-time scheme:

- advection:  upwind finite differences (stable, simple, dissipative);
- diffusion:  second-order central differences;
- periodicity: ``numpy.roll`` shifts, so the domain wraps around.

The time step is chosen automatically from the advective and diffusive
CFL conditions. We use NumPy rather than Devito here because the scheme is a
handful of array shifts, and ``numpy.roll`` makes periodic boundary conditions a
one-liner.

Note: first-order upwinding adds numerical diffusion of order ``~ |u| dx / 2``,
so the stored solution is effectively slightly *more* viscous than ``nu``
suggests. This is fine for a learning benchmark (the network simply learns the
numerical solution), but keep it in mind if you compare against a higher-order
solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fields import random_velocity_field


@dataclass
class BurgersConfig:
    """Parameters of the Burgers problem and of its solver."""

    nx: int = 64
    ny: int = 64
    # Physics
    nu: float = 0.02              # viscosity
    t_final: float = 1.0          # integration time
    # Initial condition
    ic_amplitude: float = 0.5     # max |velocity| of the initial field
    length_scale_x: float = 6.0   # smoothness of the initial field along x, in grid points
    length_scale_y: float = 6.0   # smoothness of the initial field along y, in grid points
    # Solver
    cfl: float = 0.5              # safety factor for the time step
    seed: int = 0


def make_initial_condition(
    cfg: BurgersConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one random initial velocity field ``(u0, v0)``."""
    u0 = random_velocity_field(
        cfg.nx, cfg.ny, cfg.ic_amplitude, cfg.length_scale_x, cfg.length_scale_y, rng
    )
    v0 = random_velocity_field(
        cfg.nx, cfg.ny, cfg.ic_amplitude, cfg.length_scale_x, cfg.length_scale_y, rng
    )
    return u0, v0


def _upwind_x(f: np.ndarray, vel: np.ndarray, dx: float) -> np.ndarray:
    """Upwind first derivative of ``f`` along x, advected by ``vel``.

    ``f`` is ``(ny, nx)``; x is the last axis. Where ``vel >= 0`` we use the
    backward difference (information flows from the left), otherwise the forward
    difference.
    """
    df_bwd = (f - np.roll(f, 1, axis=1)) / dx
    df_fwd = (np.roll(f, -1, axis=1) - f) / dx
    return np.where(vel >= 0.0, df_bwd, df_fwd)


def _upwind_y(f: np.ndarray, vel: np.ndarray, dy: float) -> np.ndarray:
    """Upwind first derivative of ``f`` along y, advected by ``vel``."""
    df_bwd = (f - np.roll(f, 1, axis=0)) / dy
    df_fwd = (np.roll(f, -1, axis=0) - f) / dy
    return np.where(vel >= 0.0, df_bwd, df_fwd)


def _laplacian(f: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Second-order central Laplacian on a periodic grid."""
    fxx = (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / dx**2
    fyy = (np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0)) / dy**2
    return fxx + fyy


def solve_burgers(
    u0: np.ndarray,
    v0: np.ndarray,
    cfg: BurgersConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evolve an initial velocity field to time ``cfg.t_final``.

    Returns the final velocity ``(u, v)``, each of shape ``(cfg.ny, cfg.nx)``.
    The final state is at exactly ``t = cfg.t_final`` (the last step is truncated
    so every sample ends at the same time ``T``).
    """
    cfg = cfg or BurgersConfig()
    if u0.shape != (cfg.ny, cfg.nx) or v0.shape != (cfg.ny, cfg.nx):
        raise ValueError(
            f"initial conditions have shape {u0.shape}/{v0.shape}, "
            f"expected {(cfg.ny, cfg.nx)}"
        )
    if cfg.nu <= 0:
        raise ValueError("viscosity `nu` must be positive")

    dx = 2.0 / cfg.nx
    dy = 2.0 / cfg.ny

    # Stable time step from the advective and diffusive CFL conditions.
    #  - advection (upwind, 2D):  (|u|/dx + |v|/dy) dt <= 1
    #  - diffusion (explicit, 2D): nu dt (1/dx^2 + 1/dy^2) <= 1/2
    umax = max(float(np.abs(u0).max()), float(np.abs(v0).max()), 1e-12)
    dt_adv = 1.0 / (umax / dx + umax / dy)
    dt_dif = min(dx, dy) ** 2 / (4.0 * cfg.nu)
    dt = cfg.cfl * min(dt_adv, dt_dif)

    u = u0.copy()
    v = v0.copy()
    t = 0.0
    while t < cfg.t_final - 1e-12:
        if t + dt > cfg.t_final:
            dt = cfg.t_final - t

        # Nonlinear advection (upwind), u and v each advected by (u, v).
        adv_u = u * _upwind_x(u, u, dx) + v * _upwind_y(u, v, dy)
        adv_v = u * _upwind_x(v, u, dx) + v * _upwind_y(v, v, dy)

        u = u + dt * (cfg.nu * _laplacian(u, dx, dy) - adv_u)
        v = v + dt * (cfg.nu * _laplacian(v, dx, dy) - adv_v)
        t += dt

    return u, v
