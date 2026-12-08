"""Plotting helpers (matplotlib is imported lazily, so this module is optional).

The elasticity problem is anti-plane shear: the sheet deforms *out of plane* by
``w(x, y)``, and the stress at each point is the in-plane shear traction

    tau = mu grad w,      mu = E / (2 (1 + nu)).

``plot_deformed_sheet`` draws the deformed sheet as a 3-D surface (height = w)
and overlays the stress vectors ``tau`` on it.
"""

from __future__ import annotations

import numpy as np


def stress_vector(w: np.ndarray, e_field: np.ndarray, nu: float = 0.3):
    """Return the shear-stress vector field ``tau = mu grad w``.

    ``w`` and ``e_field`` have shape ``(ny, nx)``. Returns ``(tau_x, tau_y)``,
    the two components of the in-plane traction, each ``(ny, nx)``.
    """
    mu = e_field / (2.0 * (1.0 + nu))
    dy = 2.0 / (w.shape[0] - 1)
    dx = 2.0 / (w.shape[1] - 1)
    dwy, dwx = np.gradient(w, dy, dx)   # gradient along y (axis 0) and x (axis 1)
    return mu * dwx, mu * dwy


def plot_deformed_sheet(
    e_field: np.ndarray,
    w: np.ndarray,
    nu: float = 0.3,
    title: str = "Deformed sheet with shear-stress vectors",
    step: int = 3,
    ax=None,
):
    """3-D plot of the deformed sheet ``z = w(x, y)`` with stress vectors on it.

    Parameters
    ----------
    e_field, w:
        Stiffness field and out-of-plane displacement, both ``(ny, nx)``.
    nu:
        Poisson ratio (to compute the shear modulus).
    step:
        Draw one stress vector every ``step`` grid points (subsample).
    ax:
        Optional matplotlib 3-D axes; created if ``None``.
    """
    import matplotlib.pyplot as plt

    ny, nx = w.shape
    x = np.linspace(-1.0, 1.0, nx)
    y = np.linspace(-1.0, 1.0, ny)
    X, Y = np.meshgrid(x, y)

    tau_x, tau_y = stress_vector(w, e_field, nu)

    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

    # The deformed sheet: surface height = displacement w, colored by w.
    surf = ax.plot_surface(X, Y, w, cmap="plasma", edgecolor="none",
                           rstride=1, cstride=1, alpha=0.95)

    # Stress vectors drawn on the surface (in-plane arrows, lifted to z = w).
    sl = slice(None, None, step)
    ax.quiver(X[sl, sl], Y[sl, sl], w[sl, sl],
              tau_x[sl, sl], tau_y[sl, sl], np.zeros_like(w[sl, sl]),
              length=0.18, color="k", linewidth=0.7, arrow_length_ratio=0.2)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("w (out-of-plane displacement)")
    ax.set_title(title)
    ax.view_init(elev=30, azim=-60)
    return ax
