"""2D heterogeneous linear elasticity: anti-plane shear (mode III).

Problem
-------
We solve the static anti-plane shear of a heterogeneous, isotropic, linearly
elastic solid on ``Omega = [-1, 1]^2``:

    div(mu grad w) + f = 0,        w = 0 on the boundary,

where ``w(x, y)`` is the *out-of-plane* displacement (the only non-zero
displacement component) and ``mu(x, y) = E(x, y) / (2 (1 + nu))`` is the shear
modulus. The material is heterogeneous through the Young's modulus field
``E(x, y)``; ``nu`` is the (constant) Poisson ratio and ``f`` is a body force.

Anti-plane shear is the "mode III" deformation of elasticity (think of a long
shaft in torsion, or a shear wave). It is a scalar version of elasticity, and
``div(mu grad w) = -f`` is exactly the same operator as Darcy flow
``div(k grad p) = -f`` that the original Fourier Neural Operator paper used as
its benchmark -- but here the parameter field is a *shear modulus*, not a
permeability.

The operator we want the network to learn is

    E(x, y)  ->  w(x, y)      (Young's modulus field -> out-of-plane displacement).

Intuitively: a clamped, heterogeneous shear layer is loaded by a fixed body
force; stiff regions deflect less. Input = Young's modulus field, output = deflection.

Solver
------
The equation is discretized with the *conservative* finite-difference scheme
(fluxes evaluated at half-nodes, with the modulus averaged to the half-node):

    [mu_{i+1/2} (w_{i+1} - w_i) - mu_{i-1/2} (w_i - w_{i-1})] / dx^2  + (y part).

This discretization is symmetric and positive-definite (unlike the naive
expanded form, which is not symmetric, or a stress-on-nodes form, which has a
checkerboard null-space). The linear system is then solved with the conjugate
gradient method, preconditioned by the diagonal (Jacobi). Devito compiles the
stencil to C; the conjugate-gradient loop itself is plain NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import warnings

import numpy as np

from devito import Eq, Function, Grid, Operator, configuration

from .fields import binary_field, lognormal_field

# The CG loop calls one compiled operator many times; silence the per-application
# "Operator ran in ..." log so the CLI output stays readable.
configuration["log-level"] = "WARNING"


@dataclass
class ElasticityConfig:
    """Parameters of the elasticity problem and of its solver."""

    nx: int = 64
    ny: int = 64
    # Material
    nu: float = 0.3                 # Poisson ratio (constant)
    field_kind: str = "binary"     # "binary" (discontinuous two-phase, default) or "lognormal"
    e_mean: float = 1.0             # mean of the log-normal stiffness field
    e_std: float = 0.3              # log-normal contrast of the stiffness field
    e_clip: tuple[float, float] = field(default_factory=lambda: (0.2, 5.0))
    e_lo: float = 0.5               # binary field: stiffness of the soft phase
    e_hi: float = 5.0               # binary field: stiffness of the stiff phase
    length_scale_x: float = 6.0     # correlation length of E along x, in grid points
    length_scale_y: float = 6.0     # correlation length of E along y, in grid points
    # Loading
    body_force: float = 1.0         # magnitude of the (downward) body force
    # Solver (conjugate gradient)
    n_iter: int = 500               # maximum CG iterations
    tol: float = 1e-8               # relative (preconditioned) residual tolerance
    seed: int = 0


def make_material_field(cfg: ElasticityConfig, rng: np.random.Generator) -> np.ndarray:
    """Draw one Young's modulus field ``E(x, y)`` (smooth log-normal or discontinuous)."""
    if cfg.field_kind == "binary":
        return binary_field(cfg.nx, cfg.ny, cfg.length_scale_x, cfg.length_scale_y,
                            cfg.e_lo, cfg.e_hi, rng)
    if cfg.field_kind == "lognormal":
        return lognormal_field(
            cfg.nx, cfg.ny, mean=cfg.e_mean, std=cfg.e_std,
            length_scale_x=cfg.length_scale_x, length_scale_y=cfg.length_scale_y,
            rng=rng, clip=cfg.e_clip,
        )
    raise ValueError(f"unknown field_kind {cfg.field_kind!r} (use 'lognormal' or 'binary')")


def _shear_modulus(e_field: np.ndarray, nu: float) -> np.ndarray:
    """Shear modulus ``mu = E / (2 (1 + nu))``."""
    return e_field / (2.0 * (1.0 + nu))


@lru_cache(maxsize=None)
def _compile_stencil(nx: int, ny: int):
    """Compile the Devito operator ``L(w) = div(mu grad w)`` once per grid size.

    The compiled stencil reads the modulus ``mu`` from a ``Function`` at run time,
    so the same compiled operator is reused for every sample (only its data
    changes). This avoids paying the JIT-compilation cost per sample.
    """
    grid = Grid(shape=(nx, ny), extent=(2.0, 2.0), origin=(-1.0, -1.0),
                dtype=np.float64)
    x, y = grid.dimensions
    hx, hy = x.spacing, y.spacing

    pw = Function(name="pw", grid=grid, space_order=2)   # input displacement
    lw = Function(name="lw", grid=grid, space_order=2)   # output L(w)
    mu_f = Function(name="mu", grid=grid, space_order=2)

    # Fluxes at half-nodes, with the modulus averaged to the half-node. The
    # *harmonic* mean is used because it is the correct interface flux when the
    # modulus is discontinuous (it reproduces the exact solution of a layered
    # material); for a smooth modulus it coincides with the arithmetic mean to
    # second order. This is the standard conservative (and symmetric) scheme.
    mux = 2.0 * mu_f * mu_f.shift(x, 1) / (mu_f + mu_f.shift(x, 1))
    muy = 2.0 * mu_f * mu_f.shift(y, 1) / (mu_f + mu_f.shift(y, 1))
    fx = mux * (pw.shift(x, 1) - pw) / hx
    fy = muy * (pw.shift(y, 1) - pw) / hy
    lw_expr = (fx - fx.shift(x, -1)) / hx + (fy - fy.shift(y, -1)) / hy
    op = Operator([Eq(lw, lw_expr)])
    return pw, lw, mu_f, op


def solve_elasticity(
    e_field: np.ndarray,
    cfg: ElasticityConfig | None = None,
    body_force_field: np.ndarray | None = None,
) -> np.ndarray:
    """Solve the anti-plane shear problem for one Young's modulus field.

    Parameters
    ----------
    e_field:
        Young's modulus field of shape ``(cfg.ny, cfg.nx)`` (axis 0 = y, axis 1 = x,
        the course convention).
    cfg:
        Problem/solver configuration (defaults are used when ``None``).
    body_force_field:
        Optional explicit body force ``f`` of shape ``(cfg.ny, cfg.nx)``. When
        ``None`` (the default), a uniform downward load of magnitude
        ``cfg.body_force`` is used. Mainly useful for testing with manufactured
        solutions.

    Returns
    -------
    w:
        The out-of-plane displacement field, shape ``(cfg.ny, cfg.nx)``.
    """
    cfg = cfg or ElasticityConfig()
    nx, ny = cfg.nx, cfg.ny
    if e_field.shape != (ny, nx):
        raise ValueError(f"e_field has shape {e_field.shape}, expected {(ny, nx)}")
    if body_force_field is not None and body_force_field.shape != (ny, nx):
        raise ValueError(
            f"body_force_field has shape {body_force_field.shape}, expected {(ny, nx)}"
        )

    dx = 2.0 / (nx - 1)
    dy = 2.0 / (ny - 1)

    # The public arrays use (ny, nx) with y on axis 0 (the course convention).
    # Devito indexes its grids (x, y), so internally we work in the transposed
    # (nx, ny) layout and transpose back at the end.
    mu = _shear_modulus(e_field, cfg.nu).T          # (nx, ny)
    pw, lw, mu_f, op = _compile_stencil(nx, ny)
    mu_f.data[:] = mu

    # --- Jacobi (diagonal) preconditioner, in the (nx, ny) layout. -------------
    # x is axis 0, y is axis 1. The half-node modulus uses the same harmonic
    # average as the stencil.
    def _harm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return 2.0 * a * b / (a + b)

    mux_r = _harm(mu, np.roll(mu, -1, axis=0))
    mux_l = _harm(mu, np.roll(mu, 1, axis=0))
    muy_u = _harm(mu, np.roll(mu, -1, axis=1))
    muy_d = _harm(mu, np.roll(mu, 1, axis=1))
    diag = (mux_r + mux_l) / dx**2 + (muy_u + muy_d) / dy**2

    # --- Body force, zero on the boundary. -------------------------------------
    if body_force_field is None:
        f = np.full((nx, ny), -cfg.body_force)
    else:
        f = body_force_field.T.astype(np.float64).copy()
    f[0, :] = f[-1, :] = f[:, 0] = f[:, -1] = 0.0

    # --- Conjugate gradient for A w = f, where A = -L is SPD. ------------------
    w = np.zeros((nx, ny))
    r = f.copy()                    # r = f - A w, with w = 0
    r[0, :] = r[-1, :] = r[:, 0] = r[:, -1] = 0.0
    z = r / diag
    p = z.copy()
    rz = float((r * z).sum())
    rz0 = rz if rz > 0 else 1.0
    converged = False

    for _ in range(cfg.n_iter):
        pw.data[:] = p
        op.apply()
        ap = -lw.data.copy()        # A p = -L(p)
        pap = float((p * ap).sum())
        alpha = rz / pap
        w += alpha * p
        r -= alpha * ap
        r[0, :] = r[-1, :] = r[:, 0] = r[:, -1] = 0.0
        z = r / diag
        rz_new = float((r * z).sum())
        if rz_new <= cfg.tol**2 * rz0:
            converged = True
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    if not converged:
        warnings.warn(
            f"conjugate gradient did not converge in {cfg.n_iter} iterations "
            f"(final preconditioned residual {np.sqrt(rz / rz0):.2e} > tol {cfg.tol}); "
            "increase cfg.n_iter or loosen cfg.tol",
            stacklevel=2,
        )

    return w.T   # back to (ny, nx)
