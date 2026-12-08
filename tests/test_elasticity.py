"""Tests for the elasticity (anti-plane shear) solver."""

import numpy as np
import pytest

from pbml_data.elasticity import (
    ElasticityConfig,
    _compile_stencil,
    _shear_modulus,
    make_material_field,
    solve_elasticity,
)


@pytest.fixture
def cfg():
    return ElasticityConfig(nx=32, ny=32, tol=1e-8, n_iter=500)


def _apply_stencil(w, mu, nx, ny):
    """Apply the same conservative stencil L(w) = div(mu grad w).

    ``w`` and ``mu`` are in the public ``(ny, nx)`` layout; the helper transposes
    to Devito's ``(nx, ny)`` and back.
    """
    pw, lw, mu_f, op = _compile_stencil(nx, ny)
    mu_f.data[:] = mu.T
    pw.data[:] = w.T
    op.apply()
    return lw.data.T


def test_solver_shape_and_boundary(cfg):
    E = make_material_field(cfg, np.random.default_rng(0))
    w = solve_elasticity(E, cfg)
    assert w.shape == (cfg.ny, cfg.nx)
    assert np.isfinite(w).all()
    # clamped boundary
    assert abs(w[0, :]).max() < 1e-12
    assert abs(w[-1, :]).max() < 1e-12
    assert abs(w[:, 0]).max() < 1e-12
    assert abs(w[:, -1]).max() < 1e-12
    # uniform downward load -> negative (downward) deflection
    assert w.max() < 1e-12
    assert w.min() < 0


def test_residual_is_small(cfg):
    """The returned field should satisfy the discretized PDE to high accuracy."""
    E = make_material_field(cfg, np.random.default_rng(1))
    w = solve_elasticity(E, cfg)
    mu = _shear_modulus(E, cfg.nu)
    Lw = _apply_stencil(w, mu, cfg.nx, cfg.ny)
    f = np.full((cfg.ny, cfg.nx), -cfg.body_force)
    f[0, :] = f[-1, :] = f[:, 0] = f[:, -1] = 0.0
    residual = Lw + f
    residual[0, :] = residual[-1, :] = residual[:, 0] = residual[:, -1] = 0.0
    assert abs(residual).max() < 1e-5


def test_manufactured_solution(cfg):
    """Recover an *asymmetric* w* from its manufactured body force.

    The solution ``sin(pi x) sin(2 pi y)`` is deliberately not symmetric under
    x <-> y, so any axis-transposition bug is caught by this test.
    """
    nx, ny = cfg.nx, cfg.ny
    E = make_material_field(cfg, np.random.default_rng(2))
    mu = _shear_modulus(E, cfg.nu)

    xs = np.linspace(-1, 1, nx)
    ys = np.linspace(-1, 1, ny)
    w_star = np.outer(np.sin(2 * np.pi * ys), np.sin(np.pi * xs))  # (ny, nx)

    f = -_apply_stencil(w_star, mu, nx, ny)

    w = solve_elasticity(E, cfg, body_force_field=f)
    assert abs(w - w_star).max() < 1e-4


def test_stiffer_region_deflects_less(cfg):
    """Physical sanity: making the material stiffer reduces the deflection."""
    E_soft = np.full((cfg.ny, cfg.nx), 0.5)
    E_stiff = np.full((cfg.ny, cfg.nx), 2.0)
    w_soft = solve_elasticity(E_soft, cfg)
    w_stiff = solve_elasticity(E_stiff, cfg)
    assert abs(w_soft).max() > abs(w_stiff).max()


def test_non_square_grid():
    """A non-square grid must work and keep the correct (ny, nx) layout."""
    cfg = ElasticityConfig(nx=16, ny=8, tol=1e-8)
    E = make_material_field(cfg, np.random.default_rng(5))
    w = solve_elasticity(E, cfg)
    assert w.shape == (8, 16)
    assert np.isfinite(w).all()
    assert abs(w[0, :]).max() < 1e-12
    assert abs(w[:, 0]).max() < 1e-12


def test_wrong_shape_raises():
    cfg = ElasticityConfig(nx=16, ny=8)
    with pytest.raises(ValueError):
        solve_elasticity(np.ones((cfg.nx, cfg.ny)), cfg)  # (nx, ny) instead of (ny, nx)


def test_binary_field_solver():
    """A discontinuous (two-phase) stiffness field must solve cleanly."""
    cfg = ElasticityConfig(nx=32, ny=32, field_kind="binary",
                           e_lo=0.5, e_hi=10.0, tol=1e-8)
    E = make_material_field(cfg, np.random.default_rng(6))
    assert set(np.unique(E)) == {0.5, 10.0}
    w = solve_elasticity(E, cfg)
    assert np.isfinite(w).all()
    assert abs(w[0, :]).max() < 1e-12  # boundary still clamped

    # residual of the discretized PDE must be small (validates the harmonic-mean
    # interface flux, which is the correct one for a discontinuous modulus)
    mu = _shear_modulus(E, cfg.nu)
    Lw = _apply_stencil(w, mu, cfg.nx, cfg.ny)
    f = np.full((cfg.ny, cfg.nx), -cfg.body_force)
    f[0, :] = f[-1, :] = f[:, 0] = f[:, -1] = 0.0
    residual = Lw + f
    residual[0, :] = residual[-1, :] = residual[:, 0] = residual[:, -1] = 0.0
    assert abs(residual).max() < 1e-5


def test_binary_stiff_phase_deflects_less():
    """With a very high stiffness contrast, soft regions deflect far more."""
    cfg = ElasticityConfig(nx=48, ny=48, field_kind="binary",
                           e_lo=0.1, e_hi=20.0, tol=1e-8)
    E = make_material_field(cfg, np.random.default_rng(7))
    w = solve_elasticity(E, cfg)
    w_soft = abs(w[E == 0.1]).max()
    w_stiff = abs(w[E == 20.0]).max()
    assert w_soft > w_stiff
