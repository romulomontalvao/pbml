"""Tests for the Burgers solver."""

import numpy as np
import pytest

from pbml_data.burgers import BurgersConfig, make_initial_condition, solve_burgers


def test_shape_and_finite():
    cfg = BurgersConfig(nx=32, ny=32)
    rng = np.random.default_rng(0)
    u0, v0 = make_initial_condition(cfg, rng)
    u, v = solve_burgers(u0, v0, cfg)
    assert u.shape == (cfg.ny, cfg.nx)
    assert v.shape == (cfg.ny, cfg.nx)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    # solution has not blown up (bounded by the initial amplitude roughly)
    assert abs(u).max() < 2.0 * cfg.ic_amplitude + 1e-6
    assert abs(v).max() < 2.0 * cfg.ic_amplitude + 1e-6


def test_translation_equivariance():
    """The periodic scheme must be translation invariant: shifting the IC shifts
    the solution by the same amount."""
    cfg = BurgersConfig(nx=32, ny=32)
    rng = np.random.default_rng(1)
    u0, v0 = make_initial_condition(cfg, rng)
    u, v = solve_burgers(u0, v0, cfg)

    u0s = np.roll(u0, 3, axis=1)
    v0s = np.roll(v0, 3, axis=1)
    us, vs = solve_burgers(u0s, v0s, cfg)

    assert np.allclose(np.roll(u, 3, axis=1), us, atol=1e-12)
    assert np.allclose(np.roll(v, 3, axis=1), vs, atol=1e-12)


def test_deterministic():
    cfg = BurgersConfig(nx=16, ny=16)
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    u0a, v0a = make_initial_condition(cfg, rng1)
    u0b, v0b = make_initial_condition(cfg, rng2)
    assert np.array_equal(u0a, u0b)
    assert np.array_equal(v0a, v0b)
    assert np.array_equal(solve_burgers(u0a, v0a, cfg), solve_burgers(u0b, v0b, cfg))


def test_diffusion_smooths():
    """A very viscous run should damp high frequencies (smooth the field)."""
    cfg = BurgersConfig(nx=32, ny=32, nu=1.0, t_final=0.5, ic_amplitude=0.5)
    rng = np.random.default_rng(2)
    u0, v0 = make_initial_condition(cfg, rng)
    u, v = solve_burgers(u0, v0, cfg)
    # after strong diffusion, the field is much smaller than the IC
    assert abs(u).max() < abs(u0).max()


def test_non_square_grid():
    """A non-square grid must work with the (ny, nx) layout."""
    cfg = BurgersConfig(nx=16, ny=8)
    rng = np.random.default_rng(3)
    u0, v0 = make_initial_condition(cfg, rng)
    assert u0.shape == (8, 16)
    u, v = solve_burgers(u0, v0, cfg)
    assert u.shape == (8, 16)
    assert np.isfinite(u).all() and np.isfinite(v).all()


def test_zero_viscosity_raises():
    cfg = BurgersConfig(nx=8, ny=8, nu=0.0)
    u0 = np.zeros((8, 8))
    with pytest.raises(ValueError):
        solve_burgers(u0, u0.copy(), cfg)


def test_final_time_is_respected():
    """The returned state must be at exactly ``t = t_final``.

    For a tiny-amplitude single Fourier mode the advection term is negligible, so
    the field simply diffuses: ``u(t) = u0 * exp(-nu * k^2 * t)`` with
    ``k^2 = 2 pi^2`` for ``sin(pi x) sin(pi y)`` on ``[-1,1]^2``. Checking this
    decay confirms the solver advances to ``t_final`` (and not some other time).
    """
    nx = ny = 32
    nu, t_final, A = 0.1, 1.0, 1e-4
    xs = np.linspace(-1, 1, nx, endpoint=False)
    ys = np.linspace(-1, 1, ny, endpoint=False)
    u0 = A * np.outer(np.sin(np.pi * ys), np.sin(np.pi * xs))
    v0 = np.zeros_like(u0)
    cfg = BurgersConfig(nx=nx, ny=ny, nu=nu, t_final=t_final)
    u, v = solve_burgers(u0, v0, cfg)

    decay = np.exp(-nu * 2.0 * np.pi**2 * t_final)
    # loose tolerance: forward Euler + upwind numerical diffusion are ~O(dt), O(dx)
    assert abs(u.max() / (A * decay) - 1.0) < 0.10
