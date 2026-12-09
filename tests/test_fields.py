"""Tests for the random input fields."""

import numpy as np

from pbml_data.fields import binary_field, gaussian_random_field, lognormal_field


def test_gaussian_random_field_stats():
    rng = np.random.default_rng(0)
    g = gaussian_random_field(48, 48, length_scale_x=6.0, length_scale_y=6.0, rng=rng)
    assert g.shape == (48, 48)
    assert abs(g.mean()) < 1e-6
    assert abs(g.std() - 1.0) < 0.05


def test_lognormal_field_is_positive_and_clipped():
    rng = np.random.default_rng(1)
    E = lognormal_field(32, 32, mean=1.0, std=0.3, length_scale_x=6.0,
                        length_scale_y=6.0, rng=rng, clip=(0.2, 5.0))
    assert E.shape == (32, 32)
    assert E.min() >= 0.2
    assert E.max() <= 5.0
    assert (E > 0).all()


def test_deterministic():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    a = gaussian_random_field(16, 16, 4.0, 4.0, rng1)
    b = gaussian_random_field(16, 16, 4.0, 4.0, rng2)
    assert np.array_equal(a, b)


def test_binary_field_is_discontinuous():
    rng = np.random.default_rng(0)
    f = binary_field(32, 32, length_scale_x=6.0, length_scale_y=6.0,
                     lo=0.5, hi=5.0, rng=rng)
    assert f.shape == (32, 32)
    # exactly two values -> a genuine jump discontinuity
    assert set(np.unique(f)) == {0.5, 5.0}
    # both phases are present
    assert (f == 0.5).any() and (f == 5.0).any()


def test_anisotropic_correlation_length():
    """A larger scale along x must make the field smoother in x than in y."""
    rng = np.random.default_rng(0)
    f = gaussian_random_field(64, 64, length_scale_x=10.0, length_scale_y=2.0, rng=rng)
    roughness_x = np.abs(np.diff(f, axis=1)).mean()   # variation along x
    roughness_y = np.abs(np.diff(f, axis=0)).mean()   # variation along y
    assert roughness_x < roughness_y


def test_length_scale_is_in_grid_points():
    """Larger length scales must give smoother (but still random) fields.

    Regression test: with the wrong wavenumber convention (fftfreq(n) * n) the
    filter wiped out every non-zero mode for L >= 9 (constant / NaN field) and
    L = 3 and L = 6 gave practically identical fields.
    """
    roughness = []
    for L in (3.0, 6.0, 12.0):
        f = gaussian_random_field(64, 64, length_scale_x=L, length_scale_y=L,
                                  rng=np.random.default_rng(0))
        assert np.isfinite(f).all()
        assert abs(f.std() - 1.0) < 1e-6
        roughness.append(np.abs(np.diff(f, axis=1)).mean())
    # roughly halving the roughness each time L doubles
    assert roughness[0] > 1.5 * roughness[1] > 2.25 * roughness[2]
