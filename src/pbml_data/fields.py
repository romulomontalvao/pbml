"""Random input fields for the two parametric problems.

Both problems are "operator learning" tasks: the network must learn the map
from a *random input field* to the corresponding *solution field*.

- Elasticity : input = Young's modulus field ``E(x, y)`` (a positive, smooth,
  log-normal random field). Output = displacement field.
- Burgers    : input = initial velocity field ``(u0, v0)(x, y)`` (a smooth,
  periodic random field). Output = velocity at a later time.

All random fields are built as *Gaussian random fields* (GRF) with a Fourier
method: generate white noise, multiply it by a filter in Fourier space, and
invert the transform. This is fast (FFT), only needs NumPy, and gives smooth
fields with a controlled correlation length — independently in ``x`` and ``y``,
so the fields can be anisotropic (elongated along one axis).
"""

from __future__ import annotations

import numpy as np


def gaussian_random_field(
    nx: int,
    ny: int,
    length_scale_x: float,
    length_scale_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a zero-mean, unit-variance Gaussian random field.

    The field has shape ``(ny, nx)`` and follows the **course convention** for a
    2-D field: axis 0 is ``y`` (the rows) and axis 1 is ``x`` (the columns), so
    ``field[j, i] = f(x_i, y_j)``, matching ``plt.contourf(x, y, field)`` and the
    ``grid_eval`` helper in the course notebooks.

    The field is periodic (it is built from a discrete Fourier series), which is
    exactly what the Burgers problem needs; for the elasticity problem the
    periodicity of the input field is irrelevant.

    Parameters
    ----------
    nx, ny:
        Number of grid points in the x and y directions.
    length_scale_x, length_scale_y:
        Correlation lengths (in grid points) along x and y. Larger = smoother;
        using different values makes the field anisotropic (elongated features).
    rng:
        A ``numpy.random.Generator`` instance (the source of randomness).
    """
    # Angular wavenumbers, in radians per grid point (k = 2*pi*j/n). This is the
    # correct convention: the lowest non-zero mode has wavenumber 2*pi/n, so the
    # Gaussian filter exp(-(L*k)^2 / 2) keeps features of size ~L grid points.
    # (Using fftfreq(n)*n -- integer cycles per domain -- over-scales k by a
    # factor of ~n/2pi and wipes out every non-zero mode for L >= 9, leaving a
    # constant or NaN field.)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny)

    # Gaussian low-pass filter, with independent correlation lengths in x and y.
    filt = np.exp(-0.5 * ((length_scale_x * kx)[None, :] ** 2
                          + (length_scale_y * ky)[:, None] ** 2))

    # White noise in Fourier space, filtered and transformed back.
    noise = rng.standard_normal((ny, nx))
    field = np.fft.ifft2(np.fft.fft2(noise) * filt).real

    # Standardize to zero mean and unit standard deviation.
    field -= field.mean()
    field /= field.std()
    return field


def lognormal_field(
    nx: int,
    ny: int,
    mean: float,
    std: float,
    length_scale_x: float,
    length_scale_y: float,
    rng: np.random.Generator,
    clip: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return a positive, log-normal random field ``E(x, y)`` of shape ``(ny, nx)``.

    A log-normal field is ``E = mean * exp(std * g)`` where ``g`` is a standard
    Gaussian field and ``std`` is the *log*-standard-deviation (the contrast):
    ``std = 0.3`` makes ``E`` vary by roughly a factor ``exp(0.3) ~ 1.35`` around
    its mean, and it is always positive, which a stiffness field must be.
    """
    g = gaussian_random_field(nx, ny, length_scale_x, length_scale_y, rng)
    field = mean * np.exp(std * g)
    if clip is not None:
        field = np.clip(field, clip[0], clip[1])
    return field


def random_velocity_field(
    nx: int,
    ny: int,
    amplitude: float,
    length_scale_x: float,
    length_scale_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return one component of a random initial velocity field, shape ``(ny, nx)``.

    This is a Gaussian field scaled to have maximum absolute value ~ ``amplitude``,
    so that the Burgers solution stays smooth over the integration time.
    """
    g = gaussian_random_field(nx, ny, length_scale_x, length_scale_y, rng)
    return amplitude * g / max(abs(g).max(), 1e-12)


def binary_field(
    nx: int,
    ny: int,
    length_scale_x: float,
    length_scale_y: float,
    lo: float,
    hi: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a two-phase (piecewise-constant) field of shape ``(ny, nx)``.

    A smooth Gaussian field is thresholded at zero, giving a sharp interface (a
    *jump discontinuity*) between two phases: the value is ``hi`` where the
    Gaussian field is non-negative and ``lo`` otherwise. ``length_scale_x`` /
    ``length_scale_y`` control the characteristic size of the phases in each
    direction (smaller = finer structure).

    This is the "composite material" analogue of a smooth ``lognormal_field``:
    useful for testing whether an operator network can handle discontinuous
    coefficients.
    """
    g = gaussian_random_field(nx, ny, length_scale_x, length_scale_y, rng)
    return np.where(g >= 0.0, hi, lo)
