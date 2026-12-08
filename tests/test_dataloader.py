"""Tests for dataset generation, saving and the JAX dataloader."""

import json
import os

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pbml_data.burgers import BurgersConfig
from pbml_data.dataloader import (
    DeepONetSampler,
    FNOSampler,
    _interp,
    load_dataset,
    sensors,
)
from pbml_data.elasticity import ElasticityConfig
from pbml_data.generate import (
    generate_burgers_dataset,
    generate_elasticity_dataset,
    save_dataset,
)


@pytest.fixture
def elasticity_file(tmp_path):
    cfg = ElasticityConfig(nx=16, ny=16)
    data, meta = generate_elasticity_dataset(4, cfg, verbose=False)
    path = str(tmp_path / "elasticity.npz")
    save_dataset(path, data, meta)
    return path, meta


@pytest.fixture
def burgers_file(tmp_path):
    cfg = BurgersConfig(nx=16, ny=16)
    data, meta = generate_burgers_dataset(4, cfg, verbose=False)
    path = str(tmp_path / "burgers.npz")
    save_dataset(path, data, meta)
    return path, meta


def test_elasticity_dataset_shapes():
    cfg = ElasticityConfig(nx=16, ny=16)
    data, meta = generate_elasticity_dataset(4, cfg, verbose=False)
    assert data["q"].shape == (4, 16, 16)
    assert data["u"].shape == (4, 16, 16)
    assert data["x"].shape == (16,)
    assert meta["problem"] == "elasticity"


def test_burgers_dataset_shapes():
    cfg = BurgersConfig(nx=16, ny=16)
    data, meta = generate_burgers_dataset(4, cfg, verbose=False)
    assert data["q"].shape == (4, 16, 16, 2)
    assert data["u"].shape == (4, 16, 16, 2)


def test_load_elasticity(elasticity_file):
    path, meta = elasticity_file
    data, meta_loaded = load_dataset(path)
    assert data["q"].shape == (4, 16, 16)
    assert data["u"].shape == (4, 16, 16)
    assert isinstance(data["q"], jnp.ndarray)
    assert meta_loaded["problem"] == "elasticity"
    assert meta_loaded["n_samples"] == 4


def test_load_burgers(burgers_file):
    path, _ = burgers_file
    data, meta = load_dataset(path)
    assert data["q"].shape == (4, 16, 16, 2)
    assert meta["problem"] == "burgers"


def test_fno_sampler(elasticity_file):
    path, _ = elasticity_file
    data, _ = load_dataset(path)
    sampler = FNOSampler(data["q"], data["u"], batch_size=2, rng_key=random.PRNGKey(0))
    batch = next(iter(sampler))
    assert batch["q"].shape == (2, 16, 16)
    assert batch["u"].shape == (2, 16, 16)


def test_fno_sampler_burgers(burgers_file):
    path, _ = burgers_file
    data, _ = load_dataset(path)
    sampler = FNOSampler(data["q"], data["u"], batch_size=2, rng_key=random.PRNGKey(0))
    batch = next(iter(sampler))
    assert batch["q"].shape == (2, 16, 16, 2)


def test_deeponet_sampler(elasticity_file):
    path, _ = elasticity_file
    data, _ = load_dataset(path)
    sampler = DeepONetSampler(
        data["q"], data["u"], data["x"], data["y"],
        batch_size_f=2, batch_size_p=5, n_sensors=8, rng_key=random.PRNGKey(0),
    )
    batch = next(iter(sampler))
    assert batch["q"].shape == (2, 8 * 8)          # sensor values, flattened
    assert batch["x"].shape == (2, 5)
    assert batch["y"].shape == (2, 5)
    assert batch["u"].shape == (2, 5)              # u at the query points


def test_sensors_downsample():
    q = jnp.ones((3, 16, 16))
    qs = sensors(q, 8)
    assert qs.shape == (3, 64)
    qc = jnp.ones((3, 16, 16, 2))
    qsc = sensors(qc, 8)
    assert qsc.shape == (3, 64 * 2)


def test_meta_is_json_roundtrippable(elasticity_file):
    path, _ = elasticity_file
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"][()]))
    assert meta["problem"] == "elasticity"


def test_save_dataset_creates_parent_directory(tmp_path):
    """`--out data/...` must work even when the directory does not exist yet."""
    cfg = ElasticityConfig(nx=8, ny=8)
    data, meta = generate_elasticity_dataset(2, cfg, verbose=False)
    out = str(tmp_path / "nested" / "dir" / "elasticity.npz")
    save_dataset(out, data, meta)   # nested/dir does not exist beforehand
    assert os.path.exists(out)


def test_interp_axis_convention():
    """_interp must sample a (ny, nx) field at the correct (x, y) coordinates.

    The test field f(x, y) = 3x + 2y is *not* symmetric under x <-> y, so a
    transposed layout would give a wrong value.
    """
    nx, ny = 8, 6
    x = jnp.linspace(-1.0, 1.0, nx)
    y = jnp.linspace(-1.0, 1.0, ny)
    xx, yy = jnp.meshgrid(x, y)  # (ny, nx)
    field = 3.0 * xx + 2.0 * yy    # f(x, y)

    xq = jnp.array([0.0, -1.0, 1.0])
    yq = jnp.array([0.0, 1.0, -1.0])
    out = _interp(field, xq, yq, x, y)
    expected = 3.0 * xq + 2.0 * yq
    assert jnp.allclose(out, expected, atol=1e-5)
