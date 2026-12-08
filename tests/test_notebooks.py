"""Quick run of every course notebook (short training) and check its parameter count."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_all  # noqa: E402

NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.py"))

EXPECTED_PARAMS = {
    "01_toy_supervised": 1153,
    "02_toy_physics_informed": 1153,
    "03_toy_fourier_features": 2161,
    "04_helmholtz_forward": 3297,
    "05_helmholtz_inverse": 3298,
    "06_helmholtz_deeponet": 49921,
    "07_helmholtz_pi_deeponet": 49921,
    "08_helmholtz_fno": 2368001,
}


def test_notebooks_exist():
    assert NOTEBOOKS, "no notebooks found in notebooks/"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_quick_run(path, tmp_path):
    nb = run_all.execute_notebook(path, tmp_path, quick=True)
    data = json.loads((tmp_path / f"{path.stem}.json").read_text())
    if path.stem in EXPECTED_PARAMS:
        assert data["n_params"] == EXPECTED_PARAMS[path.stem]
    for key in ("num_steps", "wall_time_s"):
        assert key in data or path.stem == "00_jax_primer"
    text = run_all.all_output_text(nb)
    assert "Successfully installed" not in text, "the Colab install cell ran outside Colab"
