"""The numbers in the executed notebooks, results.json and results.tex agree."""
import json
import math
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402
import run_all  # noqa: E402

RESULTS = ROOT / "results" / "results.json"
pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="no canonical run yet")


def load():
    return json.loads(RESULTS.read_text())


def test_tex_macros_match_results_json():
    results = load()
    tex = make_tables.render(results)
    for name, (stem, key, kind) in make_tables.MACROS.items():
        if stem in results and key in results[stem]:
            expected = make_tables.format_value(results[stem][key], kind)
            assert f"\\newcommand{{{name}}}{{{expected}}}" in tex


@pytest.mark.parametrize(
    "ipynb", sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")), ids=lambda p: p.stem
)
def test_saved_notebook_outputs_match_results_json(ipynb):
    results = load()
    assert ipynb.stem in results, f"{ipynb.stem} missing from results.json"
    printed = run_all.printed_results(nbformat.read(ipynb, as_version=4))
    assert printed, "executed notebook has no RESULT lines"
    for key, text in printed.items():
        assert math.isclose(float(text), float(results[ipynb.stem][key]), rel_tol=1e-6), key
