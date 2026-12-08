"""Tests for the notebook runner and the LaTeX table generator."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402
import run_all  # noqa: E402

DUMMY = '''# %%
import json, os, pathlib
QUICK = os.environ.get("PBML_QUICK") == "1"
out = pathlib.Path(os.environ.get("PBML_RESULTS_DIR", "../results"))
out.mkdir(parents=True, exist_ok=True)
results = {"n_params": 7, "quick": int(QUICK), "rel_l2": 0.0123}
(out / "99_dummy.json").write_text(json.dumps(results))
for k, v in results.items():
    print(f"RESULT {k} = {v}")
'''


def test_execute_notebook_writes_results_and_outputs(tmp_path):
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    (nb_dir / "99_dummy.py").write_text(DUMMY)
    res_dir = tmp_path / "results"
    nb = run_all.execute_notebook(nb_dir / "99_dummy.py", res_dir, quick=True)
    data = json.loads((res_dir / "99_dummy.json").read_text())
    assert data == {"n_params": 7, "quick": 1, "rel_l2": 0.0123}
    assert run_all.printed_results(nb) == {"n_params": "7", "quick": "1", "rel_l2": "0.0123"}


def test_merge_results_adds_meta_and_keys_by_stem(tmp_path):
    (tmp_path / "01_a.json").write_text(json.dumps({"x": 1.0}))
    (tmp_path / "02_b.json").write_text(json.dumps({"y": 2}))
    merged = run_all.merge_results(tmp_path)
    assert merged["01_a"] == {"x": 1.0}
    assert merged["02_b"] == {"y": 2}
    for key in ("jax", "flax", "optax", "python", "platform", "processor", "date"):
        assert key in merged["meta"]
    assert json.loads((tmp_path / "results.json").read_text()) == merged


@pytest.mark.parametrize(
    "value, kind, expected",
    [
        (0.02004, "pct", r"2.0\%"),
        (0.0070, "pct", r"0.70\%"),
        (0.4512, "pct", r"45\%"),
        (0.00131, "sci", r"1.3\times10^{-3}"),
        (1.4419, "fixed2", "1.44"),
        (0.9812, "fixed2", "0.98"),
        (0.98912, "fixed3", "0.989"),
        (1.34, "fixed1", "1.3"),
        (2368001, "int", "2{,}368{,}001"),
        (1153, "int", "1{,}153"),
    ],
)
def test_format_value(value, kind, expected):
    assert make_tables.format_value(value, kind) == expected


def test_macro_names_are_letters_only_and_unique():
    names = list(make_tables.MACROS)
    assert len(names) == len(set(names))
    for name in names:
        assert re.fullmatch(r"\\res[A-Za-z]+", name), name


def test_render_skips_missing_entries():
    results = {"01_toy_supervised": {"rel_l2": 1.4419}}
    tex = make_tables.render(results)
    assert r"\newcommand{\resSupRelErr}{1.44}" in tex
    assert "resInvKsq" not in tex


def test_macro_table_has_no_duplicate_keys():
    """A repeated key in the MACROS literal silently overrides the first one."""
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(__file__).parents[1].joinpath("scripts/make_tables.py").read_text())
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(getattr(t, "id", None) == "MACROS" for t in targets):
            keys = [k.value for k in node.value.keys]
            assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})
            return
    raise AssertionError("MACROS not found")


def test_sources_have_no_control_characters():
    """A stray backslash escape (e.g. '\\a' in '\\approx') leaves invisible control characters behind."""
    import pathlib
    import re

    root = pathlib.Path(__file__).parents[1]
    bad = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    files = sorted(root.glob("notebooks/*.py")) + sorted(root.glob("notebooks/*.ipynb"))
    hits = [f"{f.name}:{i}" for f in files for i, line in enumerate(f.read_text().splitlines(), 1) if bad.search(line)]
    assert not hits, hits
