"""Each notebook's .ipynb carries the same text as its .py source."""

import pathlib

import jupytext
import nbformat
import pytest

NOTEBOOKS = sorted((pathlib.Path(__file__).resolve().parent.parent / "notebooks").glob("0*.py"))


@pytest.mark.parametrize("source", NOTEBOOKS, ids=lambda p: p.stem)
def test_ipynb_text_matches_py_source(source):
    py_cells = jupytext.read(source).cells
    ipynb_cells = nbformat.read(source.with_suffix(".ipynb"), as_version=4).cells
    for kind in ("markdown", "code"):
        expected = [c.source for c in py_cells if c.cell_type == kind]
        found = [c.source for c in ipynb_cells if c.cell_type == kind]
        assert found == expected, f"{source.name}: {kind} cells differ; run jupytext --update --to ipynb {source.name}"
