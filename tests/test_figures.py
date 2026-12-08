"""The publication figures: printed size and readable tick labels."""

import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(
    shutil.which("latex") is None or not (ROOT / "results" / "08_helmholtz_fno.npz").exists(),
    reason="needs a LaTeX installation and the saved results of a full run",
)


@pytest.fixture(scope="module")
def figures():
    import matplotlib

    matplotlib.use("Agg")
    import figstyle
    import make_figures
    import matplotlib.pyplot as plt

    width = figstyle.setup("notes")["textwidth_in"]
    made = {}
    for make in make_figures.FIGURES:
        fig = make(width)
        fig.canvas.draw()
        made[make.__name__] = fig
    yield width, made
    plt.close("all")


def test_figures_are_printed_at_the_text_width(figures):
    width, made = figures
    for name, fig in made.items():
        assert abs(fig.get_size_inches()[0] - width) < 1e-6, name


def test_tick_labels_do_not_overlap(figures):
    _, made = figures
    for name, fig in made.items():
        renderer = fig.canvas.get_renderer()
        for i, ax in enumerate(fig.axes):
            for axis in (ax.xaxis, ax.yaxis):
                boxes = [t.get_window_extent(renderer) for t in axis.get_ticklabels(which="both")
                         if t.get_visible() and t.get_text()]
                overlaps = sum(1 for k, a in enumerate(boxes) for b in boxes[k + 1:] if a.overlaps(b))
                assert overlaps == 0, f"{name}, axes {i}, {axis.axis_name} axis: {overlaps} overlapping labels"


def test_legends_sit_outside_every_axes(figures):
    _, made = figures
    for name, fig in made.items():
        renderer = fig.canvas.get_renderer()
        legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
        for legend in legends:
            box = legend.get_window_extent(renderer)
            for i, ax in enumerate(fig.axes):
                assert not box.overlaps(ax.get_window_extent(renderer)), f"{name}: a legend overlaps axes {i}"
