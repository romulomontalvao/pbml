"""Matplotlib style for the publication figures, matched to the documents.

The sizes were measured with scripts/probe_textwidth.tex: the notes (article,
11pt, a4paper, 2.5 cm margins, lmodern) have \\textwidth = 455.24 pt and body
text of 10.95 pt; \\small is 10 pt and \\footnotesize 9 pt.
"""

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the "science" styles)

PT = 1 / 72.27  # inches per TeX point
NOTES = {"textwidth_in": 455.24411 * PT, "font_size_pt": 10.0}

# The palette of the TikZ figures in the notes (fig_*.tex)
COLORS = {
    "exact": "#333333",
    "blue": "#1F5FA8",
    "orange": "#E4811F",
    "green": "#3E9651",
    "purple": "#7A5C9E",
    "red": "#C4410C",
    "gray": "#9A9A9A",
}
OPERATORS = {"DeepONet": "#4C78A8", "PI-DeepONet": "#3E9651", "FNO": "#E4811F"}


def setup(target: str = "notes") -> dict:
    if target != "notes":
        raise ValueError("only the notes are supported")
    plt.style.use(["science"])
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath,amssymb}",
        "font.family": "serif",
        "font.size": NOTES["font_size_pt"],
        "axes.labelsize": NOTES["font_size_pt"],
        "axes.titlesize": NOTES["font_size_pt"],
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.top": False,
        "ytick.right": False,
        "lines.linewidth": 1.2,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "standard",  # keep the exact figure size: no cropping, no rescaling
        "savefig.pad_inches": 0.0,
    })
    return dict(NOTES)
