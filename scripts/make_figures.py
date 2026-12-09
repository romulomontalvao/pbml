"""Publication figures for Section 7 of the notes, from the saved notebook results.

Reads results/*.npz only; never trains. Writes vector figures at the exact size
they are printed, to be included in the notes without a width option.

    uv run python scripts/make_figures.py --out <notes folder>/figures/hands_on
"""

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter

from figstyle import COLORS, OPERATORS, setup

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
EXT = ".pdf"


def load(stem):
    return np.load(RES / f"{stem}.npz")


def _square(ax, title):
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])


def field(ax, x, y, u, vmax, title):
    """A signed field, with a diverging color map centered on zero."""
    im = ax.pcolormesh(x, y, u, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -vmax, vmax), shading="gouraud", rasterized=True)
    _square(ax, title)
    return im


def error_field(ax, x, y, e, vmax, title):
    im = ax.pcolormesh(x, y, e, cmap="Purples", vmin=0.0, vmax=vmax, shading="gouraud", rasterized=True)
    _square(ax, title)
    return im


def sci_colorbar(fig, im, ax):
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.formatter.set_powerlimits((-2, 2))
    cb.update_ticks()
    return cb


def shared_legend(fig, axs, ncol):
    handles, labels = [], []
    for a in np.ravel(axs):
        h, lab = a.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol)


def toy_supervised(W):
    d = load("01_toy_supervised")
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.38 * W), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    ax.plot(d["x"], d["u_true"], color=COLORS["exact"], label=r"exact $\sin(6x)$")
    ax.plot(d["x"], d["u_alias"], "--", color=COLORS["purple"], label=r"alias $-\sin(1.854x)$")
    ax.plot(d["x"], d["u_pred"], color=COLORS["blue"], label="network")
    ax.plot(d["x_meas"], np.sin(6 * d["x_meas"]), "o", ms=4, color=COLORS["orange"], label="measurements")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.set_title("(a) eight measurements, $h = 0.8$")
    ax = axs[1]
    h = d["spacings"]
    ax.fill_between(h, d["sweep_min"], d["sweep_max"], color=COLORS["blue"], alpha=0.2, lw=0)
    ax.loglog(h, d["sweep_median"], "o-", ms=3, color=COLORS["blue"], label="network, median of 5 runs")
    ax.loglog(h, d["sweep_spline"], "s--", ms=3, color=COLORS["gray"], label="cubic spline")
    ax.axvline(np.pi / 6, color=COLORS["exact"], lw=0.6, ls=":")
    ax.xaxis.set_minor_formatter(NullFormatter())  # log axis: label only the chosen ticks
    ax.set_xticks([0.1, 0.2, 0.4, 0.8])
    ax.set_xticklabels(["0.1", "0.2", "0.4", "0.8"])
    ax.set_xlabel(r"spacing $h$ (dotted: $\pi/6$)")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_title("(b) error against spacing")
    shared_legend(fig, axs, 3)
    return fig


def toy_physics(W):
    d = load("02_toy_physics_informed")
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.36 * W))
    ax = axs[0]
    ax.plot(d["x"], d["u_true"], color=COLORS["exact"], label=r"exact $\sin(6x)$")
    ax.plot(d["x"], d["u_pred"], "--", color=COLORS["blue"], label="PINN")
    ax.plot(d["x_meas"], np.sin(6 * d["x_meas"]), "o", ms=4, color=COLORS["orange"], label="measurements")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.set_title("(a) the same eight measurements")
    ax = axs[1]
    ax.semilogy(d["step"], d["data"], color=COLORS["orange"], label=r"data term $\mathcal{J}_d$")
    ax.semilogy(d["step"], d["res"], color=COLORS["green"], label=r"residual term $\mathcal{J}_r$")
    ax.semilogy(d["step"], d["error"], color=COLORS["purple"], label=r"relative $L^2$ error")
    ax.set_xlabel("training step")
    ax.set_title("(b) training")
    shared_legend(fig, axs, 3)
    return fig


def toy_fourier(W):
    d = load("03_toy_fourier_features")
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.36 * W), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    m = d["x"] <= 2.0
    ax.plot(d["x"][m], d["u_true"][m], color=COLORS["exact"], label=r"exact $\sin(30x)$")
    ax.plot(d["x"][m], d["u_plain"][m], color=COLORS["gray"], label="plain network")
    ax.plot(d["x"][m], d["u_ff"][m], "--", color=COLORS["blue"], label=r"Fourier features, $\sigma = 10$")
    ax.set_xlabel("$x$ (first third of the interval)")
    ax.set_ylabel("$u$")
    ax.set_title("(a) solutions")
    ax = axs[1]
    s, e = d["scales"], d["scale_errors"]
    ax.fill_between(s, e.min(1), e.max(1), color=COLORS["blue"], alpha=0.2, lw=0)
    ax.loglog(s, np.median(e, 1), "o-", ms=3, color=COLORS["blue"], label="Fourier features, median of 3 runs")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"scale $\sigma$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_title(r"(b) error against $\sigma$")
    shared_legend(fig, axs, 2)
    return fig


def helmholtz_forward(W):
    d = load("04_helmholtz_forward")
    x, y, ut, up = d["xs"], d["ys"], d["u_true"], d["u_pred"]
    vmax = float(np.abs(ut).max())
    fig, axs = plt.subplots(1, 3, figsize=(W, 0.30 * W))
    field(axs[0], x, y, ut, vmax, "(a) exact $u$")
    im = field(axs[1], x, y, up, vmax, r"(b) PINN $u_\theta$")
    fig.colorbar(im, ax=axs[:2], shrink=0.85, pad=0.02)
    e = np.abs(up - ut)
    im = error_field(axs[2], x, y, e, float(e.max()), r"(c) $|u_\theta - u|$")
    sci_colorbar(fig, im, axs[2])
    for ax in axs:
        ax.set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    for ax in axs[1:]:
        ax.set_yticklabels([])
    return fig


def helmholtz_inverse(W, k2_true=1.0):
    d = load("05_helmholtz_inverse")
    x, y, ut, up = d["xs"], d["ys"], d["u_true"], d["u_pred"]
    vmax = float(np.abs(ut).max())
    fig, axs = plt.subplots(1, 3, figsize=(W, 0.30 * W), gridspec_kw={"width_ratios": [1, 1.3, 1]})
    field(axs[0], x, y, ut, vmax, "(a) exact $u$, 64 sensors")
    axs[0].plot(d["x_sens"], d["y_sens"], "o", ms=2.2, mfc="white", mec=COLORS["exact"], mew=0.6)
    axs[0].set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    ax = axs[1]
    ax.plot(d["step"], d["k2"], color=COLORS["blue"], label="estimate")
    ax.axhline(k2_true, color=COLORS["exact"], lw=0.8, ls="--", label="true value")
    ax.set_xlabel("training step")
    ax.set_ylabel("$k^2$")
    ax.set_title("(b) estimate of $k^2$")
    e = np.abs(up - ut)
    im = error_field(axs[2], x, y, e, float(e.max()), r"(c) $|u_\theta - u|$")
    sci_colorbar(fig, im, axs[2])
    axs[2].set_xlabel("$x$")
    shared_legend(fig, axs, 2)
    return fig


def operators(W):
    don, pidon, fno = load("06_helmholtz_deeponet"), load("07_helmholtz_pi_deeponet"), load("08_helmholtz_fno")
    x, y, ut = don["xs"], don["ys"], don["u_orig"]
    g = fno["grid"]
    vmax = float(np.abs(ut).max())
    preds = [("DeepONet", x, y, don["u_orig_pred"], ut), ("PI-DeepONet", x, y, pidon["u_orig_pred"], ut),
             ("FNO", g, g, fno["u_orig_pred"], fno["u_orig"])]
    errs = [np.abs(p - t) for _, _, _, p, t in preds]
    emax = max(float(e.max()) for e in errs)
    fig, axs = plt.subplots(2, 4, figsize=(W, 0.50 * W))
    field(axs[0, 0], x, y, ut, vmax, "exact $u$")
    for j, (name, xx, yy, p, _) in enumerate(preds, start=1):
        im = field(axs[0, j], xx, yy, p, vmax, name)
    fig.colorbar(im, ax=axs[0, :], shrink=0.85, pad=0.02)
    axs[1, 0].axis("off")
    for j, ((name, xx, yy, _, _), e) in enumerate(zip(preds, errs), start=1):
        im = error_field(axs[1, j], xx, yy, e, emax, f"error, {name}")
    sci_colorbar(fig, im, axs[1, :])
    for ax in axs[:, 1:].ravel():
        ax.set_yticklabels([])
    for ax in axs[0, :]:
        ax.set_xticklabels([])
    return fig


def operator_errors(W):
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.34 * W))
    ax = axs[0]
    bins = np.logspace(-3, -0.8, 40)
    for name, stem in (("DeepONet", "06_helmholtz_deeponet"), ("PI-DeepONet", "07_helmholtz_pi_deeponet"),
                       ("FNO", "08_helmholtz_fno")):
        ax.hist(load(stem)["errors"], bins=bins, histtype="step", lw=1.2, color=OPERATORS[name], label=name)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"relative $L^2$ error")
    ax.set_ylabel("test forcings")
    ax.set_title("(a) errors on the 200 test forcings")
    ax = axs[1]
    f = load("08_helmholtz_fno")
    r = f["resolutions"]
    ax.loglog(r, f["res_mean"], "o-", ms=3, color=OPERATORS["FNO"], label="FNO, mean")
    ax.loglog(r, f["res_max"], "s--", ms=3, color=OPERATORS["FNO"], alpha=0.6, label="FNO, maximum")
    ax.axvline(32, color=COLORS["exact"], lw=0.6, ls=":")
    ax.set_xticks(r)
    ax.set_xticklabels([str(int(v)) for v in r])
    ax.minorticks_off()
    ax.set_xlabel("grid points per direction (dotted: training grid)")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_title("(b) FNO on other grids")
    shared_legend(fig, axs, 5)
    return fig


FIGURES = (toy_supervised, toy_physics, toy_fourier, helmholtz_forward, helmholtz_inverse, operators, operator_errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--format", default=EXT.lstrip("."), help="file format: the notes use the default; png for web pages")
    parser.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    W = setup("notes")["textwidth_in"]
    for make in FIGURES:
        fig = make(W)
        w, h = fig.get_size_inches()
        fig.savefig(args.out / f"{make.__name__}.{args.format}", dpi=args.dpi)
        plt.close(fig)
        print(f"wrote {make.__name__}: {w * 25.4:.1f} x {h * 25.4:.1f} mm")


if __name__ == "__main__":
    main()
