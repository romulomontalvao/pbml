"""Write the notes' result macros (results.tex) from results/results.json.

    uv run python scripts/make_tables.py --out ../notes/results.tex

Every number the notes quote from a notebook run is a macro defined here. The
notes define the same macros with \\providecommand fallbacks, so they compile
with or without results.tex.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# macro name -> (notebook stem, results key, format kind)
MACROS: dict[str, tuple[str, str, str]] = {
    r"\resSupRelErr": ("01_toy_supervised", "rel_l2", "fixed2"),
    r"\resSupFinalLoss": ("01_toy_supervised", "final_loss", "sci"),
    r"\resSupAliasErr": ("01_toy_supervised", "rel_l2_vs_alias", "fixed2"),
    r"\resSupHalfMed": ("01_toy_supervised", "sweep_median_h04", "fixed2"),
    r"\resSupHalfMin": ("01_toy_supervised", "sweep_min_h04", "fixed2"),
    r"\resSupHalfMax": ("01_toy_supervised", "sweep_max_h04", "fixed2"),
    r"\resSupHalfSpline": ("01_toy_supervised", "spline_h04", "fixed2"),
    r"\resSupTenthMed": ("01_toy_supervised", "sweep_median_h01", "sci"),
    r"\resSupTenthSpline": ("01_toy_supervised", "spline_h01", "sci"),
    r"\resPIRelErr": ("02_toy_physics_informed", "rel_l2", "sci"),
    r"\resPIInitData": ("02_toy_physics_informed", "init_data_loss", "fixed2"),
    r"\resPIInitRes": ("02_toy_physics_informed", "init_res_loss", "fixed2"),
    r"\resPIGradData": ("02_toy_physics_informed", "init_grad_data", "fixed2"),
    r"\resPIGradRes": ("02_toy_physics_informed", "init_grad_res", "fixed2"),
    r"\resPIWeightOneMed": ("02_toy_physics_informed", "weight_1_median", "sci"),
    r"\resPIWeightTwentyMed": ("02_toy_physics_informed", "weight_20_median", "sci"),
    r"\resPIWeightHundredMed": ("02_toy_physics_informed", "weight_100_median", "sci"),
    r"\resFFRelErr": ("03_toy_fourier_features", "rel_l2_ff", "sci"),
    r"\resFFRelErrNoFF": ("03_toy_fourier_features", "rel_l2_noff", "fixed2"),
    r"\resFFScaleTwoMed": ("03_toy_fourier_features", "scale_2_median", "fixed2"),
    r"\resFFScaleTenMed": ("03_toy_fourier_features", "scale_10_median", "sci"),
    r"\resFFScaleFiftyMed": ("03_toy_fourier_features", "scale_50_median", "sci"),
    r"\resFFScaleHundredMed": ("03_toy_fourier_features", "scale_100_median", "fixed2"),
    r"\resFFRelErrWide": ("03_toy_fourier_features", "rel_l2_wide", "fixed2"),
    r"\resFFParamsWide": ("03_toy_fourier_features", "n_params_wide", "int"),
    r"\resFFOmegaInit": ("03_toy_fourier_features", "b_max_init", "fixed1"),
    r"\resFFOmegaFinal": ("03_toy_fourier_features", "b_max_final", "fixed1"),
    r"\resFFScaleTwentyMed": ("03_toy_fourier_features", "scale_20_median", "sci"),
    r"\resFFScaleFiveMed": ("03_toy_fourier_features", "scale_5_median", "sci"),
    r"\resFwdRelErr": ("04_helmholtz_forward", "rel_l2", "pct"),
    r"\resFwdSeedMed": ("04_helmholtz_forward", "rel_l2_seed_median", "pct"),
    r"\resFwdSeedMin": ("04_helmholtz_forward", "rel_l2_seed_min", "pct"),
    r"\resFwdSeedMax": ("04_helmholtz_forward", "rel_l2_seed_max", "pct"),
    r"\resFwdBoundary": ("04_helmholtz_forward", "max_abs_boundary", "sci"),
r"\resInvKInit": ("05_helmholtz_inverse", "k2_init", "fixed2"),
    r"\resInvK": ("05_helmholtz_inverse", "k2_final", "fixed3"),
    r"\resInvRelErr": ("05_helmholtz_inverse", "rel_l2", "sci"),
    r"\resInvKSoftMin": ("05_helmholtz_inverse", "k2_soft_min", "fixed2"),
    r"\resInvKSoftMax": ("05_helmholtz_inverse", "k2_soft_max", "fixed2"),
    r"\resInvKCoarse": ("05_helmholtz_inverse", "k2_coarse", "fixed3"),
    r"\resInvKDiag": ("05_helmholtz_inverse", "k2_diag", "fixed2"),
    r"\resInvKNoiseFineMin": ("05_helmholtz_inverse", "k2_noise_fine_min", "fixed2"),
    r"\resInvKNoiseFineMax": ("05_helmholtz_inverse", "k2_noise_fine_max", "fixed2"),
    r"\resInvKNoiseCoarseMin": ("05_helmholtz_inverse", "k2_noise_coarse_min", "fixed2"),
    r"\resInvKNoiseCoarseMax": ("05_helmholtz_inverse", "k2_noise_coarse_max", "fixed2"),
    r"\resDONMean": ("06_helmholtz_deeponet", "err_mean", "pct"),
    r"\resDONSeedMin": ("06_helmholtz_deeponet", "err_mean_seed_min", "pct"),
    r"\resDONSeedMax": ("06_helmholtz_deeponet", "err_mean_seed_max", "pct"),
    r"\resDONMax": ("06_helmholtz_deeponet", "err_max", "pct"),
    r"\resDONOrig": ("06_helmholtz_deeponet", "err_orig", "pct"),
    r"\resDONXThree": ("06_helmholtz_deeponet", "err_mean_x3", "pct"),
    r"\resDONLsq": ("06_helmholtz_deeponet", "err_mean_lstsq", "sci"),
    r"\resDONCubic": ("06_helmholtz_deeponet", "err_cubic", "pct"),
    r"\resDONCubicLsq": ("06_helmholtz_deeponet", "err_cubic_lstsq", "pct"),
    r"\resDONTime": ("06_helmholtz_deeponet", "predict_time_ms", "fixed1"),
    r"\resDONTrainTime": ("06_helmholtz_deeponet", "wall_time_s", "int"),
    r"\resPIDONMean": ("07_helmholtz_pi_deeponet", "err_mean", "pct"),
    r"\resPIDONSeedMin": ("07_helmholtz_pi_deeponet", "err_mean_seed_min", "pct"),
    r"\resPIDONSeedMax": ("07_helmholtz_pi_deeponet", "err_mean_seed_max", "pct"),
    r"\resPIDONMax": ("07_helmholtz_pi_deeponet", "err_max", "pct"),
    r"\resPIDONOrig": ("07_helmholtz_pi_deeponet", "err_orig", "pct"),
    r"\resPIDONXThree": ("07_helmholtz_pi_deeponet", "err_mean_x3", "pct"),
    r"\resPIDONCubic": ("07_helmholtz_pi_deeponet", "err_cubic", "pct"),
    r"\resPIDONStepMs": ("07_helmholtz_pi_deeponet", "ms_per_step", "fixed1"),
    r"\resPIDONCubicRefined": ("07_helmholtz_pi_deeponet", "err_cubic_refined", "pct"),
    r"\resPIDONRefineSteps": ("07_helmholtz_pi_deeponet", "refine_steps", "int"),
    r"\resPIDONFamilyRefined": ("07_helmholtz_pi_deeponet", "err_family_refined", "pct"),
    r"\resPIDONRefineTime": ("07_helmholtz_pi_deeponet", "refine_time_s", "int"),
    r"\resFNOXThree": ("08_helmholtz_fno", "err_mean_x3", "pct"),
    r"\resFNOCubic": ("08_helmholtz_fno", "err_cubic", "pct"),
    r"\resFNOParams": ("08_helmholtz_fno", "n_params", "int"),
    r"\resFNOResSixteenMean": ("08_helmholtz_fno", "err_mean_res16", "pct"),
    r"\resFNOResSixteenMax": ("08_helmholtz_fno", "err_max_res16", "pct"),
    r"\resFNOResThirtyTwoMean": ("08_helmholtz_fno", "err_mean_res32", "pct"),
    r"\resFNOResThirtyTwoMax": ("08_helmholtz_fno", "err_max_res32", "pct"),
    r"\resFNOResSixtyFourMean": ("08_helmholtz_fno", "err_mean_res64", "pct"),
    r"\resFNOResSixtyFourMax": ("08_helmholtz_fno", "err_max_res64", "pct"),
    r"\resFNOResHundredOneMean": ("08_helmholtz_fno", "err_mean_res101", "pct"),
    r"\resFNOResHundredOneMax": ("08_helmholtz_fno", "err_max_res101", "pct"),
    r"\resFNOResHundredTwentyEightMean": ("08_helmholtz_fno", "err_mean_res128", "pct"),
    r"\resFNOResHundredTwentyEightMax": ("08_helmholtz_fno", "err_max_res128", "pct"),
    r"\resDONStepMs": ("06_helmholtz_deeponet", "ms_per_step", "fixed1"),
    r"\resPIDONSplineErr": ("07_helmholtz_pi_deeponet", "q_spline_err", "pct"),
    r"\resFNOMean": ("08_helmholtz_fno", "err_mean", "pct"),
    r"\resFNOSeedMin": ("08_helmholtz_fno", "err_mean_seed_min", "pct"),
    r"\resFNOSeedMax": ("08_helmholtz_fno", "err_mean_seed_max", "pct"),
    r"\resFNOMax": ("08_helmholtz_fno", "err_max", "pct"),
    r"\resFNOOrig": ("08_helmholtz_fno", "err_orig", "pct"),
}


def _sig2(x: float) -> str:
    """x with two significant figures, without scientific notation."""
    if x == 0:
        return "0"
    digits = max(0, 1 - math.floor(math.log10(abs(x))))
    return f"{round(x, digits):.{digits}f}"


def format_value(value: float, kind: str) -> str:
    """Format a number the way the notes print it."""
    if kind == "pct":
        return _sig2(100.0 * value) + r"\%"
    if kind == "sci":
        exponent = math.floor(math.log10(abs(value)))
        mantissa = value / 10.0**exponent
        if round(mantissa, 1) >= 10.0:
            mantissa, exponent = mantissa / 10.0, exponent + 1
        return rf"{mantissa:.1f}\times10^{{{exponent}}}"
    if kind == "fixed1":
        return f"{value:.1f}"
    if kind == "fixed2":
        return f"{value:.2f}"
    if kind == "fixed3":
        return f"{value:.3f}"
    if kind == "int":
        return f"{round(value):,}".replace(",", "{,}")
    raise ValueError(f"unknown format kind: {kind}")


def render(results: dict) -> str:
    """The text of results.tex for the entries present in results."""
    lines = ["% Generated by scripts/make_tables.py from results/results.json. Do not edit."]
    meta = results.get("meta", {})
    if meta:
        lines.append(f"% Run: {meta.get('date')}, {meta.get('processor')}, jax {meta.get('jax')}, "
                     f"flax {meta.get('flax')}, optax {meta.get('optax')}")
    for name, (stem, key, kind) in MACROS.items():
        if stem in results and key in results[stem]:
            lines.append(f"\\newcommand{{{name}}}{{{format_value(results[stem][key], kind)}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "results.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(render(json.loads(args.results.read_text())))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
