"""Command-line entry point.

Examples
--------
    uv run pbml-generate elasticity --n-samples 500 --nx 64 \\
        --out data/elasticity_train.npz

    uv run pbml-generate burgers --n-samples 500 --nx 64 \\
        --out data/burgers_train.npz
"""

from __future__ import annotations

import argparse

from .burgers import BurgersConfig
from .elasticity import ElasticityConfig
from .generate import generate_burgers_dataset, generate_elasticity_dataset, save_dataset


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=None)
    parser.add_argument("--length-scale-x", type=float, default=6.0,
                        help="correlation length of the random field along x (grid points)")
    parser.add_argument("--length-scale-y", type=float, default=6.0,
                        help="correlation length of the random field along y (grid points)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="output .npz path")


def _add_elasticity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--field", choices=["lognormal", "binary"], default="binary",
                        help="material field type: discontinuous two-phase (default) or smooth log-normal")
    parser.add_argument("--e-mean", type=float, default=1.0)
    parser.add_argument("--e-std", type=float, default=0.3)
    parser.add_argument("--e-lo", type=float, default=0.5, help="binary field: soft-phase stiffness")
    parser.add_argument("--e-hi", type=float, default=5.0, help="binary field: stiff-phase stiffness")
    parser.add_argument("--body-force", type=float, default=1.0)
    parser.add_argument("--n-iter", type=int, default=500)


def _add_burgers(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument("--t-final", type=float, default=1.0)
    parser.add_argument("--ic-amplitude", type=float, default=0.5)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pbml-generate")
    sub = parser.add_subparsers(dest="problem", required=True)

    e = sub.add_parser("elasticity", help="2D heterogeneous elasticity")
    _add_common(e)
    _add_elasticity(e)

    b = sub.add_parser("burgers", help="2D viscous Burgers (time-dependent)")
    _add_common(b)
    _add_burgers(b)

    args = parser.parse_args(argv)
    ny = args.ny or args.nx

    if args.problem == "elasticity":
        cfg = ElasticityConfig(
            nx=args.nx, ny=ny, nu=args.nu, field_kind=args.field,
            e_mean=args.e_mean, e_std=args.e_std, e_lo=args.e_lo, e_hi=args.e_hi,
            length_scale_x=args.length_scale_x, length_scale_y=args.length_scale_y,
            body_force=args.body_force, n_iter=args.n_iter, seed=args.seed,
        )
        data, meta = generate_elasticity_dataset(args.n_samples, cfg)
    else:
        cfg = BurgersConfig(
            nx=args.nx, ny=ny, nu=args.nu, t_final=args.t_final,
            ic_amplitude=args.ic_amplitude,
            length_scale_x=args.length_scale_x, length_scale_y=args.length_scale_y,
            seed=args.seed,
        )
        data, meta = generate_burgers_dataset(args.n_samples, cfg)

    save_dataset(args.out, data, meta)
    print(f"Wrote {args.n_samples} {args.problem} samples to {args.out}")


if __name__ == "__main__":
    main()
