#!/usr/bin/env python3
"""Validate a particle FMM against its direct dense kernel.

This is deliberately a small validation, separate from the 20k-point timing
benchmark.  It uses the same public ``so_kernels`` operator for KiFMM and
ExaFMM and therefore also checks the coordinate/output-shape adapters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from so_kernels import ParticleFmmOperator, dense_particle_matrix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("kifmm", "exafmm"), required=True)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--expansion-order", type=int, default=5)
    parser.add_argument("--ncrit", type=int, default=64)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.points < 16:
        raise SystemExit("--points must be at least 16")

    rng = np.random.default_rng(args.seed)
    points = rng.uniform(-0.5, 0.5, size=(args.points, 3))
    report: dict[str, object] = {
        "backend": args.backend,
        "points": args.points,
        "seed": args.seed,
        "expansion_order": args.expansion_order,
        "ncrit": args.ncrit,
        "kappa": args.kappa,
        "kernels": {},
    }
    for mode in ("laplace", "helmholtz"):
        dtype = np.float64 if mode == "laplace" else np.complex128
        charges = rng.standard_normal(args.points)
        if mode == "helmholtz":
            charges = charges + 1j * rng.standard_normal(args.points)
        charges = np.asarray(charges, dtype=dtype)
        operator = ParticleFmmOperator(
            points,
            mode=mode,
            backend=args.backend,
            wavenumber=args.kappa,
            expansion_order=args.expansion_order,
            ncrit=args.ncrit,
            depth=4,
        )
        actual = np.asarray(operator.matvec(charges))
        reference = dense_particle_matrix(
            points, mode=mode, wavenumber=args.kappa
        ) @ charges
        relative_error = float(
            np.linalg.norm(actual - reference)
            / max(np.linalg.norm(reference), np.finfo(float).tiny)
        )
        report["kernels"][mode] = {
            "relative_error": relative_error,
            "output_shape": list(actual.shape),
        }
        if not np.isfinite(relative_error):
            raise RuntimeError(f"{args.backend} {mode} produced a non-finite error")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
