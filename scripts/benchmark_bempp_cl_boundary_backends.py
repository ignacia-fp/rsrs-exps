#!/usr/bin/env python3
"""Benchmark Bempp-cl boundary operators with ExaFMM and KiFMM.

Each backend is run in a separate Python process because Bempp-cl keeps FMM
selection in process-global parameters.  The benchmark uses the same regular
sphere, quadrature, FMM settings, and deterministic vectors for both backends.
Assembly (operator construction) is reported separately from the first
matvec and from repeated warmed-up matvecs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def _time_matvec(operator, vector: np.ndarray, repeats: int) -> dict[str, object]:
    warm_start = time.perf_counter()
    warm_result = np.asarray(operator.matvec(vector))
    warm_seconds = time.perf_counter() - warm_start
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = np.asarray(operator.matvec(vector))
        samples.append(time.perf_counter() - started)
    return {
        "warmup_seconds": warm_seconds,
        "repeat_seconds": samples,
        "mean_seconds": float(np.mean(samples)),
        "std_seconds": float(np.std(samples)),
        "output_norm": float(np.linalg.norm(warm_result)),
    }


def _single_backend(args: argparse.Namespace) -> int:
    import bempp_cl.api
    from so_kernels.bempp_cl import (
        bempp_cl_helmholtz_combined,
        bempp_cl_laplace_single_layer,
    )

    bempp_cl.api.DEFAULT_PRECISION = args.precision
    grid_started = time.perf_counter()
    grid = bempp_cl.api.shapes.regular_sphere(args.refinement)
    grid_seconds = time.perf_counter() - grid_started
    dimension = int(grid.number_of_elements)
    rng = np.random.default_rng(args.seed)
    laplace_rhs = rng.standard_normal(dimension).astype(
        np.float32 if args.precision == "single" else np.float64
    )
    helmholtz_rhs = (
        rng.standard_normal(dimension) + 1j * rng.standard_normal(dimension)
    ).astype(np.complex64 if args.precision == "single" else np.complex128)

    common = dict(
        assembler="fmm",
        precision=args.precision,
        expansion_order=args.expansion_order,
        ncrit=args.ncrit,
        fmm_backend=args.backend,
        fmm_depth=args.fmm_depth,
        regular_quadrature=args.regular_quadrature,
        singular_quadrature=args.singular_quadrature,
    )

    started = time.perf_counter()
    laplace = bempp_cl_laplace_single_layer(grid, **common)
    laplace_assembly = time.perf_counter() - started
    started = time.perf_counter()
    helmholtz = bempp_cl_helmholtz_combined(grid, args.kappa, **common)
    helmholtz_assembly = time.perf_counter() - started

    report = {
        "backend": args.backend,
        "operator": "Bempp-cl DP0 boundary operators",
        "grid": {"type": "regular_sphere", "refinement": args.refinement,
                 "dimension": dimension, "creation_seconds": grid_seconds},
        "parameters": {
            "precision": args.precision,
            "kappa": args.kappa,
            "expansion_order": args.expansion_order,
            "ncrit": args.ncrit,
            "fmm_depth": args.fmm_depth,
            "regular_quadrature": args.regular_quadrature,
            "singular_quadrature": args.singular_quadrature,
            "matvec_repeats": args.repeats,
            "seed": args.seed,
        },
        "laplace_single_layer": {
            "assembly_seconds": laplace_assembly,
            "matvec": _time_matvec(laplace, laplace_rhs, args.repeats),
        },
        "helmholtz_combined": {
            "assembly_seconds": helmholtz_assembly,
            "matvec": _time_matvec(helmholtz, helmholtz_rhs, args.repeats),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("exafmm", "kifmm"))
    parser.add_argument("--backends", nargs="+", choices=("exafmm", "kifmm"),
                        default=("exafmm", "kifmm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refinement", type=int, default=1)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--precision", choices=("single", "double"), default="double")
    parser.add_argument("--expansion-order", type=int, default=5)
    parser.add_argument("--ncrit", type=int, default=400)
    parser.add_argument("--fmm-depth", type=int, default=4)
    parser.add_argument("--regular-quadrature", type=int, default=4)
    parser.add_argument("--singular-quadrature", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    if args.backend:
        return _single_backend(args)

    args.output.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"backends": {}, "common": vars(args) | {"output": str(args.output)}}
    for backend in args.backends:
        child_output = args.output / f"{backend}.json"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--backend", backend, "--output", str(child_output),
            "--refinement", str(args.refinement), "--kappa", str(args.kappa),
            "--precision", args.precision, "--expansion-order", str(args.expansion_order),
            "--ncrit", str(args.ncrit), "--fmm-depth", str(args.fmm_depth),
            "--regular-quadrature", str(args.regular_quadrature),
            "--singular-quadrature", str(args.singular_quadrature),
            "--repeats", str(args.repeats), "--seed", str(args.seed),
        ]
        print(f"[bempp-cl-boundary] starting backend={backend}", flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode:
            return result.returncode
        summary["backends"][backend] = json.loads(child_output.read_text())
    (args.output / "benchmark_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
