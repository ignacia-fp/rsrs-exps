#!/usr/bin/env python3
"""Compare Bempp-cl FMM boundary operators with dense assemblies.

The same regular sphere, quadrature settings, and deterministic vector are
used for the FMM and dense operators.  Each backend/operator pair is run in a
separate process so Bempp-cl's global FMM selection cannot leak between cases
and peak memory is bounded to one dense operator at a time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def _run_case(args: argparse.Namespace) -> int:
    import bempp_cl.api
    from so_kernels.bempp_cl import (
        bempp_cl_helmholtz_combined,
        bempp_cl_laplace_single_layer,
    )

    grid = bempp_cl.api.shapes.regular_sphere(args.refinement)
    dimension = int(grid.number_of_elements)
    rng = np.random.default_rng(args.seed)
    if args.operator == "laplace":
        vector = rng.standard_normal(dimension).astype(np.float64)
        builder = lambda assembler: bempp_cl_laplace_single_layer(
            grid, assembler=assembler, precision="double",
            expansion_order=args.expansion_order, ncrit=args.ncrit,
            fmm_backend=args.backend, fmm_depth=args.fmm_depth,
            regular_quadrature=args.regular_quadrature,
            singular_quadrature=args.singular_quadrature,
        )
    else:
        vector = (rng.standard_normal(dimension) + 1j * rng.standard_normal(dimension)).astype(np.complex128)
        builder = lambda assembler: bempp_cl_helmholtz_combined(
            grid, args.kappa, assembler=assembler, precision="double",
            expansion_order=args.expansion_order, ncrit=args.ncrit,
            fmm_backend=args.backend, fmm_depth=args.fmm_depth,
            regular_quadrature=args.regular_quadrature,
            singular_quadrature=args.singular_quadrature,
        )

    started = time.perf_counter()
    fmm = builder("fmm")
    fmm_assembly = time.perf_counter() - started
    started = time.perf_counter()
    fmm_result = np.asarray(fmm.matvec(vector))
    fmm_matvec = time.perf_counter() - started

    started = time.perf_counter()
    dense = builder("dense")
    dense_assembly = time.perf_counter() - started
    started = time.perf_counter()
    dense_result = np.asarray(dense.matvec(vector))
    dense_matvec = time.perf_counter() - started
    denominator = max(float(np.linalg.norm(dense_result)), np.finfo(float).tiny)
    report = {
        "backend": args.backend,
        "operator": args.operator,
        "dimension": dimension,
        "refinement": args.refinement,
        "parameters": {
            "kappa": args.kappa,
            "expansion_order": args.expansion_order,
            "ncrit": args.ncrit,
            "fmm_depth": args.fmm_depth,
            "regular_quadrature": args.regular_quadrature,
            "singular_quadrature": args.singular_quadrature,
            "seed": args.seed,
        },
        "fmm_assembly_seconds": fmm_assembly,
        "dense_assembly_seconds": dense_assembly,
        "fmm_matvec_seconds": fmm_matvec,
        "dense_matvec_seconds": dense_matvec,
        "relative_matvec_error": float(np.linalg.norm(fmm_result - dense_result) / denominator),
        "fmm_output_norm": float(np.linalg.norm(fmm_result)),
        "dense_output_norm": float(np.linalg.norm(dense_result)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("exafmm", "kifmm"), required=True)
    parser.add_argument("--operator", choices=("laplace", "helmholtz"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refinement", type=int, default=5)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--expansion-order", type=int, default=5)
    parser.add_argument("--ncrit", type=int, default=400)
    parser.add_argument("--fmm-depth", type=int, default=4)
    parser.add_argument("--regular-quadrature", type=int, default=4)
    parser.add_argument("--singular-quadrature", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    return _run_case(args)


if __name__ == "__main__":
    raise SystemExit(main())
