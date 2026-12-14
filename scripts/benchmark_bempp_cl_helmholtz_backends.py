#!/usr/bin/env python3
"""Compare Bempp-cl Helmholtz sampling through ExaFMM and KiFMM.

The operator, mesh, quadrature, expansion order, sample seed, and worker
settings are identical. Only ``fmm_backend`` changes. This measures Python
sampling/operator construction; RSRS factorization can consume either cache
afterward but is intentionally not mixed into this backend benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from rsrs_experiments.sampling import ParallelSamplingConfig, sample_operator


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--kappa", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--openmp-threads", type=int, default=1)
    parser.add_argument("--expansion-order", type=int, default=5)
    parser.add_argument("--ncrit", type=int, default=400)
    parser.add_argument("--regular-quadrature", type=int, default=4)
    parser.add_argument("--singular-quadrature", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backends", nargs="+", choices=("exafmm", "kifmm"), default=("exafmm", "kifmm"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "operator_family": "bempp_cl_helmholtz_combined",
        "grid": str(args.grid),
        "kappa": args.kappa,
        "common_parameters": {
            "expansion_order": args.expansion_order,
            "ncrit": args.ncrit,
            "regular_quadrature": args.regular_quadrature,
            "singular_quadrature": args.singular_quadrature,
            "samples": args.samples,
            "workers": args.workers,
            "batch_size": args.batch_size,
            "blas_threads": args.blas_threads,
            "openmp_threads": args.openmp_threads,
            "seed": args.seed,
        },
        "backends": {},
    }
    for backend in args.backends:
        name = f"{backend}_kappa_{args.kappa:g}"
        spec = {
            "operator_type": "bempp_cl_helmholtz_combined",
            "parameters": {
                "grid": str(args.grid),
                "kappa": args.kappa,
                "assembler": "fmm",
                "fmm_backend": backend,
                "precision": "double",
                "expansion_order": args.expansion_order,
                "ncrit": args.ncrit,
                "regular_quadrature": args.regular_quadrature,
                "singular_quadrature": args.singular_quadrature,
            },
        }
        destination = args.output / backend
        started = time.perf_counter()
        try:
            result = sample_operator(ParallelSamplingConfig(
                operator=spec,
                sample_count=args.samples,
                output=destination,
                workers=args.workers,
                batch_size=args.batch_size,
                blas_threads=args.blas_threads,
                openmp_threads=args.openmp_threads,
                seed=args.seed,
                validation="sampled",
                validation_workers=args.workers,
            ))
        except Exception as error:
            summary["backends"][backend] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "wall_seconds": time.perf_counter() - started,
            }
            print(f"[helmholtz-backend] {backend}: FAILED {error}", flush=True)
            continue
        profile = result.report.get("sampling_profile", {})
        summary["backends"][backend] = {
            "status": "complete",
            "cache": str(destination),
            "wall_seconds": time.perf_counter() - started,
            "sampling_profile": profile,
            "validation": result.report.get("validation_results", []),
        }
        print(
            f"[helmholtz-backend] {backend}: complete "
            f"assembly={profile.get('operator_assembly_seconds', 0.0):.3f}s "
            f"sampling={profile.get('sampling_seconds', 0.0):.3f}s "
            f"rows_per_second={profile.get('rows_per_second', 0.0):.3f}",
            flush=True,
        )
    (args.output / "benchmark_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 1 if any(v.get("status") == "failed" for v in summary["backends"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
