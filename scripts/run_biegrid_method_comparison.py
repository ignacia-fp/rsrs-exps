#!/usr/bin/env python3
"""Compare the four historical nullification/extraction variants.

The physical operator and sample cache are shared by all cases.  Only the
RSRS null-space and block-extraction choices change, so this is an apples-to-
apples comparison of the linear algebra variants rather than four independent
sampling experiments.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import time

from rsrs_experiments.configuration import compile_case
from rsrs_experiments.runner import run_bundle


VARIANTS = {
    "projection_lu": ("Projection", "LuLstSq", "LuLstSq"),
    "qr_null_lu": ("Qr", "LuLstSq", "LuLstSq"),
    "svd_null_lu": ("Svd", "LuLstSq", "LuLstSq"),
    "projection_svd": ("Projection", "Svd", "Svd"),
}


def make_case(name: str, *, cells: int, rank: int, samples: int,
              output_root: Path, cache: Path, first: bool,
              max_tree_depth: int, leaf_size: int, threads: int) -> dict:
    null_method, near_solver, diag_solver = VARIANTS[name]
    raw = {
        "operator": {"operator_type": "biegrid_real_symmetric", "parameters": {
            "cells_per_axis": cells,
            "perturbation_scale": 0.0,
            "perturbation_seed": 12345,
        }},
        "sampling_operator": None,
        "sample_cache": str(cache),
        "output": str(output_root / name),
        "sampling": {
            "target": samples if first else 0,
            "save_samples": True,
            "workers": 1,
            "batch_size": 10,
            "blas_threads": 1,
            "openmp_threads": 1,
            "seed": 12345,
            "test_distribution": "gaussian",
            "symmetry": "symmetric",
            "validation": "sampled",
            "validation_workers": 1,
            "validation_batch_size": 10,
            "validation_tolerance": 5.0e-4,
            "store_test_matrices": False,
        },
        "rsrs": {
            "tol_id": rank,
            "tol_null": 1.0e-16,
            "tol_ext_near": 1.0e-16,
            "tol_diag_ext": 1.0e-16,
            "oversampling": 40,
            "oversampling_diag_blocks": 40,
            "min_num_samples": 0,
            "initial_num_samples": 0,
            "max_tree_depth": max_tree_depth,
            "leaf_size": leaf_size,
            "min_rank": 1,
            "min_level": 1,
            "symmetry": "Symmetric",
            "fixed_rank_sampling_mode": "Constant",
            "nonsymmetric_id_combination": "Concat",
            "null_method": null_method,
            "qr_method": "RRQR",
            "near_block_extraction_method": near_solver,
            "diag_block_extraction_method": diag_solver,
            "near_pivot_method": "LuHybrid",
            "diagonal_pivot_method": "LuHybrid",
            "rank_picking": "Min",
            "fact_type": "Joint",
            "sample_rows": samples,
            "fail_if_insufficient": True,
            "factorization_threads": threads,
            "apply_threads": threads,
            "flush_factors": False,
            "store_far": False,
        },
        "diagnostics": {
            "error_probes": 30,
            "error_seed": 1701,
            "spectral": {"enabled": False},
            "historical_errors": {"application_samples": 10, "adjoint_samples": 8, "seed": 3701},
            "gmres": {"mode": "none", "tolerance": 1.0e-7, "max_iterations": 500,
                      "restart": 20, "rhs_count": 1, "seed": 1701},
            "timing": {"runtime_logging": True, "include_gmres_pie": False},
        },
        "execution": {"factorization_blas_threads": 1, "factorization_openmp_threads": 1,
                       "rsrs_apply_blas_threads": 1, "rsrs_apply_openmp_threads": 1},
    }
    return compile_case(raw, name=f"biegrid_method_{name}_n{(cells + 1) ** 2}_r{rank}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=100)
    parser.add_argument("--rank", type=int, default=40)
    parser.add_argument("--samples", type=int, default=2960)
    parser.add_argument("--max-tree-depth", type=int, default=6)
    parser.add_argument("--leaf-size", type=int, default=50)
    parser.add_argument("--threads", type=int, default=16,
                        help="RSRS Rayon workers; BLAS remains single-threaded")
    parser.add_argument("--output", type=Path, default=Path("results/biegrid_method_comparison"))
    parser.add_argument("--sample-cache", type=Path, default=None)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output = args.output
    cache = args.sample_cache or (output / "shared_samples")
    output.mkdir(parents=True, exist_ok=True)
    cases = [make_case(name, cells=args.cells, rank=args.rank, samples=args.samples,
                       output_root=output, cache=cache, first=i == 0,
                       max_tree_depth=args.max_tree_depth, leaf_size=args.leaf_size,
                       threads=args.threads)
             for i, name in enumerate(args.variants)]
    (output / "case_definitions.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"[method-comparison] N={(args.cells + 1) ** 2} rank={args.rank} samples={args.samples}", flush=True)
    if args.dry_run:
        return 0
    started = time.perf_counter()
    results = run_bundle(cases)
    rows = []
    for name, result in zip(args.variants, results):
        report = result.report if hasattr(result, "report") else result
        errors = report.get("errors", {})
        timings = report.get("timings_seconds", {})
        rows.append({
            "variant": name,
            "status": report.get("status"),
            "factorization_seconds": timings.get("factorization"),
            "error_seconds": timings.get("error_computation"),
            "samples": errors.get("tot_num_samples") or errors.get("loaded_sample_count"),
            "err_solve_2": errors.get("err_solve_2"),
            "err_solve_fro": errors.get("err_solve_fro"),
            "adjoint_consistency_error": errors.get("adjoint_consistency_error"),
        })
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "wall_seconds": time.perf_counter() - started,
               "configuration": {"cells": args.cells, "dimension": (args.cells + 1) ** 2,
                                  "rank": args.rank, "samples": args.samples,
                                  "tree_depth": args.max_tree_depth, "leaf_size": args.leaf_size,
                                  "rsrs_threads": args.threads},
               "cases": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
