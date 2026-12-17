#!/usr/bin/env python3
"""Paper-style KiFMM sphere comparison through the Python RSRS pipeline.

The point cloud is the historical Gmsh sphere triangle-barycentre file.  The
same 2,960 samples are generated once and reused for every rank/method pair.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from rsrs_experiments.configuration import compile_case
from rsrs_experiments.runner import run_bundle

# Workers spawned by the sampling pipeline import this module again.  Install a
# path-aware factory before the worker initializer calls create_operator.
from so_kernels import factory as _factory
from so_kernels.laplace import LaplaceParticleFmm


def _from_point_file(**parameters):
    path = parameters.pop("points_path")
    points = np.load(path, mmap_mode="r")
    return LaplaceParticleFmm(points, points, **parameters)


_factory._OPERATORS["laplace_particle_fmm"] = _from_point_file

METHODS = {
    "ls_ls": ("Projection", "LuLstSq", "LuLstSq"),
    "qr_id": ("Qr", "LuLstSq", "LuLstSq"),
    "svd_id": ("Svd", "LuLstSq", "LuLstSq"),
    "svd_lu": ("Projection", "Svd", "Svd"),
}


def make_case(rank, method, *, first, points, cache, output, workers, samples):
    null, near, diagonal = METHODS[method]
    raw = {
        "operator": {"operator_type": "laplace_particle_fmm", "parameters": {
            "points_path": str(points), "expansion_order": 6, "depth": 6,
            "block_size": 32, "prune_empty": True,
        }},
        "sample_cache": str(cache),
        "output": str(output / f"rank_{rank:02d}_{method}"),
        "geometry_class": "surface",
        "sampling": {
            "target": samples if first else 0, "save_samples": True,
            "workers": workers, "batch_size": 10, "blas_threads": 1,
            "openmp_threads": 1, "seed": 20261112,
            "test_distribution": "gaussian", "symmetry": "symmetric",
            "validation": "sampled", "validation_workers": workers,
            "validation_batch_size": 10, "validation_tolerance": 5.0e-4,
            "store_test_matrices": False,
        },
        "rsrs": {
            "tol_id": rank, "tol_null": 1.0e-16,
            "tol_ext_near": 1.0e-8, "tol_diag_ext": 1.0e-8,
            "oversampling": 8, "oversampling_diag_blocks": 16,
            "min_num_samples": samples, "initial_num_samples": 0,
            "max_tree_depth": 16, "leaf_size": 180,
            "min_rank": 1, "min_level": 1, "symmetry": "Symmetric",
            "fixed_rank_sampling_mode": "PerLevel",
            "nonsymmetric_id_combination": "Concat", "null_method": null,
            "qr_method": "RRQR", "near_block_extraction_method": near,
            "diag_block_extraction_method": diagonal,
            "near_pivot_method": "LuHybrid", "diagonal_pivot_method": "LuHybrid",
            "rank_picking": "Min", "fact_type": "Joint",
            "sample_rows": samples, "fail_if_insufficient": True,
            "factorization_threads": workers, "apply_threads": workers,
            "flush_factors": False, "store_far": False,
        },
        "diagnostics": {
            "error_probes": 4, "error_seed": 1701,
            "spectral": {"enabled": False},
            "historical_errors": {"application_samples": 4, "adjoint_samples": 4, "seed": 3701},
            "gmres": {"mode": "none", "tolerance": 1.0e-7, "max_iterations": 500,
                      "restart": 20, "rhs_count": 1, "seed": 1701},
            "timing": {"runtime_logging": True, "include_gmres_pie": False},
        },
    }
    return compile_case(raw, name=f"kifmm_sphere_rank_{rank}_{method}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=int, default=2960)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ranks", type=int, nargs="+", default=[6, 12, 18, 24, 30])
    p.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    args = p.parse_args()
    cache = args.output / "shared_samples"
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, rank in enumerate(args.ranks):
        for j, method in enumerate(args.methods):
            cases.append(make_case(rank, method, first=(i == 0 and j == 0),
                                   points=args.points, cache=cache, output=args.output,
                                   workers=args.workers, samples=args.samples))
    (args.output / "case_definitions.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"[paper-kifmm] ranks={args.ranks} methods={args.methods} samples={args.samples}", flush=True)
    results = run_bundle(cases)
    rows = []
    for rank, method, result in zip(
        [r for r in args.ranks for _ in args.methods],
        [m for _ in args.ranks for m in args.methods], results,
    ):
        report = result.report if hasattr(result, "report") else result
        errors = report.get("errors", {})
        times = report.get("timings_seconds", {})
        rows.append({"rank": rank, "method": method, "status": report.get("status"),
                     "factorization_seconds": times.get("factorization"),
                     "error_seconds": times.get("error_computation"),
                     "err_solve_2": errors.get("err_solve_2"),
                     "err_solve_fro": errors.get("err_solve_fro"),
                     "samples": errors.get("tot_num_samples") or errors.get("loaded_sample_count")})
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "dimension": int(np.load(args.points, mmap_mode="r").shape[0]),
               "ranks": args.ranks, "methods": args.methods, "samples": args.samples,
               "cases": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
