#!/usr/bin/env python3
"""End-to-end particle FMM RSRS runs through the native Python suite runner.

Run this with ``bash handoff/native/precision.sh`` so the same optimized
precision KiFMM library used by Bempp-cl is selected for both kernels.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rsrs_experiments.configuration import compile_case
from rsrs_experiments.runner import run_bundle


def _sphere_points(count: int) -> np.ndarray:
    i = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / count
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    radius = np.sqrt(1.0 - z * z)
    return np.column_stack((radius * np.cos(phi), radius * np.sin(phi), z))


def _cycle_ranks(report: dict) -> list[int]:
    rsrs = report.get("rsrs", {})
    statistics = rsrs.get("statistics", {})
    cycles = rsrs.get("cycles", statistics.get("cycles", []))
    return [int(cycle["skeleton_size"]) for cycle in cycles
            if cycle.get("skeleton_size") is not None]


def _report(value):
    return value.report if hasattr(value, "report") else value


def _case(*, kernel: str, rank_mode: str, rank: float | int,
          points: Path, cache: Path, output: Path, initial_rows: int,
          threads: int, native_precision: str):
    laplace = kernel == "laplace"
    spec = {
        "operator_type": "regularized_laplace_kifmm" if laplace
                         else "regularized_helmholtz_kifmm",
        "parameters": {
            "points_path": str(points), "expansion_order": 8,
            "n_crit": 150, "batch_size": 6,
            "native_precision": native_precision,
            "diagonal_shift": 100.0,
            **({} if laplace else {"wavenumber": 2.0}),
        },
    }
    raw = {
        "operator": spec,
        "sample_cache": str(cache),
        "output": str(output),
        "geometry_class": "surface",
        "sampling": {
            "target": initial_rows, "save_samples": True,
            "workers": 1, "batch_size": 6, "blas_threads": 1,
            "openmp_threads": 1, "seed": 20261220,
            "test_distribution": "gaussian" if laplace else "circular_complex_gaussian",
            "symmetry": "symmetric",
            "validation": "sampled", "validation_workers": 1,
            "validation_batch_size": 6, "validation_tolerance": 5.0e-4,
            "store_test_matrices": False, "storage": "hdf5",
            "policy": "planner_budget", "sample_use": "level_budget",
            "auto_extend": True,
        },
        "rsrs": {
            "tol_id": rank, "rank_selection": rank_mode,
            "tol_null": 1.0e-12, "tol_ext_near": 1.0e-12,
            "tol_diag_ext": 1.0e-12, "oversampling": 40,
            "oversampling_diag_blocks": 40, "min_num_samples": 0,
            "initial_num_samples": 0, "max_tree_depth": 7,
            "leaf_size": 64, "min_rank": 1, "min_level": 1,
            "symmetry": "Symmetric", "fixed_rank_sampling_mode": "PerLevel",
            "nonsymmetric_id_combination": "Concat", "rank_picking": "Min",
            "fact_type": "Joint", "factorization_threads": threads,
            "apply_threads": threads, "fail_if_insufficient": True,
            "flush_factors": False, "store_far": False,
        },
        "diagnostics": {
            "error_probes": 8, "error_seed": 1701,
            "spectral": {"enabled": False},
            "historical_errors": {
                "application_samples": 4, "adjoint_samples": 4, "seed": 3701,
            },
            "gmres": {
                "mode": "none", "tolerance": 1.0e-7,
                "max_iterations": 100, "restart": 20, "rhs_count": 1,
                "seed": 1701,
            },
            "timing": {"runtime_logging": True, "include_gmres_pie": False},
        },
        "execution": {
            "factorization_blas_threads": 1,
            "factorization_openmp_threads": 1,
            "rsrs_apply_blas_threads": 1,
            "rsrs_apply_openmp_threads": 1,
            "target_openmp_threads": threads,
            "sample_handoff": "hdf5",
        },
    }
    return compile_case(raw, name=f"sphere_{kernel}_{rank_mode}_{rank}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(
        "results/sphere-optimized-kifmm-suite"
    ))
    parser.add_argument("--points", type=int, default=10_000)
    parser.add_argument("--initial-rows", type=int, default=6)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--native-precision", choices=("single", "double"),
                        default="double")
    parser.add_argument("--kernels", nargs="+", choices=("laplace", "helmholtz"),
                        default=("laplace", "helmholtz"))
    args = parser.parse_args()

    library = Path(os.environ.get("BEMPP_KIFMM_LIBRARY", ""))
    if not library.is_file():
        raise RuntimeError("Set BEMPP_KIFMM_LIBRARY to the optimized KiFMM shared library.")
    expected = library.resolve()
    from bempp_cl.api.fmm import kifmm
    loaded_path = Path(kifmm._load_kifmm_library()._name).resolve()
    if loaded_path != expected:
        raise RuntimeError(f"Bempp-cl loaded {loaded_path}, expected {expected}")
    print(f"[sphere-suite] optimized KiFMM library={loaded_path}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    points_path = args.output / f"fibonacci-sphere-{args.points}.npy"
    if not points_path.exists():
        np.save(points_path, _sphere_points(args.points))
    points_path = points_path.resolve()
    points = np.load(points_path, mmap_mode="r")
    print(f"[sphere-suite] points={points.shape[0]} dtype={points.dtype}", flush=True)

    summary = {"points": int(points.shape[0]), "backend_library": str(loaded_path),
               "runner": "run_bundle", "sample_batch_size": 6, "cases": []}
    for kernel in args.kernels:
        cache = args.output / f"{kernel}-shared-cache"
        tol_dir = args.output / f"{kernel}-tolerance-1e-2"
        tolerance = _case(
            kernel=kernel, rank_mode="tolerance", rank=1.0e-2,
            points=points_path, cache=cache, output=tol_dir,
            initial_rows=args.initial_rows, threads=args.threads,
            native_precision=args.native_precision,
        )
        print(f"[sphere-suite] {kernel} tolerance run; initial batch="
              f"{args.initial_rows}; cache={cache}", flush=True)
        tolerance_report = _report(run_bundle([tolerance])[0])
        ranks = _cycle_ranks(tolerance_report)
        if not ranks:
            raise RuntimeError(f"{kernel}: tolerance report contains no cycle ranks")
        matched_rank = max(ranks)
        print(f"[sphere-suite] {kernel} tolerance complete; max rank={matched_rank}; "
              f"samples={tolerance_report.get('available_sample_count')}", flush=True)

        fixed_dir = args.output / f"{kernel}-fixed-rank-{matched_rank}"
        fixed = _case(
            kernel=kernel, rank_mode="fixed", rank=matched_rank,
            points=points_path, cache=cache, output=fixed_dir,
            initial_rows=0, threads=args.threads,
            native_precision=args.native_precision,
        )
        print(f"[sphere-suite] {kernel} fixed rank={matched_rank}; reusing cache",
              flush=True)
        fixed_report = _report(run_bundle([fixed])[0])
        summary["cases"].append({
            "kernel": kernel, "matched_fixed_rank": matched_rank,
            "tolerance_ranks": ranks,
            "sample_count": fixed_report.get("available_sample_count"),
            "cache": str(cache), "tolerance_report": str(tol_dir / "report.json"),
            "fixed_report": str(fixed_dir / "report.json"),
            "tolerance_errors": tolerance_report.get("errors", {}),
            "fixed_errors": fixed_report.get("errors", {}),
            "tolerance_timings": tolerance_report.get("timings_seconds", {}),
            "fixed_timings": fixed_report.get("timings_seconds", {}),
        })

    path = args.output / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"[sphere-suite] summary={path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
