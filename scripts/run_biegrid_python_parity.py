#!/usr/bin/env python3
"""Run the historical four-variant BIEGrid regression through the Python suite.

This is deliberately separate from the Rust dense fixture test.  The historical
10k regression uses a 100-by-100 BIEGrid (10,201 unknowns), fixed rank 40,
oversampling 40, Constant sampling, and 2,960 rows (the current RSRS
planner's requirement for this tree).  Every variant below is
constructed by ``so-kernels`` and then passed to the same Python-owned
sampling/RSRS/error pipeline.  Consequently the table is comparable across
variants and rerunnable from the recorded case definitions.

Use ``--dry-run`` to write the four normalized case JSON files without doing
the expensive sampling/factorization.  Samples are ephemeral by default so
this comparison cannot overwrite an existing cache; pass ``--save-samples``
and ``--sample-cache`` when a reusable cache is wanted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from rsrs_experiments.configuration import compile_case
from rsrs_experiments.runner import run_bundle


VARIANTS = (
    ("real_symmetric", 1),
    ("real_nonsymmetric", 0),
    ("complex_symmetric", 1),
    ("complex_nonsymmetric", 0),
)


def _case(
    variant: str,
    symmetry: int,
    *,
    cells: int,
    samples: int,
    rank: int,
    scale: float,
    seed: int,
    output_root: Path,
    save_samples: bool,
    sample_cache: Path | None,
    gmres_mode: int,
    max_tree_depth: int,
    leaf_size: int,
    historical_budget: bool,
) -> dict:
    name = f"biegrid_{variant}_n{(cells + 1) ** 2}_k{rank}"
    values = {
        "operator": {"operator_type": f"biegrid_{variant}", "parameters": {
            "cells_per_axis": cells,
            "perturbation_scale": scale,
            "perturbation_seed": 12345,
        }},
        "sample_cache": str(sample_cache / variant) if sample_cache else None,
        "output": str(output_root / variant),
        "sampling": {
            "target": samples,
            "save_samples": save_samples,
            "workers": 1,
            "batch_size": 10,
            "blas_threads": 1,
            "openmp_threads": 1,
            "seed": seed,
            "test_distribution": "auto",
            "symmetry": "symmetric" if symmetry else "nonsymmetric",
            # Sampling validation is useful for a clean parity run, but is
            # configurable because full validation is expensive at N=10,201.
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
            "symmetry": symmetry,
            "fixed_rank_sampling_mode": 1,  # Constant
            "nonsymmetric_id_combination": 1,  # Concat
            "null_method": 0,  # Projection
            "qr_method": 0,  # RRQR
            "near_block_extraction_method": 0,  # LuLstSq
            "diag_block_extraction_method": 0,
            "rank_picking": 0,  # Min
            "fact_type": 1,  # Joint
            # Comparison-only escape hatch: reproduce the old explicit global
            # prefix instead of enforcing the refactored planner minimum.
            "sample_rows": samples,
            "fail_if_insufficient": not historical_budget,
            "factorization_threads": 1,
            "apply_threads": 1,
            "flush_factors": False,
            "store_far": False,
        },
        "diagnostics": {
            "error_probes": 4,
            "error_seed": 1701,
            "spectral": {"enabled": False},
            "historical_errors": {
                "application_samples": 10,
                "adjoint_samples": 8,
                "seed": 3701,
            },
            "gmres": {
                "mode": gmres_mode,
                "tolerance": 1.0e-7,
                "max_iterations": 500,
                "restart": 20,
                "rhs_count": 1,
                "seed": 1701,
            },
        },
    }
    # compile_case resolves numbered choices and the default geometry/planner
    # values exactly as the public JSON suite does.
    return compile_case(values, name=name)


def _metric(report: dict, key: str):
    return report.get("errors", {}).get(key)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=100)
    parser.add_argument("--samples", type=int, default=2960)
    parser.add_argument("--rank", type=int, default=40)
    parser.add_argument("--max-tree-depth", type=int, default=6)
    parser.add_argument("--leaf-size", type=int, default=50)
    parser.add_argument("--scale", type=float, default=1.0e-2)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", type=Path, default=Path("results/biegrid_python_parity"))
    parser.add_argument("--sample-cache", type=Path, default=None)
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--gmres-mode", choices=("none", "preconditioned", "both"), default="none")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(name for name, _ in VARIANTS),
        default=[name for name, _ in VARIANTS],
        help="variants to run (default: all four)",
    )
    parser.add_argument(
        "--historical-budget",
        action="store_true",
        help="allow the explicit old sample prefix even when the strict planner asks for more",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mode = {"none": 0, "preconditioned": 2, "both": 3}[args.gmres_mode]
    args.output.mkdir(parents=True, exist_ok=True)
    selected_variants = {name: symmetry for name, symmetry in VARIANTS}
    cases = [
        _case(
            variant,
            selected_variants[variant],
            cells=args.cells,
            samples=args.samples,
            rank=args.rank,
            scale=args.scale,
            seed=args.seed,
            output_root=args.output,
            save_samples=args.save_samples,
            sample_cache=args.sample_cache,
            gmres_mode=mode,
            max_tree_depth=args.max_tree_depth,
            leaf_size=args.leaf_size,
            historical_budget=args.historical_budget,
        )
        for variant in args.variants
    ]
    (args.output / "case_definitions.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(
        f"[biegrid-parity] N={(args.cells + 1) ** 2} rank={args.rank} "
        f"samples={args.samples} scale={args.scale:g} cases={len(cases)}",
        flush=True,
    )
    if args.dry_run:
        print(f"[biegrid-parity] wrote {args.output / 'case_definitions.json'}", flush=True)
        return 0

    started = time.perf_counter()
    results = run_bundle(cases)
    rows = []
    for case, result in zip(cases, results):
        report = result.report if hasattr(result, "report") else result
        rows.append({
            "variant": case["operator"]["operator_type"],
            "status": report.get("status"),
            "factorization_seconds": report.get("timings_seconds", {}).get("factorization"),
            "error_seconds": report.get("timings_seconds", {}).get("error_computation"),
            "tot_num_samples": (
                report.get("errors", {}).get("tot_num_samples")
                or report.get("errors", {}).get("loaded_sample_count")
            ),
            "err_solve_2": _metric(report, "err_solve_2"),
            "err_solve_fro": _metric(report, "err_solve_fro"),
            "adjoint_consistency_error": _metric(report, "adjoint_consistency_error"),
            "adjoint_consistency_error_inv": _metric(report, "adjoint_consistency_error_inv"),
            "solve_error_rhs": _metric(report, "solve_error_rhs"),
            "output": case["output"],
        })
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "cells_per_axis": args.cells,
            "dimension": (args.cells + 1) ** 2,
            "fixed_rank": args.rank,
            "oversampling": 40,
            "oversampling_diag_blocks": 40,
            "fixed_rank_sampling_mode": "Constant",
            "max_tree_depth": args.max_tree_depth,
            "leaf_size": args.leaf_size,
            "sample_count": args.samples,
            "sample_seed": args.seed,
            "perturbation_scale": args.scale,
            "perturbation_seed": 12345,
            "gmres_mode": args.gmres_mode,
            "historical_budget": args.historical_budget,
        },
        "wall_seconds": time.perf_counter() - started,
        "cases": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    lines = [
        "# Python BIEGrid parity summary", "",
        "Same Python suite, same N/rank/samples/settings for all four variants.", "",
        "| Variant | Status | Factorization (s) | Samples | err_solve_2 | err_solve_fro | adjoint | adjoint inverse | solve RHS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fmt = lambda value: "NA" if value is None else f"{float(value):.3e}"
        seconds = "NA" if row["factorization_seconds"] is None else f"{row['factorization_seconds']:.3f}"
        lines.append(
            f"| {row['variant']} | {row['status']} | {seconds} | {row['tot_num_samples']} | "
            f"{fmt(row['err_solve_2'])} | {fmt(row['err_solve_fro'])} | "
            f"{fmt(row['adjoint_consistency_error'])} | {fmt(row['adjoint_consistency_error_inv'])} | "
            f"{fmt(row['solve_error_rhs'])} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"[biegrid-parity] summary={args.output / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
