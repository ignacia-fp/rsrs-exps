#!/usr/bin/env python3
"""Tolerance sweep for Laplace single-layer RSRS on a regular sphere."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import bempp_cl.api
from bempp_rsrs import RsrsOptions, RsrsSession, SampleBundle
from rsrs_experiments.runner import _native_rsrs_configuration
from so_kernels.bempp_cl import bempp_cl_laplace_single_layer
from so_kernels.sampling import generate_samples


def main() -> int:
    refinement = 3
    sample_rows = 1024
    seed = 20261220
    tolerances = (1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4)
    output = Path("results/laplace-sphere-tolerance")
    output.mkdir(parents=True, exist_ok=True)

    grid = bempp_cl.api.shapes.regular_sphere(refinement)
    operator = bempp_cl_laplace_single_layer(
        grid,
        assembler="dense",
        precision="double",
        expansion_order=5,
        regular_quadrature=4,
        singular_quadrature=4,
    )
    dimension = int(operator.shape[0])
    print(
        f"[sphere-laplace] dimension={dimension} refinement={refinement} "
        f"samples={sample_rows} oversampling=40",
        flush=True,
    )
    cache_path = output / "samples.npz"
    if cache_path.is_file():
        with np.load(cache_path) as cached:
            if cached["y_test"].shape != (sample_rows, dimension):
                raise RuntimeError("existing sphere sample cache has incompatible dimensions")
            y_test = cached["y_test"]
            y_sketch = cached["y_sketch"]
        print(f"[sphere-laplace] reused shared sample cache={cache_path}", flush=True)
    else:
        started = time.perf_counter()
        samples = generate_samples(
            operator, sample_count=sample_rows, seed=seed, dtype=np.float64
        )
        np.savez(cache_path, y_test=samples.y_test, y_sketch=samples.y_sketch)
        y_test, y_sketch = samples.y_test, samples.y_sketch
        print(
            f"[sphere-laplace] sampled and saved cache={cache_path} "
            f"seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )
    bundle = SampleBundle(y_test, y_sketch)
    dense = operator.matmat(np.eye(dimension, dtype=np.float64))
    results = []
    for tolerance in tolerances:
        for sample_use in ("full_cache", "level_budget"):
            old_options = {
                "max_tree_depth": 6,
                "leaf_size": 50,
                "tol_id": tolerance,
                "rank_selection": "tolerance",
                "min_num_samples": 0,
                "oversampling": 40,
                "oversampling_diag_blocks": 40,
                "fixed_rank_sampling_mode": "PerLevel",
                "symmetry": "Symmetric",
                "rank_picking": "Min",
                "factorization_threads": 6,
                "apply_threads": 6,
                "tol_null": 1.0e-16,
                "tol_ext_near": 1.0e-16,
                "tol_diag_ext": 1.0e-16,
                "planner_backend": "bempp",
                "fail_if_insufficient": True,
            }
            native, _ = _native_rsrs_configuration(old_options)
            native["sampling"]["sample_use"] = sample_use
            session = RsrsSession(
                operator.points,
                RsrsOptions.from_mapping(native),
                dtype=np.float64,
            )
            print(
                f"[sphere-laplace] start tol={tolerance:.0e} policy={sample_use} "
                f"required_global={session.required_sample_rows}",
                flush=True,
            )
            started = time.perf_counter()
            factors = session.factorize(bundle)
            factor_seconds = time.perf_counter() - started
            approximation = factors.matmat(np.eye(dimension, dtype=np.float64))
            relative_fro_error = float(
                np.linalg.norm(approximation - dense, ord="fro")
                / np.linalg.norm(dense, ord="fro")
            )
            level_rows = [
                {
                    "level": int(level["level"]),
                    "minimum_rank": int(level.get("minimum_rank", 0)),
                    "maximum_rank": int(level.get("maximum_rank", 0)),
                    "required_rows": int(level.get("minimum_sample_rows_required", 0)),
                    "rows_used": int(level.get("maximum_sample_rows_used", 0)),
                    "budget_shortfall": int(level.get("sample_budget_shortfall", 0)),
                    "active_before": int(level["active_dofs_before"]),
                    "active_after": int(level["active_dofs_after"]),
                }
                for level in factors.report.get("levels", [])
            ]
            if any(row["budget_shortfall"] for row in level_rows):
                raise AssertionError(f"sample budget shortfall: {level_rows}")
            result = {
                "tolerance": tolerance,
                "sample_use": sample_use,
                "factorization_seconds": factor_seconds,
                "relative_frobenius_error": relative_fro_error,
                "levels": level_rows,
                "native_report": factors.report,
            }
            results.append(result)
            print(
                f"[sphere-laplace] done tol={tolerance:.0e} policy={sample_use} "
                f"seconds={factor_seconds:.3f} rel_fro={relative_fro_error:.3e} "
                f"ranks={[ (x['minimum_rank'], x['maximum_rank']) for x in level_rows ]}",
                flush=True,
            )
            (output / "report.json").write_text(
                json.dumps(
                    {
                        "configuration": {
                            "operator": "Bempp-cl Laplace single layer, dense reference",
                            "refinement": refinement,
                            "dimension": dimension,
                            "sample_rows": sample_rows,
                            "oversampling": 40,
                            "seed": seed,
                            "shared_cache": str(cache_path),
                        },
                        "results": results,
                    },
                    indent=2,
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
