#!/usr/bin/env python3
"""10k BIEGrid policy check on one immutable cache, via memory and Rust HDF5."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from bempp_rsrs import RsrsOptions, RsrsSession, SampleBundle
from rsrs_experiments.cache import SampleCache, export_hdf5_cache
from rsrs_experiments.runner import _native_rsrs_configuration
from rsrs_experiments.sampling import ParallelSamplingConfig, sample_operator
from so_kernels import BIEGridOperator


CELLS = 100
ROWS = 4096
FIXED_RANK = 40
TOLERANCE = 1.0e-2
SEED = 20261219


def _old_options(rank_mode: str, sample_use: str) -> dict:
    value = {
        "max_tree_depth": 6,
        "leaf_size": 50,
        "tol_id": FIXED_RANK if rank_mode == "fixed" else TOLERANCE,
        "rank_selection": rank_mode,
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
    native, _ = _native_rsrs_configuration(value)
    native["sampling"]["sample_use"] = sample_use
    assert native["sampling"]["sample_use"] == sample_use
    return native


def _factorize(
    operator: BIEGridOperator,
    native_options: dict,
    arrays: dict[str, np.ndarray],
    hdf5_path: Path,
    *,
    use_hdf5: bool,
) -> dict:
    session = RsrsSession(
        operator.points,
        RsrsOptions.from_mapping(native_options),
        dtype=operator.dtype,
    )
    print(
        f"[biegrid-10k] path={'rust_hdf5' if use_hdf5 else 'python_memory'} "
        f"rank={native_options['rank']['type']} policy="
        f"{native_options['sampling']['sample_use']} required_rows={session.required_sample_rows}",
        flush=True,
    )
    if session.required_sample_rows > ROWS:
        raise RuntimeError(
            f"fixed global planner requires {session.required_sample_rows} rows; cache has {ROWS}"
        )
    started = time.perf_counter()
    if use_hdf5:
        # Call the PyO3 Rust session directly, bypassing the higher-level
        # Python session façade. This exercises Rust's HDF5 workspace path.
        native_factors = session._native.factorize_hdf5(
            str(hdf5_path), rows=ROWS
        )
        report = json.loads(native_factors.report_json)
        apply_factors = native_factors
    else:
        bundle = SampleBundle(arrays["y_test"], arrays["y_sketch"])
        factors = session.factorize(bundle)
        report = factors.report
        apply_factors = factors
    factorization_seconds = time.perf_counter() - started

    rng = np.random.default_rng(1701)
    probes = rng.standard_normal((operator.dimension, 8)).astype(operator.dtype)
    exact = operator.matmat(probes)
    approximate = apply_factors.matmat(probes)
    relative_probe_error = float(
        np.linalg.norm(approximate - exact) / np.linalg.norm(exact)
    )
    levels = [
        {
            "level": int(level["level"]),
            "active_before": int(level["active_dofs_before"]),
            "active_after": int(level["active_dofs_after"]),
            "rank_min": int(level.get("minimum_rank", 0)),
            "rank_max": int(level.get("maximum_rank", 0)),
            "required_rows": int(level.get("minimum_sample_rows_required", 0)),
            "shortfall": int(level.get("sample_budget_shortfall", 0)),
            "rows_used": int(level.get("maximum_sample_rows_used", 0)),
        }
        for level in report.get("levels", [])
    ]
    if not levels or any(level["shortfall"] for level in levels):
        raise AssertionError(f"missing levels or budget shortfall: {levels}")
    if native_options["sampling"]["sample_use"] == "full_cache":
        if any(level["required_rows"] and level["rows_used"] != ROWS for level in levels):
            raise AssertionError(f"full_cache did not use the selected full prefix: {levels}")
    else:
        if any(level["rows_used"] != level["required_rows"] for level in levels):
            raise AssertionError(f"level_budget disagrees with Rust's active-level budget: {levels}")
    return {
        "path": "rust_hdf5" if use_hdf5 else "python_memory",
        "rank_mode": native_options["rank"]["type"],
        "sample_use": native_options["sampling"]["sample_use"],
        "available_rows": ROWS,
        "planned_global_required_rows": int(session.required_sample_rows),
        "factorization_seconds": factorization_seconds,
        "relative_probe_error": relative_probe_error,
        "levels": levels,
        "native_report": report,
    }


def main() -> int:
    output = Path("results/biegrid-policy-validation-10k")
    cache_path = output / "immutable_shared_cache"
    output.mkdir(parents=True, exist_ok=True)
    operator_spec = {
        "operator_type": "biegrid_real_symmetric",
        "parameters": {
            "cells_per_axis": CELLS,
            "perturbation_scale": 1.0e-2,
            "perturbation_seed": 12345,
        },
    }
    operator = BIEGridOperator(
        cells_per_axis=CELLS,
        variant="real_symmetric",
        perturbation_scale=1.0e-2,
        perturbation_seed=12345,
    )
    print(
        f"[biegrid-10k] dimension={operator.dimension} rows={ROWS} "
        f"threads=6 cache={cache_path}",
        flush=True,
    )
    if not (cache_path / "manifest.json").is_file():
        sample_operator(
            ParallelSamplingConfig(
                operator=operator_spec,
                sample_count=ROWS,
                output=cache_path,
                workers=1,
                batch_size=30,
                blas_threads=1,
                openmp_threads=1,
                seed=SEED,
                test_distribution="gaussian",
                symmetry="symmetric",
                validation="sampled",
                validation_workers=1,
                validation_batch_size=30,
                validation_tolerance=5.0e-4,
                store_test_matrices=True,
            )
        )
    cache = SampleCache(cache_path)
    if int(cache.manifest["sample_count"]) < ROWS:
        raise RuntimeError("shared cache is shorter than the requested sample prefix")
    hdf5_path = export_hdf5_cache(cache, remove_arrays=False)
    print(f"[biegrid-10k] immutable_hdf5={hdf5_path}", flush=True)
    arrays = cache.arrays(max_rows=ROWS)

    results = []
    # The small baseline already covered full_cache for both rank modes.
    # At 10k, compare the dynamic per-level rule through both APIs so the
    # duplicate whole-prefix factorization does not dominate this validation.
    for rank_mode in ("fixed", "tolerance"):
        for sample_use in ("level_budget",):
            options = _old_options(rank_mode, sample_use)
            python_result = _factorize(
                operator, options, arrays, hdf5_path, use_hdf5=False
            )
            rust_result = _factorize(
                operator, options, arrays, hdf5_path, use_hdf5=True
            )
            if python_result["levels"] != rust_result["levels"]:
                raise AssertionError(
                    "Python in-memory and Rust HDF5 policy reports differ: "
                    f"{python_result['levels']} != {rust_result['levels']}"
                )
            if not np.isclose(
                python_result["relative_probe_error"],
                rust_result["relative_probe_error"],
                rtol=1.0e-8,
                atol=1.0e-12,
            ):
                raise AssertionError("shared-cache Python and Rust results differ numerically")
            results.extend((python_result, rust_result))
            print(
                f"[biegrid-10k] parity rank={rank_mode} policy={sample_use} "
                f"level_reports=identical probe_errors="
                f"{python_result['relative_probe_error']:.3e}/"
                f"{rust_result['relative_probe_error']:.3e}",
                flush=True,
            )
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "configuration": {
                    "cells_per_axis": CELLS,
                    "dimension": operator.dimension,
                    "samples": ROWS,
                    "fixed_rank": FIXED_RANK,
                    "tolerance": TOLERANCE,
                    "oversampling": 40,
                    "seed": SEED,
                    "shared_cache": str(hdf5_path),
                },
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[biegrid-10k] report={report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
