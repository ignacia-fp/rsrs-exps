#!/usr/bin/env python3
"""Small parallel-sampling smoke test for every so-kernels operator family.

This deliberately tests the Python sampling boundary only.  It does not run
RSRS factorization, making it suitable for a login node or a short allocation.
Backends that are not installed, or Bempp-cl cases without a supplied mesh,
are reported as skipped rather than turning a useful audit into a failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from rsrs_experiments.sampling import ParallelSamplingConfig, sample_operator


def _points(count: int = 32) -> list[list[float]]:
    i = np.arange(count, dtype=float) + 0.5
    z = 1.0 - 2.0 * i / count
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z)).tolist()


def _cases(mesh: str | None) -> list[tuple[str, dict]]:
    cases = [
        ("biegrid_real_symmetric", {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": 4}}),
        ("biegrid_real_nonsymmetric", {"operator_type": "biegrid_real_nonsymmetric", "parameters": {"cells_per_axis": 4}}),
        ("biegrid_complex_symmetric", {"operator_type": "biegrid_complex_symmetric", "parameters": {"cells_per_axis": 4}}),
        ("biegrid_complex_nonsymmetric", {"operator_type": "biegrid_complex_nonsymmetric", "parameters": {"cells_per_axis": 4}}),
        ("bempp_rs_laplace_single_layer", {"operator_type": "bempp_rs_laplace_single_layer", "parameters": {"refinement_level": 1, "function_space_degree": 0, "quadrature_degree": 4, "singular_quadrature_degree": 4, "global_tree_depth": 2, "expansion_order": 4}}),
        ("laplace_particle_fmm", {"operator_type": "laplace_particle_fmm", "parameters": {"sources": _points(), "targets": _points(), "expansion_order": 4, "n_crit": 8, "block_size": 8, "diagonal_shift": 2.0}}),
    ]
    if mesh is not None:
        cases.extend([
            ("bempp_cl_laplace_single_layer", {"operator_type": "bempp_cl_laplace_single_layer", "parameters": {"grid": mesh, "assembler": "dense", "precision": "double", "expansion_order": 4}}),
            ("bempp_cl_helmholtz_combined", {"operator_type": "bempp_cl_helmholtz_combined", "parameters": {"grid": mesh, "kappa": 0.5, "assembler": "dense", "precision": "double", "expansion_order": 4}}),
        ])
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mesh", type=Path, help="include the two Bempp-cl cases using this mesh")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--openmp-threads", type=int, default=1)
    args = parser.parse_args()
    destination = args.output or Path(tempfile.mkdtemp(prefix="so-kernels-sampling-smoke-"))
    destination.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, spec in _cases(None if args.mesh is None else str(args.mesh)):
        output = destination / name
        try:
            result = sample_operator(ParallelSamplingConfig(
                operator=spec,
                sample_count=args.samples,
                output=output,
                workers=args.workers,
                batch_size=args.batch_size,
                blas_threads=args.blas_threads,
                openmp_threads=args.openmp_threads,
                validation="sampled",
                validation_workers=args.workers,
            ))
        except (ImportError, ModuleNotFoundError) as error:
            print(f"[smoke] {name}: SKIP missing backend ({error})", flush=True)
            summary.append({"name": name, "status": "skipped", "reason": str(error)})
            continue
        except Exception as error:  # keep the audit moving across optional backends
            print(f"[smoke] {name}: FAIL {type(error).__name__}: {error}", flush=True)
            summary.append({"name": name, "status": "failed", "error": str(error)})
            continue
        profile = result.report.get("sampling_profile", {})
        print(f"[smoke] {name}: PASS rows={result.report['effective_sample_count']} seconds={profile.get('total_seconds', 0.0):.2f}", flush=True)
        summary.append({"name": name, "status": "passed", "report": str(output / "sampling_report.json")})
    payload = {"output": str(destination), "cases": summary}
    (destination / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 1 if any(item["status"] == "failed" for item in summary) else 0


if __name__ == "__main__":
    sys.exit(main())
