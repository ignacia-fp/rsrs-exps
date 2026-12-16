#!/usr/bin/env python3
"""Benchmark one installed FMM backend on a shared deterministic point cloud.

The process is intentionally single-backend: KiFMM and ExaFMM must be
benchmarked in separate processes so their native libraries cannot be
accidentally mixed. Construction (tree/setup) and repeated matvec timings are
reported separately for Laplace and Helmholtz.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def _scalar_output(values, count: int):
    """Unify KiFMM's (n, 4) scalar buffer with ExaFMM's (n,) output."""
    output = np.asarray(values)
    if output.ndim == 2 and output.shape == (count, 4):
        output = output[:, 0]
    return output.reshape(count)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("kifmm", "exafmm"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--points", type=int, default=20_000)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--expansion-order", type=int, default=5)
    parser.add_argument("--ncrit", type=int, default=400)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.points < 20_000:
        raise SystemExit("--points must be at least 20000")

    import bempp_cl.api
    from bempp_cl.api.fmm.exafmm import ExafmmInterface
    from bempp_cl.api.fmm.kifmm import KifmmInterface

    bempp_cl.api.GLOBAL_PARAMETERS.fmm.expansion_order = args.expansion_order
    bempp_cl.api.GLOBAL_PARAMETERS.fmm.ncrit = args.ncrit
    rng = np.random.default_rng(args.seed)
    points = rng.uniform(-0.5, 0.5, size=(3, args.points)).astype(np.float64)
    result = {
        "backend": args.backend,
        "version": args.version,
        "points": args.points,
        "seed": args.seed,
        "expansion_order": args.expansion_order,
        "ncrit": args.ncrit,
        "kappa": args.kappa,
        "repetitions": args.repetitions,
        "process": {"pid": os.getpid()},
        "kernels": {},
    }

    interface_class = KifmmInterface if args.backend == "kifmm" else ExafmmInterface
    # The two Bempp-cl adapters use different coordinate conventions:
    # KiFMM consumes (3, N), whereas the ExaFMM Python bindings consume
    # (N, 3).  These are only views/layouts of the same deterministic cloud.
    backend_points = points if args.backend == "kifmm" else points.T
    for mode in ("laplace", "helmholtz"):
        kwargs = dict(
            source_points=backend_points,
            target_points=backend_points,
            mode=mode,
            depth=0,
            expansion_order=args.expansion_order,
            ncrit=args.ncrit,
            precision="double",
        )
        if mode == "helmholtz":
            kwargs["wavenumber"] = args.kappa
        started = time.perf_counter()
        interface = interface_class(**kwargs)
        construction_seconds = time.perf_counter() - started
        if mode == "laplace":
            charges = rng.standard_normal(args.points).astype(np.float64)
        else:
            charges = (rng.standard_normal(args.points) + 1j * rng.standard_normal(args.points)).astype(np.complex128)

        # Exclude first-call allocation/JIT effects from the repeated timings.
        interface.evaluate(charges)
        timings = []
        for _ in range(args.repetitions):
            started = time.perf_counter()
            values = _scalar_output(interface.evaluate(charges), args.points)
            timings.append(time.perf_counter() - started)
        result["kernels"][mode] = {
            "construction_seconds": construction_seconds,
            "warmup_output_norm": float(np.linalg.norm(values)),
            "matvec_seconds": timings,
            "matvec_mean_seconds": float(np.mean(timings)),
            "matvec_min_seconds": float(np.min(timings)),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
