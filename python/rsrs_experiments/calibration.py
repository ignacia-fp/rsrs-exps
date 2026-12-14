"""Machine-local Rayon/BLAS thread calibration.

The calibration deliberately uses synthetic dense panels.  It does not import
BEMPP, construct a mesh, or touch an RSRS sample cache, so it can be run once
per compute-node class and reused by later experiments.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.linalg as sla
from threadpoolctl import threadpool_info, threadpool_limits


def _backend_descriptor(info: list[dict]) -> dict:
    """Describe the active BLAS backend and its thread-control mechanism."""
    if info:
        controls = {
            "openblas": "OPENBLAS_NUM_THREADS",
            "mkl": "MKL_NUM_THREADS",
            "blis": "BLIS_NUM_THREADS",
        }
        entry = next(
            (
                candidate
                for candidate in info
                if any(
                    key in str(candidate.get("internal_api", "")).lower()
                    for key in controls
                )
            ),
            info[0],
        )
        api = str(entry.get("internal_api", "unknown")).lower()
        mechanism = next((value for key, value in controls.items() if key in api), None)
        return {
            "name": entry.get("internal_api", "unknown"),
            "version": entry.get("version"),
            "architecture": entry.get("architecture"),
            "control_mechanism": mechanism,
            "control_verified": mechanism is not None,
            "discovery": "threadpoolctl",
        }
    if platform.system() == "Darwin":
        return {
            "name": "Accelerate",
            "version": None,
            "architecture": platform.machine(),
            "control_mechanism": "VECLIB_MAXIMUM_THREADS",
            "control_verified": False,
            "discovery": "platform fallback",
        }
    return {
        "name": "unknown",
        "version": None,
        "architecture": platform.machine(),
        "control_mechanism": None,
        "control_verified": False,
        "discovery": "none",
    }


def calibrated_blas_threads(
    profile_path: Path,
    *,
    kernel: str = "qr",
    size: int = 512,
    fallback: int = 1,
    allow_unverified_backend: bool = False,
) -> tuple[int, dict]:
    """Resolve a safe global BLAS count from a calibration profile.

    This is the first integration layer: it selects the best measured count
    for a representative panel.  Per-level selection will be added to the
    native scheduler once it can change BLAS settings at level barriers.
    """
    profile = json.loads(Path(profile_path).expanduser().read_text())
    if not profile.get("thread_control_supported", False) and not allow_unverified_backend:
        return max(1, int(fallback)), {
            "policy": "calibrated",
            "applied": False,
            "reason": "profile has no controllable BLAS runtime",
        }
    rows = [row for row in profile.get("measurements", []) if row["kernel"] == kernel]
    if not rows:
        return max(1, int(fallback)), {
            "policy": "calibrated",
            "applied": False,
            "reason": f"no measurements for kernel {kernel!r}",
        }
    nearest = min({int(row["size"]) for row in rows}, key=lambda value: abs(value - size))
    candidates = [row for row in rows if int(row["size"]) == nearest]
    best = min(candidates, key=lambda row: float(row["seconds"]))
    empirical = not bool(profile.get("thread_control_supported", False))
    return int(best["blas_threads"]), {
        "policy": "calibrated",
        "applied": True,
        "verification_mode": "empirical" if empirical else "verified",
        "backend": profile.get("backend", {}).get("name"),
        "kernel": kernel,
        "requested_size": int(size),
        "calibration_size": nearest,
        "blas_threads": int(best["blas_threads"]),
        "seconds": float(best["seconds"]),
    }


def _thread_candidates(max_threads: int | None) -> list[int]:
    limit = max_threads or (os.cpu_count() or 1)
    limit = max(1, int(limit))
    values = [1]
    value = 2
    while value < limit:
        values.append(value)
        value *= 2
    if limit not in values:
        values.append(limit)
    return sorted(set(values))


def _timed(operation, repeats: int) -> float:
    samples = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def _benchmark_kernel(name: str, size: int, threads: int, repeats: int, rng) -> float:
    # Keep panels square and deterministic.  The dimensions are deliberately
    # small enough for an installation-time calibration on a login/compute node.
    a = rng.standard_normal((size, size))
    a += np.eye(size, dtype=a.dtype) * 0.1
    b = rng.standard_normal((size, max(8, min(size, 64))))

    if name == "gemm":
        operation = lambda: a @ b
    elif name == "qr":
        operation = lambda: sla.qr(a, mode="economic", check_finite=False)
    elif name == "lu":
        operation = lambda: sla.lu_factor(a, check_finite=False)
    elif name == "cholesky":
        spd = a @ a.T + np.eye(size, dtype=a.dtype) * size
        operation = lambda: sla.cho_factor(spd, lower=True, check_finite=False)
    else:  # pragma: no cover - guarded by the constant below
        raise ValueError(f"unknown calibration kernel {name!r}")

    with threadpool_limits(limits=threads, user_api="blas"):
        # Warm up both the BLAS/LAPACK dispatch and any lazy thread pool.
        operation()
        return _timed(operation, repeats)


def _subprocess_benchmark(
    name: str, size: int, threads: int, repeats: int, seed: int, variable: str
) -> float:
    """Run one candidate in a fresh interpreter for startup-only backends."""
    environment = os.environ.copy()
    environment[variable] = str(threads)
    environment.setdefault("OMP_NUM_THREADS", "1")
    command = [
        sys.executable,
        "-m",
        "rsrs_experiments",
        "calibrate",
        "--worker",
        "--kernel",
        name,
        "--size",
        str(size),
        "--threads",
        str(threads),
        "--repeats",
        str(repeats),
        "--seed",
        str(seed),
    ]
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return float(json.loads(result.stdout.strip().splitlines()[-1])["seconds"])


def run_calibration(
    output: Path,
    *,
    sizes: Iterable[int] = (128, 256, 512),
    max_threads: int | None = None,
    repeats: int = 2,
    seed: int = 1701,
    force: bool = False,
) -> dict:
    """Benchmark representative dense kernels and write a JSON profile."""

    sizes = [int(size) for size in sizes]
    if not sizes or any(size < 16 for size in sizes):
        raise ValueError("calibration sizes must be positive and at least 16")
    if repeats < 1:
        raise ValueError("repeats must be at least one")

    threads = _thread_candidates(max_threads)
    kernels = ("gemm", "qr", "lu", "cholesky")
    info = threadpool_info()
    backend = _backend_descriptor(info)
    thread_control_supported = bool(backend["control_verified"])
    use_subprocess = (
        not thread_control_supported and backend["control_mechanism"] is not None
    )
    if use_subprocess:
        print(
            f"[calibration] backend={backend['name']} "
            f"control={backend['control_mechanism']} using fresh subprocesses",
            flush=True,
        )
    elif not thread_control_supported:
        print(
            "[calibration] warning: no verified BLAS thread control; timings are "
            "informative, but recommendations must not be applied automatically",
            flush=True,
        )
    rng = np.random.default_rng(seed)
    measurements = []
    for size in sizes:
        for kernel in kernels:
            for blas_threads in threads:
                if use_subprocess:
                    seconds = _subprocess_benchmark(
                        kernel,
                        size,
                        blas_threads,
                        repeats,
                        seed + size,
                        backend["control_mechanism"],
                    )
                else:
                    seconds = _benchmark_kernel(kernel, size, blas_threads, repeats, rng)
                measurements.append(
                    {
                        "kernel": kernel,
                        "size": size,
                        "blas_threads": blas_threads,
                        "seconds": seconds,
                    }
                )
                print(
                    f"[calibration] kernel={kernel} size={size} "
                    f"blas_threads={blas_threads} seconds={seconds:.6f}",
                    flush=True,
                )

    profile = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "hostname": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "threadpools": info,
        "backend": backend,
        "thread_control_supported": thread_control_supported,
        "verification_mode": "verified" if thread_control_supported else "empirical",
        "calibration": {
            "sizes": sizes,
            "kernels": list(kernels),
            "blas_thread_candidates": threads,
            "repeats": repeats,
            "seed": seed,
        },
        "measurements": measurements,
    }
    output = Path(output).expanduser()
    if output.exists() and not force:
        raise FileExistsError(
            f"calibration profile already exists: {output}; pass --force to recalibrate"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    recommendations = {}
    for size in sizes:
        for kernel in kernels:
            rows = [
                row for row in measurements
                if row["size"] == size and row["kernel"] == kernel
            ]
            best = min(rows, key=lambda row: row["seconds"])
            recommendations[f"{kernel}:{size}"] = {
                "blas_threads": best["blas_threads"],
                "seconds": best["seconds"],
            }
    profile["recommendations"] = recommendations
    output.write_text(json.dumps(profile, indent=2) + "\n")
    print(f"[calibration] profile={output}", flush=True)
    return profile


def calibration_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "calibrate",
        help="benchmark dense kernels and write a machine-local thread profile",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--max-threads", type=int)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--force", action="store_true", help="replace an existing profile"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kernel", choices=("gemm", "qr", "lu", "cholesky"), help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    parser.set_defaults(handler=_calibration_command)


def _calibration_command(args: argparse.Namespace) -> int:
    if args.worker:
        if not all((args.kernel, args.size, args.threads)):
            raise ValueError("calibration worker arguments are incomplete")
        rng = np.random.default_rng(args.seed)
        seconds = _benchmark_kernel(args.kernel, args.size, args.threads, args.repeats, rng)
        print(json.dumps({"seconds": seconds}))
        return 0
    if args.output is None:
        raise ValueError("--output is required unless running an internal worker")
    run_calibration(
        args.output,
        sizes=args.sizes,
        max_threads=args.max_threads,
        repeats=args.repeats,
        seed=args.seed,
        force=args.force,
    )
    return 0
