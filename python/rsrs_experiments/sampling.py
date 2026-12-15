"""Process-isolated, deterministic, batched sampling and validation."""

from __future__ import annotations

import concurrent.futures as cf
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Literal, Mapping

import numpy as np
from threadpoolctl import threadpool_limits

from .cache import (
    FAMILIES,
    TEST_GENERATOR_VERSION,
    SampleCache,
    assemble_cache,
    test_rows,
)


ValidationMode = Literal["none", "sampled", "all"]
MAX_OPERATOR_COLUMNS = 30


@dataclass(frozen=True)
class ParallelSamplingConfig:
    operator: Mapping[str, Any]
    sample_count: int
    output: Path
    workers: int = 1
    batch_size: int = 10
    blas_threads: int = 1
    openmp_threads: int = 1
    seed: int = 0
    test_distribution: str = "auto"
    sparse_inverse_density: int = 8
    generator_version: int = TEST_GENERATOR_VERSION
    symmetry: Literal["auto", "symmetric", "nonsymmetric"] = "auto"
    warmup: bool = True
    resume: bool = True
    validation: ValidationMode = "none"
    validation_workers: int | None = None
    validation_batch_size: int | None = None
    validation_tolerance: float = 5.0e-4
    store_test_matrices: bool = False
    workspace: Path | None = None
    cleanup_workspace: bool = True
    environment: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sample_count < 1 or self.workers < 1 or self.batch_size < 1:
            raise ValueError("sample_count, workers, and batch_size must be positive")
        if self.validation_workers is not None and self.validation_workers < 1:
            raise ValueError("validation_workers must be positive")
        if self.validation_batch_size is not None and self.validation_batch_size < 1:
            raise ValueError("validation_batch_size must be positive")
        if self.blas_threads < 1 or self.openmp_threads < 1:
            raise ValueError("blas_threads and openmp_threads must be positive")
        if self.sparse_inverse_density < 1:
            raise ValueError("sparse_inverse_density must be positive")
        if self.generator_version not in {1, TEST_GENERATOR_VERSION}:
            raise ValueError(f"unsupported test generator version {self.generator_version}")


@dataclass(frozen=True)
class ParallelSamplingResult:
    cache: SampleCache
    report: dict[str, Any]


_OPERATOR: Any | None = None
_WORKER_DIRECTORY: Path | None = None
_WARMED_Y = False
_WARMED_Z = False
_WORKER_ASSEMBLY_SECONDS = 0.0
_WORKER_STARTUP_SECONDS = 0.0
_WORKER_BLAS_THREADS = 1
_WORKER_OPENMP_THREADS = 1


def _apply(operator: Any, vectors: np.ndarray) -> np.ndarray:
    if vectors.ndim == 2 and vectors.shape[1] > MAX_OPERATOR_COLUMNS:
        result = np.concatenate(
            [
                _apply(operator, vectors[:, start : start + MAX_OPERATOR_COLUMNS])
                for start in range(0, vectors.shape[1], MAX_OPERATOR_COLUMNS)
            ],
            axis=1,
        )
    elif hasattr(operator, "matmat"):
        with threadpool_limits(limits=_WORKER_BLAS_THREADS, user_api="blas"):
            with threadpool_limits(limits=_WORKER_OPENMP_THREADS, user_api="openmp"):
                result = np.asarray(operator.matmat(vectors))
    else:
        with threadpool_limits(limits=_WORKER_BLAS_THREADS, user_api="blas"):
            with threadpool_limits(limits=_WORKER_OPENMP_THREADS, user_api="openmp"):
                result = np.asarray(operator @ vectors)
    if result.size != vectors.size:
        raise RuntimeError(f"operator returned {result.size} entries, expected {vectors.size}")
    return result.reshape(vectors.shape)


def _transpose(operator: Any) -> Any:
    candidate = getattr(operator, "transpose_operator", None)
    if candidate is not None:
        return candidate
    if hasattr(operator, "transpose_matmat"):
        class View:
            shape = operator.shape
            dtype = operator.dtype

            @staticmethod
            def matmat(values):
                return operator.transpose_matmat(values)

        return View()
    raise TypeError("nonsymmetric sampling requires an explicit algebraic transpose")


def _worker_init(operator_spec: Mapping[str, Any], root: str, environment: Mapping[str, str], blas_threads: int = 1, openmp_threads: int = 1):
    global _OPERATOR, _WORKER_DIRECTORY, _WARMED_Y, _WARMED_Z
    global _WORKER_ASSEMBLY_SECONDS, _WORKER_STARTUP_SECONDS, _WORKER_BLAS_THREADS, _WORKER_OPENMP_THREADS
    worker_started = time.perf_counter()
    from so_kernels import create_operator

    for key, value in environment.items():
        os.environ[str(key)] = str(value)
    _WORKER_BLAS_THREADS = int(blas_threads)
    _WORKER_OPENMP_THREADS = int(openmp_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_WORKER_BLAS_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(_WORKER_BLAS_THREADS))
    os.environ.setdefault("BLIS_NUM_THREADS", str(_WORKER_BLAS_THREADS))
    os.environ.setdefault("OMP_NUM_THREADS", str(_WORKER_OPENMP_THREADS))
    workers_root = Path(root)
    workers_root.mkdir(parents=True, exist_ok=True)
    # Do not rely only on a PID: schedulers and repeated runs may reuse process
    # identifiers while stale ExaFMM files still exist.  A fresh directory for
    # every spawned process isolates all fixed-name runtime files as well as
    # ordinary temporary and cache files.
    worker_root = Path(
        tempfile.mkdtemp(prefix=f"worker_{os.getpid()}_", dir=workers_root)
    )
    os.chdir(worker_root)
    for variable in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
        os.environ[variable] = str(worker_root)
    tempfile.tempdir = str(worker_root)
    _WORKER_DIRECTORY = worker_root
    assembly_started = time.perf_counter()
    _OPERATOR = create_operator(operator_spec)
    _WORKER_ASSEMBLY_SECONDS = time.perf_counter() - assembly_started
    _WORKER_STARTUP_SECONDS = time.perf_counter() - worker_started
    _WARMED_Y = False
    _WARMED_Z = False


def _has_z(operator: Any, symmetry: str) -> bool:
    if symmetry == "symmetric":
        return False
    if symmetry == "nonsymmetric":
        return True
    return not bool(getattr(operator, "symmetric", False))


def _sample_batch(task: Mapping[str, Any]) -> dict[str, Any]:
    global _WARMED_Y, _WARMED_Z
    assert _OPERATOR is not None
    operator = _OPERATOR
    row_start, row_stop = int(task["row_start"]), int(task["row_stop"])
    dimension = int(operator.shape[0])
    if operator.shape != (dimension, dimension):
        raise ValueError(f"RSRS requires a square operator, got {operator.shape}")
    dtype = np.dtype(getattr(operator, "dtype", np.float64))
    has_z = _has_z(operator, str(task["symmetry"]))
    if row_start == 0 and hasattr(operator, "points"):
        points = np.asarray(operator.points, dtype=np.float64)
        if points.shape != (dimension, 3):
            raise ValueError(
                f"operator points must have shape ({dimension}, 3), got {points.shape}"
            )
        points_path = Path(task["cache"]) / "points.npy"
        temporary_points = points_path.with_suffix(".tmp.npy")
        np.save(temporary_points, points)
        temporary_points.replace(points_path)
    started = time.perf_counter()
    omega_y = test_rows(
        dimension, row_start, row_stop, task["seed"], 0, dtype,
        task["test_distribution"], task["sparse_inverse_density"], task["generator_version"],
    ).T
    if task["warmup"] and not _WARMED_Y:
        _apply(operator, omega_y[:, :1])
        _WARMED_Y = True
    y_started = time.perf_counter()
    y = _apply(operator, omega_y)
    y_seconds = time.perf_counter() - y_started
    values = {"y_sketch": y.T}
    if task["store_test_matrices"]:
        values["y_test"] = omega_y.T
    z_seconds = 0.0
    if has_z:
        omega_z = test_rows(
            dimension, row_start, row_stop, task["seed"], 1, dtype,
            task["test_distribution"], task["sparse_inverse_density"], task["generator_version"],
        ).T
        transpose = _transpose(operator)
        if task["warmup"] and not _WARMED_Z:
            _apply(transpose, omega_z[:, :1])
            _WARMED_Z = True
        z_started = time.perf_counter()
        z = _apply(transpose, omega_z)
        z_seconds = time.perf_counter() - z_started
        values["z_sketch"] = z.T
        if task["store_test_matrices"]:
            values["z_test"] = omega_z.T

    chunk = Path(task["chunk"])
    temporary = chunk.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        row_start=row_start,
        row_stop=row_stop,
        fingerprint=np.asarray(task["fingerprint"]),
        **values,
    )
    temporary.replace(chunk)
    result = {
        "row_start": row_start,
        "row_stop": row_stop,
        "count": row_stop - row_start,
        "dimension": dimension,
        "dtype": dtype.str,
        "has_z": has_z,
        "worker_pid": os.getpid(),
        "worker_directory": str(_WORKER_DIRECTORY),
        "chunk": str(chunk),
        "y_apply_seconds": y_seconds,
        "z_apply_seconds": z_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "operator_assembly_seconds": _WORKER_ASSEMBLY_SECONDS,
        "worker_startup_seconds": _WORKER_STARTUP_SECONDS,
        "blas_threads": _WORKER_BLAS_THREADS,
        "openmp_threads": _WORKER_OPENMP_THREADS,
    }
    print(
        f"[sampling-worker] pid={os.getpid()} rows={row_start}:{row_stop} "
        f"elapsed={result['elapsed_seconds']:.3f}s",
        flush=True,
    )
    return result


def _validate_batch(task: Mapping[str, Any]) -> dict[str, Any]:
    assert _OPERATOR is not None
    operator = _OPERATOR
    row_start, row_stop = int(task["row_start"]), int(task["row_stop"])
    arrays = Path(task["cache"]) / "arrays"
    y_test_path = arrays / "y_test.npy"
    y_test = (
        np.asarray(np.load(y_test_path, mmap_mode="r")[row_start:row_stop])
        if y_test_path.is_file()
        else test_rows(
            int(task["dimension"]), row_start, row_stop, int(task["seed"]), 0,
            np.dtype(task["dtype"]),
            str(task["test_distribution"]), int(task["sparse_inverse_density"]),
            int(task["generator_version"]),
        )
    )
    y_sketch = np.asarray(np.load(arrays / "y_sketch.npy", mmap_mode="r")[row_start:row_stop])
    actual_y = _apply(operator, y_test.T).T
    y_row_errors = np.linalg.norm(actual_y - y_sketch, axis=1) / np.maximum(
        np.linalg.norm(y_sketch, axis=1), np.finfo(float).tiny
    )
    errors = {"y": float(y_row_errors.max())}
    z_test_path = arrays / "z_test.npy"
    z_sketch_path = arrays / "z_sketch.npy"
    if z_test_path.exists() or z_sketch_path.exists():
        z_test = (
            np.asarray(np.load(z_test_path, mmap_mode="r")[row_start:row_stop])
            if z_test_path.is_file()
            else test_rows(
                int(task["dimension"]), row_start, row_stop, int(task["seed"]), 1,
                np.dtype(task["dtype"]),
                str(task["test_distribution"]), int(task["sparse_inverse_density"]),
                int(task["generator_version"]),
            )
        )
        z_sketch = np.asarray(
            np.load(arrays / "z_sketch.npy", mmap_mode="r")[row_start:row_stop]
        )
        actual_z = _apply(_transpose(operator), z_test.T).T
        z_row_errors = np.linalg.norm(actual_z - z_sketch, axis=1) / np.maximum(
            np.linalg.norm(z_sketch, axis=1), np.finfo(float).tiny
        )
        errors["z"] = float(z_row_errors.max())
    result = {
        "row_start": row_start,
        "row_stop": row_stop,
        "worker_pid": os.getpid(),
        "errors": errors,
        "max_error": max(errors.values()),
        "operator_assembly_seconds": _WORKER_ASSEMBLY_SECONDS,
        "worker_startup_seconds": _WORKER_STARTUP_SECONDS,
        "blas_threads": _WORKER_BLAS_THREADS,
        "openmp_threads": _WORKER_OPENMP_THREADS,
    }
    print(
        f"[validation-worker] pid={os.getpid()} rows={result['row_start']}:"
        f"{result['row_stop']} max_error={result['max_error']:.3e}",
        flush=True,
    )
    return result


def _ranges(total: int, batch_size: int) -> list[tuple[int, int]]:
    return [(start, min(start + batch_size, total)) for start in range(0, total, batch_size)]


def _existing_result(
    chunk: Path, row_start: int, row_stop: int, fingerprint: str
) -> dict | None:
    if not chunk.exists():
        return None
    try:
        with np.load(chunk) as values:
            if int(values["row_start"]) != row_start or int(values["row_stop"]) != row_stop:
                return None
            if str(values["fingerprint"].item()) != fingerprint:
                return None
            y = values["y_sketch"]
            return {
                "row_start": row_start,
                "row_stop": row_stop,
                "count": row_stop - row_start,
                "dimension": int(y.shape[1]),
                "dtype": y.dtype.str,
                "has_z": "z_sketch" in values,
                "worker_pid": None,
                "worker_directory": None,
                "chunk": str(chunk),
                "y_apply_seconds": 0.0,
                "z_apply_seconds": 0.0,
                "elapsed_seconds": 0.0,
                "resumed": True,
            }
    except (OSError, ValueError, KeyError):
        return None


def _selected_validation(
    total: int, batch_size: int, mode: ValidationMode
) -> list[tuple[int, int]]:
    ranges = _ranges(total, batch_size)
    if mode == "all" or len(ranges) <= 3:
        return ranges
    indices = sorted({0, len(ranges) // 2, len(ranges) - 1})
    return [ranges[index] for index in indices]


def sample_operator(config: ParallelSamplingConfig) -> ParallelSamplingResult:
    total_started = time.perf_counter()
    output = Path(config.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    workspace = (
        Path(os.path.expandvars(str(config.workspace))).resolve()
        if config.workspace is not None
        else output
    )
    chunks = workspace / "chunks"
    workers_root = workspace / "workers"
    chunks.mkdir(parents=True, exist_ok=True)
    workers_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    completed = []
    # A target increase must not invalidate already generated rows.  Sample
    # identity depends on the operator, RNG seed and algebraic convention, not
    # on how many rows the user ultimately requests.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "operator": dict(config.operator),
                "seed": config.seed,
                "test_distribution": config.test_distribution,
                "sparse_inverse_density": config.sparse_inverse_density,
                "generator_version": config.generator_version,
                "symmetry": config.symmetry,
            },
            sort_keys=True,
        ).encode("utf8")
    ).hexdigest()
    effective_sample_count = config.sample_count
    manifest_path = output / "manifest.json"
    if config.resume and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text())
            if previous.get("fingerprint") == fingerprint:
                effective_sample_count = max(
                    effective_sample_count, int(previous.get("sample_count", 0))
                )
            else:
                raise ValueError(
                    f"sample cache {output} uses a different operator, seed, "
                    "symmetry, or test distribution; choose a new output path "
                    "instead of overwriting it"
                )
        except (OSError, ValueError, TypeError):
            raise
    for row_start, row_stop in _ranges(effective_sample_count, config.batch_size):
        chunk = chunks / f"batch_{row_start:09d}_{row_stop:09d}.npz"
        existing = (
            _existing_result(chunk, row_start, row_stop, fingerprint)
            if config.resume
            else None
        )
        if existing is not None:
            completed.append(existing)
        else:
            tasks.append(
                {
                    "row_start": row_start,
                    "row_stop": row_stop,
                    "seed": config.seed,
                    "test_distribution": config.test_distribution,
                    "sparse_inverse_density": config.sparse_inverse_density,
                    "generator_version": config.generator_version,
                    "symmetry": config.symmetry,
                    "warmup": config.warmup,
                    "fingerprint": fingerprint,
                    "chunk": str(chunk),
                    "cache": str(output),
                    "store_test_matrices": config.store_test_matrices,
                }
            )

    started = time.perf_counter()
    total_batches = len(tasks) + len(completed)
    print(
        f"[sampling] target_rows={effective_sample_count} batch_size={config.batch_size} "
        f"workers={min(config.workers, max(len(tasks), 1))} "
        f"new_batches={len(tasks)} resumed_batches={len(completed)}",
        flush=True,
    )
    if tasks:
        context = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(
            max_workers=min(config.workers, len(tasks)),
            mp_context=context,
            initializer=_worker_init,
            initargs=(dict(config.operator), str(workers_root / "sampling"), dict(config.environment), config.blas_threads, config.openmp_threads),
        ) as executor:
            futures = {executor.submit(_sample_batch, task): task for task in tasks}
            for future in cf.as_completed(futures):
                completed.append(future.result())
                elapsed = time.perf_counter() - started
                generated = sum(
                    item["count"] for item in completed if not item.get("resumed", False)
                )
                remaining = sum(
                    task["row_stop"] - task["row_start"]
                    for pending, task in futures.items()
                    if not pending.done()
                )
                rate = generated / elapsed if elapsed > 0.0 else 0.0
                eta = remaining / rate if rate > 0.0 else 0.0
                print(
                    f"[sampling] completed_batches={len(completed)}/{total_batches} "
                    f"generated_rows={generated} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )
    sampling_seconds = time.perf_counter() - started
    completed.sort(key=lambda item: item["row_start"])
    print("[sampling] assembling row-ordered sample arrays", flush=True)
    consolidation_started = time.perf_counter()
    cache = assemble_cache(
        output,
        completed,
        store_test_matrices=config.store_test_matrices,
        seed=config.seed,
        distribution=config.test_distribution,
        sparse_inverse_density=config.sparse_inverse_density,
        generator_version=config.generator_version,
    )
    consolidation_seconds = time.perf_counter() - consolidation_started
    print(
        f"[sampling] assembled rows={effective_sample_count} elapsed={sampling_seconds:.1f}s",
        flush=True,
    )

    validation_results: list[dict] = []
    validation_seconds = 0.0
    if config.validation != "none":
        validation_batch_size = config.validation_batch_size or config.batch_size
        selected = _selected_validation(
            effective_sample_count, validation_batch_size, config.validation
        )
        validation_workers = config.validation_workers or config.workers
        validation_tasks = [
            {
                "row_start": row_start,
                "row_stop": row_stop,
                "cache": str(output),
                "seed": config.seed,
                "test_distribution": config.test_distribution,
                "sparse_inverse_density": config.sparse_inverse_density,
                "generator_version": config.generator_version,
                "dimension": completed[0]["dimension"],
                "dtype": completed[0]["dtype"],
            }
            for row_start, row_stop in selected
        ]
        validation_started = time.perf_counter()
        print(
            f"[validation] mode={config.validation} batches={len(validation_tasks)} "
            f"workers={min(validation_workers, len(validation_tasks))}",
            flush=True,
        )
        context = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(
            max_workers=min(validation_workers, len(validation_tasks)),
            mp_context=context,
            initializer=_worker_init,
            initargs=(
                dict(config.operator),
                str(workers_root / "validation"),
                dict(config.environment),
                config.blas_threads,
                config.openmp_threads,
            ),
        ) as executor:
            validation_results = list(executor.map(_validate_batch, validation_tasks))
        validation_seconds = time.perf_counter() - validation_started
        worst = max(item["max_error"] for item in validation_results)
        print(
            f"[validation] complete worst_error={worst:.3e} "
            f"elapsed={validation_seconds:.1f}s",
            flush=True,
        )
        if worst > config.validation_tolerance:
            raise RuntimeError(
                f"sample validation failed: {worst:.3e} > {config.validation_tolerance:.3e}"
            )

    first = completed[0]
    worker_profiles = {}
    for item in completed:
        pid = str(item.get("worker_pid") or "resumed")
        profile = worker_profiles.setdefault(pid, {
            "operator_assembly_seconds": item.get("operator_assembly_seconds", 0.0),
            "worker_startup_seconds": item.get("worker_startup_seconds", 0.0),
            "blas_threads": item.get("blas_threads", config.blas_threads),
            "openmp_threads": item.get("openmp_threads", config.openmp_threads),
            "rows": 0,
            "batches": 0,
        })
        profile["rows"] += int(item.get("count", 0))
        profile["batches"] += 1
    assembly_values = [float(v["operator_assembly_seconds"]) for v in worker_profiles.values() if v["operator_assembly_seconds"]]
    startup_values = [float(v["worker_startup_seconds"]) for v in worker_profiles.values() if v["worker_startup_seconds"]]
    generated_rows = sum(int(item.get("count", 0)) for item in completed if not item.get("resumed", False))
    profile = {
        "operator_assembly_seconds": max(assembly_values, default=0.0),
        "operator_assembly_seconds_sum": sum(assembly_values),
        "worker_startup_seconds": max(startup_values, default=0.0),
        "sampling_seconds": sampling_seconds,
        "validation_seconds": validation_seconds,
        "consolidation_seconds": consolidation_seconds,
        "total_seconds": time.perf_counter() - total_started,
        "generated_rows": generated_rows,
        "rows_per_second": generated_rows / sampling_seconds if sampling_seconds > 0 else 0.0,
        "workers": min(config.workers, max(len(tasks), 1)),
        "batch_size": config.batch_size,
        "blas_threads": config.blas_threads,
        "openmp_threads": config.openmp_threads,
        "worker_profiles": worker_profiles,
    }
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "operator": dict(config.operator),
        "configuration": {
            **asdict(config),
            "output": str(output),
        },
        "requested_sample_count": config.sample_count,
        "effective_sample_count": effective_sample_count,
        "dimension": first["dimension"],
        "dtype": first["dtype"],
        "has_z": first["has_z"],
        "batch_results": completed,
        "sampling_seconds": sampling_seconds,
        "validation_seconds": validation_seconds,
        "validation_results": validation_results,
        "sampling_profile": profile,
    }
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "sample_count": effective_sample_count,
                "dimension": first["dimension"],
                "dtype": first["dtype"],
                "has_z": first["has_z"],
                "operator": dict(config.operator),
                "seed": config.seed,
                "batch_size": config.batch_size,
                "fingerprint": fingerprint,
                "test_storage": "dense" if config.store_test_matrices else "regenerate",
                "stored_families": (
                    list(FAMILIES if first["has_z"] else FAMILIES[:2])
                    if config.store_test_matrices
                    else ["y_sketch", "z_sketch"] if first["has_z"] else ["y_sketch"]
                ),
                "test_generator": {
                    "type": "rsrs_counter_based",
                    "version": config.generator_version,
                    "seed": config.seed,
                    "families": {"y_test": 0, "z_test": 1},
                    "distribution": config.test_distribution,
                    "sparse_inverse_density": config.sparse_inverse_density,
                    "complex_convention": "circular_unit_variance",
                },
                "points_file": "points.npy" if (output / "points.npy").is_file() else None,
            },
            indent=2,
        )
        + "\n"
    )
    (output / "sampling_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    if config.cleanup_workspace and workspace != output:
        shutil.rmtree(chunks, ignore_errors=True)
        shutil.rmtree(workers_root, ignore_errors=True)
    return ParallelSamplingResult(cache, report)
