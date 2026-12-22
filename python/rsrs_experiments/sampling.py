"""Process-isolated, deterministic, batched sampling and validation."""

from __future__ import annotations

import concurrent.futures as cf
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import gc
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
    normalize_test_distribution,
    read_cache_rows,
    write_cache_json,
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
    symmetry: Literal["auto", "symmetric", "hermitian", "nonsymmetric"] = "auto"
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

    level: int | None = None
    active_dofs: int | None = None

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
    if result.shape == vectors.shape:
        return result
    if vectors.ndim == 2 and vectors.shape[1] == 1 and result.shape == (vectors.shape[0],):
        return result[:, None]
    raise ValueError(f"operator returned shape {result.shape}, expected {vectors.shape}")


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
    if symmetry in {"symmetric", "hermitian"}:
        return False
    if symmetry == "nonsymmetric":
        return True
    return not (getattr(operator, "symmetric", False) or getattr(operator, "hermitian", False))


def _sample_batch(task: Mapping[str, Any]) -> dict[str, Any]:
    global _WARMED_Y, _WARMED_Z
    assert _OPERATOR is not None
    operator = _OPERATOR
    row_start, row_stop = int(task["row_start"]), int(task["row_stop"])
    dimension = int(operator.shape[0])
    if operator.shape != (dimension, dimension):
        raise ValueError(f"RSRS requires a square operator, got {operator.shape}")
    dtype = np.dtype(getattr(operator, "dtype", np.float64))
    # Read compatibility with real legacy probes does not change the choice
    # of probe distribution for newly sampled complex operators.
    normalize_test_distribution(task["test_distribution"], dtype)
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
    return result


def _validate_batch(task: Mapping[str, Any]) -> dict[str, Any]:
    assert _OPERATOR is not None
    operator = _OPERATOR
    row_start, row_stop = int(task["row_start"]), int(task["row_stop"])
    arrays = Path(task["cache"]) / "arrays"
    y_test_path = arrays / "y_test.npy"
    y_test = (
        np.asarray(read_cache_rows(y_test_path, row_start, row_stop))
        if y_test_path.is_file()
        else test_rows(
            int(task["dimension"]), row_start, row_stop, int(task["seed"]), 0,
            np.dtype(task["dtype"]),
            str(task["test_distribution"]), int(task["sparse_inverse_density"]),
            int(task["generator_version"]),
        )
    )
    y_sketch = np.asarray(read_cache_rows(arrays / "y_sketch.npy", row_start, row_stop))
    actual_y = _apply(operator, y_test.T).T
    y_row_errors = np.linalg.norm(actual_y - y_sketch, axis=1) / np.maximum(
        np.linalg.norm(y_sketch, axis=1), np.finfo(float).tiny
    )
    errors = {"y": float(y_row_errors.max())}
    z_test_path = arrays / "z_test.npy"
    z_sketch_path = arrays / "z_sketch.npy"
    if z_test_path.exists() or z_sketch_path.exists():
        z_test = (
            np.asarray(read_cache_rows(z_test_path, row_start, row_stop))
            if z_test_path.is_file()
            else test_rows(
                int(task["dimension"]), row_start, row_stop, int(task["seed"]), 1,
                np.dtype(task["dtype"]),
                str(task["test_distribution"]), int(task["sparse_inverse_density"]),
                int(task["generator_version"]),
            )
        )
        z_sketch = np.asarray(
            read_cache_rows(arrays / "z_sketch.npy", row_start, row_stop)
        )
        actual_z = _apply(_transpose(operator), z_test.T).T
        z_row_errors = np.linalg.norm(actual_z - z_sketch, axis=1) / np.maximum(
            np.linalg.norm(z_sketch, axis=1), np.finfo(float).tiny
        )
        errors["z"] = float(z_row_errors.max())
        # For independent column probes U,V, V.T @ (A @ U) equals
        # (A.T @ V).T @ U. Reapplying a miswired adjoint alone cannot
        # detect this error. The stored arrays already have probes in rows.
        left = z_test @ y_sketch.T
        right = z_sketch @ y_test.T
        scale = max(np.linalg.norm(left), np.linalg.norm(right), np.finfo(float).tiny)
        errors["transpose_pairing"] = float(np.linalg.norm(left - right) / scale)
    if not all(np.isfinite(error) for error in errors.values()):
        raise ValueError(f"nonfinite sample validation error in rows {row_start}..{row_stop}")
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
    return result


def _run_inprocess_batches(
    function: Any,
    tasks: list[Mapping[str, Any]],
    *,
    operator_spec: Mapping[str, Any],
    root: Path,
    environment: Mapping[str, str],
    blas_threads: int,
    openmp_threads: int,
    on_result=None,
) -> list[dict[str, Any]]:
    """Run one-worker jobs without duplicating the large operator in a child.

    Sampling a large FMM can already approach the host's memory limit. Spawning
    a second Python process for the operator while retaining the RSRS parent
    needlessly duplicates interpreter and library memory, so the serial case
    reuses the current process and restores its temporary execution state.
    """

    global _OPERATOR, _WORKER_DIRECTORY, _WARMED_Y, _WARMED_Z
    cwd = Path.cwd()
    old_tempdir = tempfile.tempdir
    old_globals = (_OPERATOR, _WORKER_DIRECTORY, _WARMED_Y, _WARMED_Z)
    changed_names = {
        *environment.keys(),
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "TMPDIR",
        "TMP",
        "TEMP",
        "XDG_CACHE_HOME",
        "NUMBA_CACHE_DIR",
    }
    old_environment = {name: os.environ.get(name) for name in changed_names}
    try:
        _worker_init(
            operator_spec,
            str(root),
            environment,
            blas_threads,
            openmp_threads,
        )
        results = []
        for task in tasks:
            result = function(task)
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results
    finally:
        os.chdir(cwd)
        tempfile.tempdir = old_tempdir
        for name, value in old_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        _OPERATOR, _WORKER_DIRECTORY, _WARMED_Y, _WARMED_Z = old_globals
        gc.collect()  # Some operators and their transpose views reference each other.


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


def _restore_prefix_chunk(output, manifest, chunk, start, stop, fingerprint):
    """Recreate disposable consolidation chunks from committed raw sketches.

    A separate temporary workspace may have been cleaned after the previous
    extension. That never makes its immutable raw prefix require new matvecs.
    Read one batch at a time, including for HDF5-only raw caches.
    """
    families=('y_sketch','z_sketch') if manifest['has_z'] else ('y_sketch',)
    values={}
    for name in families:
        array=output/'arrays'/(name+'.npy')
        if array.is_file():
            values[name]=read_cache_rows(array,start,stop)
        else:
            import h5py
            with h5py.File(output/'samples.h5','r') as f:
                group=f['sketches/'+name[0]]
                data=group['real'][start:stop].astype(np.dtype(manifest['dtype']),copy=False)
                if 'imag' in group:data.imag=group['imag'][start:stop]
                values[name]=data
        if values[name].shape!=(stop-start,int(manifest['dimension'])):
            raise ValueError('committed raw cache is shorter than its manifest')
    temporary=chunk.with_suffix('.tmp.npz')
    np.savez(temporary,row_start=start,row_stop=stop,fingerprint=np.asarray(fingerprint),**values)
    temporary.replace(chunk)
    return _existing_result(chunk,start,stop,fingerprint)


def _selected_validation(
    total: int, batch_size: int, mode: ValidationMode,
    fresh_ranges: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    # Validate one complete fresh batch after the sampling event has finished.
    # This keeps extensions cheap and never spends validation work rechecking
    # old immutable cache rows.
    if mode == "sampled" and fresh_ranges:
        return [fresh_ranges[-1]]
    ranges = _ranges(total, batch_size)
    if mode == "all" or len(ranges) <= 3:
        return ranges
    indices = sorted({0, len(ranges) // 2, len(ranges) - 1})
    return [ranges[index] for index in indices]


def sample_operator(config: ParallelSamplingConfig) -> ParallelSamplingResult:
    total_started = time.perf_counter()
    level_info = ""
    if config.level is not None:
        level_info = f" level={config.level} active_dofs={config.active_dofs}"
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
    previous = None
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
    prefix=min(effective_sample_count,int(previous['sample_count'])) if previous else 0
    ranges=_ranges(prefix,config.batch_size)
    ranges += [(prefix+a,prefix+b) for a,b in _ranges(effective_sample_count-prefix,config.batch_size)]
    for row_start, row_stop in ranges:
        chunk = chunks / f"batch_{row_start:09d}_{row_stop:09d}.npz"
        existing = (
            _existing_result(chunk, row_start, row_stop, fingerprint)
            if config.resume
            else None
        )
        if existing is None and row_stop<=prefix:
            existing=_restore_prefix_chunk(output,previous,chunk,row_start,row_stop,fingerprint)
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
    resumed_rows = sum(item["count"] for item in completed)
    rows_to_generate = effective_sample_count - resumed_rows
    print(
        f"\n[sampling]{level_info} target_rows={effective_sample_count} "
        f"cached_rows={resumed_rows} rows_to_generate={rows_to_generate} action={'generate' if tasks else 'reuse'}\n"
        f"  Batches   new={len(tasks)}  reused={len(completed)}  batch_size={config.batch_size}\n"
        f"  Workers   count={min(config.workers, len(tasks))}  BLAS={config.blas_threads}  "
        f"OpenMP={config.openmp_threads}  warmup={config.warmup}",
        flush=True,
    )
    if tasks:
        worker_count = min(config.workers, len(tasks))
        generated_rows = 0
        finished_batches = 0

        def report_batch(result):
            nonlocal generated_rows, finished_batches
            finished_batches += 1
            generated_rows += result["count"]
            done = resumed_rows + generated_rows
            elapsed = time.perf_counter() - started
            eta = elapsed * (effective_sample_count - done) / generated_rows
            transpose_time = (
                f"  transpose={result['z_apply_seconds']:.3f}s" if result["has_z"] else ""
            )
            print(
                f"\n[sampling]{level_info} samples={done}/{effective_sample_count} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s\n"
                f"  New batches completed={finished_batches}/{len(tasks)}  "
                f"rows=[{result['row_start']},{result['row_stop']})  pid={result['worker_pid']}\n"
                f"  Operator  forward={result['y_apply_seconds']:.3f}s{transpose_time}  "
                f"batch_elapsed={result['elapsed_seconds']:.3f}s", flush=True,
            )

        if worker_count == 1:
            print(f"[sampling]{level_info} constructing sampling operator", flush=True)
            inprocess_results = _run_inprocess_batches(
                _sample_batch,
                tasks,
                on_result=report_batch,
                operator_spec=dict(config.operator),
                root=workers_root / "sampling",
                environment=dict(config.environment),
                blas_threads=config.blas_threads,
                openmp_threads=config.openmp_threads,
            )
            completed.extend(inprocess_results)
        else:
            context = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=context,
                initializer=_worker_init,
                initargs=(dict(config.operator), str(workers_root / "sampling"), dict(config.environment), config.blas_threads, config.openmp_threads),
            ) as executor:
                futures = {executor.submit(_sample_batch, task): task for task in tasks}
                for future in cf.as_completed(futures):
                    result = future.result()
                    completed.append(result)
                    report_batch(result)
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
        f"[sampling]{level_info} assembled rows={effective_sample_count} elapsed={sampling_seconds:.1f}s",
        flush=True,
    )

    validation_results: list[dict] = []
    validation_seconds = 0.0
    if config.validation != "none":
        validation_batch_size = config.validation_batch_size or config.batch_size
        # A checkpoint resume often revisits a cache whose complete sample
        # set was already verified. Reuse that result only when no new chunk
        # was generated and the sample/validation settings match exactly.
        cached_validation = None
        previous_report_path = output / "sampling_report.json"
        if not tasks and previous_report_path.is_file():
            try:
                previous_report = json.loads(previous_report_path.read_text())
                previous_configuration = previous_report.get("configuration", {})
                matching = (
                    previous_report.get("status") == "complete"
                    and int(previous_report.get("effective_sample_count", -1))
                    == effective_sample_count
                    and previous_report.get("operator") == dict(config.operator)
                    and previous_configuration.get("seed") == config.seed
                    and previous_configuration.get("test_distribution")
                    == config.test_distribution
                    and previous_configuration.get("sparse_inverse_density")
                    == config.sparse_inverse_density
                    and previous_configuration.get("generator_version")
                    == config.generator_version
                    and previous_configuration.get("symmetry") == config.symmetry
                    and previous_configuration.get("validation") == config.validation
                    and previous_configuration.get("validation_batch_size")
                    == validation_batch_size
                    and previous_configuration.get("validation_tolerance")
                    == config.validation_tolerance
                )
                results = previous_report.get("validation_results", [])
                worst_error = max(
                    (float(item.get("max_error", float("inf"))) for item in results),
                    default=float("inf"),
                )
                has_pairing = all(
                    "z" not in item["errors"] or "transpose_pairing" in item["errors"]
                    for item in results
                )
                if matching and results and has_pairing and worst_error <= config.validation_tolerance:
                    cached_validation = results
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                cached_validation = None

        if cached_validation is not None:
            validation_results = cached_validation
            print(
                f"[validation]{level_info} reused verified cache rows={effective_sample_count} "
                f"batches={len(validation_results)}",
                flush=True,
            )
        else:
            validation_started = time.perf_counter()
            selected = _selected_validation(
                effective_sample_count, validation_batch_size, config.validation,
                [(item["row_start"], item["row_stop"]) for item in completed
                 if not item.get("resumed", False)],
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
                f"[validation]{level_info} mode={config.validation} batches={len(validation_tasks)} "
                f"workers={min(validation_workers, len(validation_tasks))}",
                flush=True,
            )
            if validation_tasks:
                validation_worker_count = min(validation_workers, len(validation_tasks))
                if validation_worker_count == 1:
                    validation_results = _run_inprocess_batches(
                        _validate_batch, validation_tasks,
                        operator_spec=dict(config.operator),
                        root=workers_root / "validation",
                        environment=dict(config.environment),
                        blas_threads=config.blas_threads,
                        openmp_threads=config.openmp_threads,
                    )
                else:
                    context = mp.get_context("spawn")
                    with cf.ProcessPoolExecutor(
                        max_workers=validation_worker_count,
                        mp_context=context,
                        initializer=_worker_init,
                        initargs=(dict(config.operator), str(workers_root / "validation"),
                                  dict(config.environment), config.blas_threads,
                                  config.openmp_threads),
                    ) as executor:
                        validation_results = list(executor.map(_validate_batch, validation_tasks))
                validation_seconds = time.perf_counter() - validation_started
                worst = max((item["max_error"] for item in validation_results), default=0.0)
                print(
                    f"[validation]{level_info} complete checked_batches={len(validation_results)} "
                    f"worst_error={worst:.3e} tolerance={config.validation_tolerance:.3e} "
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
    write_cache_json(output / "manifest.json", {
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
    })
    write_cache_json(output / "sampling_report.json", report)
    if config.cleanup_workspace and workspace != output:
        shutil.rmtree(chunks, ignore_errors=True)
        shutil.rmtree(workers_root, ignore_errors=True)
    return ParallelSamplingResult(cache, report)
