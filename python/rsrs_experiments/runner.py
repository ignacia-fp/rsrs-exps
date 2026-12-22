"""Run sample-fed RSRS and extract Python-owned numerical diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, eigsh, gmres
from threadpoolctl import threadpool_limits

from .cache import SampleCache, export_hdf5_cache
from .catalog import default_catalog_path, update_catalog
from .sampling import ParallelSamplingConfig, sample_operator
from .timing import build_timing_report, gmres_solve_comparison
from .ram_timing import build_ram_break_even, validate_ram_costs


@contextmanager
def _native_runtime_logging(enabled: bool):
    """Enable concise native per-batch/per-level logging for one factorization."""
    key = "RSRS_RUNTIME_LOG"
    previous = os.environ.get(key)
    if enabled:
        os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@contextmanager
def _native_checkpointing(path: str | os.PathLike[str] | None, case: str | None,
                          *, profile_memory: bool = False):
    """Pass optional level-boundary checkpoint settings to native RSRS."""

    # The public Python option is a directory.  Native RSRS receives the
    # manifest file itself; keeping this translation here lets the runner
    # place the factor snapshot and per-level files alongside it.
    native_path = None
    if path is not None:
        candidate = Path(path).expanduser()
        native_path = candidate if candidate.suffix == ".json" else candidate / "checkpoint.json"

    keys = {
        "RSRS_CHECKPOINT_PATH": None if native_path is None else str(native_path),
        "RSRS_CHECKPOINT_CASE": case,
        # Final-only snapshots can retain RSS measurements without writing
        # per-level factor files or mutable workspace checkpoints.
        "RSRS_PROFILE_MEMORY": "1" if path is not None or profile_memory else None,
    }
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key, value in keys.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _checkpoint_artifacts(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    """Read the latest native checkpoint and its per-level factor files."""

    if path is None:
        return {}
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.exists():
        return {}
    try:
        checkpoint = json.loads(checkpoint_path.read_text())
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {"checkpoint_path": str(checkpoint_path), "readable": False}
    prefix = checkpoint_path.with_suffix("").name
    level_snapshots = sorted(
        str(candidate)
        for candidate in checkpoint_path.parent.glob(f"{prefix}.level*.factor.json")
    )
    return {
        "checkpoint_directory": str(checkpoint_path.parent),
        "checkpoint_path": str(checkpoint_path),
        "readable": True,
        "completed_level": checkpoint.get("completed_level"),
        "next_level": checkpoint.get("next_level"),
        "factor_snapshot": checkpoint.get("factor_snapshot"),
        "workspace_generation": checkpoint.get("workspace_generation"),
        "level_factor_snapshots": level_snapshots,
    }


def _parse_sample_request(message: str, *, available: int, selected: int) -> dict[str, Any]:
    """Normalize native insufficient-sample messages for resumable runs."""

    request: dict[str, Any] = {
        "message": message,
        "available": int(available),
        "selected": int(selected),
    }
    context = re.search(r"level=(\d+) active_dofs=(\d+)", message)
    if context:
        request.update(level=int(context[1]), active_dofs=int(context[2]))
    patterns = (
        (r"need\s+(\d+)\s+additional\s+Y\s+rows.*?(\d+)\s+additional\s+Z\s+rows", "additional_y", "additional_z"),
        (r"needs\s+(\d+)\s+rows.*?has\s+(\d+)", "requested", "available_native"),
        (r"requires\s+(\d+)\s+sample\s+rows.*?has\s+(\d+)", "requested", "available_native"),
    )
    for pattern, first, second in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE | re.DOTALL)
        if match:
            request[first] = int(match.group(1))
            request[second] = int(match.group(2))
            if first == "requested":
                request["additional_rows"] = max(0, request["requested"] - selected)
            else:
                request["additional_rows"] = max(request["additional_y"], request["additional_z"])
            break
    return request


@dataclass(frozen=True)
class RsrsRunResult:
    factors: Any
    report: dict[str, Any]


class OperatorCache:
    """Reuse immutable physical operators across parameter sweeps in one process."""

    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self._assembly_seconds: dict[str, float] = {}

    @staticmethod
    def _key(spec: Mapping[str, Any]) -> str:
        return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)

    def get(self, spec: Mapping[str, Any], factory: Any) -> Any:
        value, _, _ = self.get_timed(spec, factory)
        return value

    def get_timed(self, spec: Mapping[str, Any], factory: Any) -> tuple[Any, float, bool]:
        key = self._key(spec)
        if key not in self._values:
            started = time.perf_counter()
            self._values[key] = factory(dict(spec))
            elapsed = time.perf_counter() - started
            self._assembly_seconds[key] = elapsed
            print(f"[experiment] constructed operator cache_key={key}", flush=True)
            return self._values[key], elapsed, True
        else:
            print(f"[experiment] reusing operator cache_key={key}", flush=True)
            return self._values[key], 0.0, False

    def release(self) -> None:
        self._values.clear()
        gc.collect()

    def assembly_seconds(self, spec: Mapping[str, Any]) -> float:
        return self._assembly_seconds.get(self._key(spec), 0.0)


class _OptionsView:
    """Attribute view retained for the Python diagnostics' legacy accesses."""

    def __init__(self, value: Mapping[str, Any]):
        self._value = dict(value)
        for key, item in self._value.items():
            setattr(self, key, _OptionsView(item) if isinstance(item, Mapping) else item)

    def to_mapping(self) -> dict[str, Any]:
        return self._value


def _native_rsrs_configuration(raw: Mapping[str, Any]) -> tuple[dict[str, Any], _OptionsView]:
    """Translate the long-lived experiment JSON into native RSRS JSON.

    The experiment format intentionally remains stable for old case files.  The
    native crate has a typed, nested configuration; this adapter is the only
    compatibility boundary and is also used by the bundle runner below.
    """
    value = dict(raw)
    if "tree" in value and "rank" in value and "null_space" in value:
        native = value
    else:
        symmetry = {"NoSymm": "general", "Symmetric": "symmetric", "Hermitian": "hermitian"}
        old_symmetry = value.get("symmetry", "NoSymm")
        if isinstance(old_symmetry, int):
            old_symmetry = ("NoSymm", "Symmetric", "Hermitian")[old_symmetry]
        rank = value.get("tol_id", 1.0e-6)
        requested_rank = value.get("rank_selection")
        if isinstance(requested_rank, Mapping):
            # Native callers may provide the serde-shaped rank section
            # directly.  This keeps the Python case format from losing new
            # native rank policies as the Rust API evolves.
            rank_selection = dict(requested_rank)
        else:
            rank_name = str(requested_rank or "").replace("-", "_").lower()
            if rank_name in {"fixed", "fixed_rank"}:
                rank_selection = {"type": "fixed", "rank": int(rank)}
            elif rank_name in {"frobenius", "frobenius_tolerance", "frobenius_tolerance_rank"}:
                rank_selection = {"type": "frobenius_tolerance", "tolerance": float(rank)}
            elif rank_name in {"tolerance_with_minimum_rank", "minimum_rank"}:
                minimum = value.get("minimum_rank", value.get("min_rank"))
                if minimum is None:
                    raise ValueError("minimum_rank is required for tolerance_with_minimum_rank")
                rank_selection = {"type": "tolerance_with_minimum_rank", "tolerance": float(rank), "minimum_rank": int(minimum)}
            elif rank_name in {"tolerance_with_maximum_rank", "maximum_rank"}:
                maximum = value.get("maximum_rank")
                if maximum is None:
                    raise ValueError("maximum_rank is required for tolerance_with_maximum_rank")
                rank_selection = {"type": "tolerance_with_maximum_rank", "tolerance": float(rank), "maximum_rank": int(maximum)}
            else:
                rank_selection = {"type": "fixed", "rank": int(rank)} if isinstance(rank, int) and not isinstance(rank, bool) else {"type": "tolerance", "tolerance": float(rank)}
        parent = {"Min": "minimum", "Max": "maximum", "Avg": "average", "Mid": "midpoint", "DoubleMin": "double_minimum", "Tol": "tolerance"}.get(str(value.get("rank_picking", "Min")), "minimum")
        qr = str(value.get("qr_method", "RRQR")).lower()
        def solver(name: Any) -> str:
            return {"lulsq": "lu", "lulsq": "lu", "lulstsq": "lu", "lu": "lu", "svd": "svd", "cholesky": "cholesky"}.get(str(name).replace("_", "").lower(), "lu")
        def pivot(name: Any) -> str:
            return {"lu": "lu", "luhybrid": "lu_hybrid", "directinverse": "direct_inverse"}.get(str(name).replace("_", "").lower(), "lu_hybrid")
        sampling_mode = value.get("fixed_rank_sampling_mode", "PerLevel")
        if isinstance(sampling_mode, int):
            sampling_mode = ("PerLevel", "Constant")[sampling_mode]
        sampling_mode = {"perlevel": "per_level", "constant": "constant"}.get(str(sampling_mode).replace("_", "").lower(), "per_level")
        # ``compile_case`` stores the public RSRS settings in a normalized
        # nested ``tree`` mapping.  Keep accepting the historical flat form,
        # but do not silently fall back to depth=16/leaf=None when the nested
        # form is present.
        tree_value = value.get("tree", {})
        if not isinstance(tree_value, Mapping):
            tree_value = {}
        maximum_depth = int(
            value.get(
                "max_tree_depth",
                tree_value.get("max_tree_depth", tree_value.get("maximum_depth", 16)),
            )
        )
        leaf_size = value.get("leaf_size", tree_value.get("leaf_size"))
        minimum_level = int(
            value.get("min_level", tree_value.get("min_level", tree_value.get("minimum_level", 1)))
        )
        thread_value = value.get("threads", {})
        if not isinstance(thread_value, Mapping):
            thread_value = {}
        factorization_threads = int(
            value.get("factorization_threads", thread_value.get("factorization_threads", 1))
        )
        batch_value = value.get("batching_strategy")
        if batch_value is None:
            batch = {"Joint": "conservative_disjoint_near_fields", "Split": "serial"}.get(str(value.get("fact_type", "Joint")), "conservative_disjoint_near_fields")
        elif isinstance(batch_value, int):
            batch = ("historical_active_near_fields", "target_near_fields", "conservative_disjoint_near_fields", "serial")[batch_value]
        else:
            batch = str(batch_value).replace("-", "_").lower()
            batch = {
                "historicalactivenearfields": "historical_active_near_fields",
                "targetnearfields": "target_near_fields",
                "conservativedisjointnearfields": "conservative_disjoint_near_fields",
            }.get(batch.replace("_", ""), batch)
        null = str(value.get("null_method", "Projection")).lower()
        checkpoint = value.get("checkpoint") or "full_level"
        if isinstance(checkpoint, str):
            checkpoint = {"type": checkpoint}
        native = {
            "tree": {"maximum_depth": maximum_depth, "leaf_size": leaf_size, "minimum_level": minimum_level},
            "sampling": {
                "minimum_rows": int(value.get("min_num_samples", 0)),
                "oversampling": value.get("oversampling", 8),
                "diagonal_oversampling": int(value.get("oversampling_diag_blocks", 16)),
                "fixed_rank_mode": str(sampling_mode).lower(),
                "fail_if_insufficient": bool(value.get("fail_if_insufficient", True)),
                "validate_before_factorization": True,
                "rows": value.get("sample_rows"),
                "workspace_memory_bytes": int(value.get("workspace_memory_bytes") or 4_294_967_296),
                "workspace_block_columns": int(value.get("workspace_block_columns") or 256),
                "adaptive_workspace": value.get("adaptive_workspace"),
                "snapshot_tile_columns": value.get("snapshot_tile_columns", tree_value.get("snapshot_tile_columns")),
                "maximum_batch_workspace_bytes": value.get("maximum_batch_workspace_bytes", tree_value.get("maximum_batch_workspace_bytes")),
                "maximum_batch_workspace_gib": value.get("maximum_batch_workspace_gib", tree_value.get("maximum_batch_workspace_gib")),
                "maximum_batch_workspace_fraction": value.get("maximum_batch_workspace_fraction", tree_value.get("maximum_batch_workspace_fraction")),
                "tile_scheduling_policy": value.get("tile_scheduling_policy", tree_value.get("tile_scheduling_policy", "parallelism_first")),
                "reuse_worker_workspaces": bool(value.get("reuse_worker_workspaces", True)),
                "ram_workspace_policy": str(value.get("ram_workspace_policy", "compact")),
            },
            "threads": {"rayon_threads": factorization_threads, "blas_threads": 1, "rayon_threads_by_level": value.get("rayon_threads_by_level", thread_value.get("rayon_threads_by_level"))},
            "rank": rank_selection,
            "parent_rank_policy": parent,
            "id_algorithm": "srrqr" if qr == "srrqr" else "rrqr",
            "srrqr_coefficient_bound": float(value.get("srrqr_coefficient_bound", 2.0)),
            "symmetry": symmetry.get(str(old_symmetry), "general"),
            "batching_strategy": batch,
            "null_space": {"algorithm": {"projection": "projection", "qr": "qr", "svd": "svd"}.get(null, "projection"), "tolerance": float(value.get("tol_null", 1.0e-16)), "projection_solver": solver(value.get("near_block_extraction_method", "LuLstSq")), "regularization": {"mode": "historical", "relative": float(value.get("tol_null", 1.0e-16)), "absolute_floor": 0.0}},
            "near_extraction": {"solver": solver(value.get("near_block_extraction_method", "LuLstSq")), "regularization": {"mode": "historical", "relative": float(value.get("tol_ext_near", 1.0e-16)), "absolute_floor": 0.0}},
            "diagonal_extraction": {"solver": solver(value.get("diag_block_extraction_method", "LuLstSq")), "regularization": {"mode": "historical", "relative": float(value.get("tol_diag_ext", 1.0e-16)), "absolute_floor": 0.0}},
            "near_pivot": {"method": pivot(value.get("near_pivot_method", value.get("lu_pivot_method", "LuHybrid"))), "shift": float(value.get("near_pivot_shift", value.get("lu_pivot_shift", 0.0)))},
            "diagonal_pivot": {"method": pivot(value.get("diagonal_pivot_method", value.get("diag_pivot_method", "LuHybrid"))), "shift": float(value.get("diagonal_pivot_shift", value.get("diag_pivot_shift", 0.0)))},
            # These are native configuration sections.  Keeping them as
            # mappings lets callers use disk-backed/hybrid factors,
            # asynchronous HDF5 I/O, and delta checkpoints without adding a
            # second Python-only option vocabulary.
            "io": dict(value.get("io", {})),
            "checkpoint": checkpoint,
            "factor_storage": dict(value.get("factor_storage", {})),
            # Python-only planner metadata; stripped before constructing the
            # low-level native session and retained in the run report.
            "planner_backend": str(value.get("planner_backend", "bempp")),
        }
    legacy = dict(value)
    threads = dict(native.get("threads", {}))
    threads.setdefault("factorization_threads", threads.get("rayon_threads", 1))
    threads.setdefault("apply_threads", threads.get("rayon_threads", 1))
    legacy["threads"] = threads
    return native, _OptionsView(legacy)


def _historical_time_stats(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the historical ``time_stats`` schema from a native RSRS report.

    New native bindings expose the complete ``Stats`` object. Older reduced
    reports are still backfilled with every quantity that was retained, most
    importantly the maximum number of active (actually used) sample rows.
    """

    rsrs = dict(report.get("rsrs", {}))
    if not rsrs:
        return None
    stats = dict(rsrs.get("statistics", {}))
    limiting = dict(stats.get("limiting_factors", {}))
    limiting_level = dict(limiting.get("limiting_level", {}))
    active = int(rsrs.get("max_active_samples_used", rsrs.get("active_samples", 0)))
    loaded = int(report.get("sample_count", 0))
    timings = dict(report.get("timings_seconds", {}))
    estimates = dict(report.get("diagnostic_cost_estimate", {}))

    payload: dict[str, Any] = {
        "tot_num_samples": active,
        "max_active_samples_used": active,
        "loaded_sample_count": loaded,
        "unused_loaded_sample_count": max(loaded - active, 0),
        "min_samples": limiting.get("min_samples"),
        "max_level": limiting.get("max_level"),
        "limiting_level": limiting_level.get("level"),
        "leaf_count": limiting.get("leaf_count"),
        "dim": int(report.get("dimension", rsrs.get("dimension", 0))),
        "max_boxes": limiting_level.get("num_boxes"),
        "max_points": limiting_level.get("active_points"),
        "elapsed_time_at_limiting": limiting_level.get("elapsed_time"),
        "total_elapsed_time": stats.get("total_elapsed_time"),
        "total_elapsed_time_wo_sampling": stats.get("total_elapsed_time_wo_sampling"),
        "factorization_wall_time_seconds": timings.get("factorization"),
        "sample_handoff_time_seconds": timings.get("sample_handoff"),
        "sample_cleanup_time_seconds": timings.get("sample_cleanup"),
        "factorization_only_time_seconds": timings.get("factorization_only"),
        "sample_loading_time": stats.get("sample_loading_time"),
        "sampling_extraction_time": stats.get("sampling_extraction_time"),
        "extraction_time": stats.get("extraction_time", rsrs.get("extraction_time_ms")),
        "sampling_time": stats.get("sampling_time"),
        "id_times": stats.get("id_times", rsrs.get("id_times_ms")),
        "tot_id_time": stats.get("tot_id_time"),
        "tot_lu_time": stats.get("tot_lu_time"),
        "lu_times": stats.get("lu_times", rsrs.get("lu_times_ms")),
        "update_times": stats.get("update_times", rsrs.get("update_times_ms")),
        "index_calculation": stats.get("index_calculation", rsrs.get("index_calculation_ms")),
        "sorting_near_field": stats.get("sorting_near_field", rsrs.get("sorting_near_field_ms")),
        "residual_calculation": stats.get("residual_calculation", rsrs.get("residual_calculation_ms")),
        "level_effort": stats.get("level_effort", rsrs.get("level_effort")),
        "mv_avg_time": stats.get("mv_avg_time"),
        "matvec_benchmark_samples": 1 if estimates else None,
        "structured_operator_mv_avg_time_ns": (
            int(float(estimates["target_forward_matvec_seconds"]) * 1.0e9)
            if "target_forward_matvec_seconds" in estimates else None
        ),
        "rsrs_operator_mv_avg_time_ns": (
            int(float(estimates["rsrs_apply_seconds"]) * 1.0e9)
            if "rsrs_apply_seconds" in estimates else None
        ),
        "run_start_rss_bytes": stats.get("run_start_rss_bytes"),
        "max_sample_buffer_bytes": stats.get("max_sample_buffer_bytes", rsrs.get("max_sample_buffer_bytes")),
        "max_factor_bytes": stats.get("max_factor_bytes", rsrs.get("max_factor_bytes")),
        "max_accounted_factorization_bytes": stats.get(
            "max_accounted_factorization_bytes", rsrs.get("max_accounted_factorization_bytes")
        ),
        "max_estimated_temporary_runtime_bytes": stats.get("max_estimated_temporary_runtime_bytes"),
        "memory_snapshots": stats.get("memory_snapshots"),
    }
    tracked = [payload.get("tot_id_time"), payload.get("tot_lu_time"), payload.get("extraction_time")]
    total = payload.get("total_elapsed_time_wo_sampling")
    payload["untracked_rsrs_time"] = (
        max(int(total) - sum(int(value) for value in tracked if value is not None), 0)
        if total is not None else None
    )
    payload["report_completeness"] = "complete" if stats else "legacy_binding_partial"
    if not stats and rsrs.get("levels"):
        # Native reports use seconds; historical JSON uses milliseconds.
        # Preserve wall timers and summed worker timers as separate quantities.
        levels = list(rsrs["levels"])
        batches = list(rsrs.get("batches", []))
        dimension = payload["dim"]
        payload["max_level"] = max(level["level"] for level in levels)
        payload["level_effort"] = [{
            "level": level["level"],
            "time": round(float(level["elapsed_seconds"]) * 1000),
            "num_boxes": level["boxes"], "num_batches": level["batches"],
            "effective_dofs": level["active_dofs_before"] - level["active_dofs_after"],
            "residual_len": dimension - level["active_dofs_after"],
            "sketch_len": None,  # Legacy's local sketch-index count is not retained.
            "active_dofs_before": level["active_dofs_before"],
            "active_dofs_after": level["active_dofs_after"],
            "sample_rows": level["maximum_sample_rows_used"],
        } for level in levels]
        def worker_sum(level, key):
            values = [float(batch[key]) for batch in batches
                      if batch["level"] == level and key in batch]
            return round(sum(values) * 1000) if values else None
        payload["id_times"] = [{
            "id": worker_sum(level["level"], "id_worker_seconds"),
            "nullification": worker_sum(level["level"], "nullification_worker_seconds"),
        } for level in levels]
        payload["update_times"] = [{
            "id": worker_sum(level["level"], "id_update_seconds"),
            "lu": worker_sum(level["level"], "lu_update_seconds"),
        } for level in levels]
        payload["native_loading_time_seconds"] = rsrs.get("loading_seconds")
        if "total_seconds" in rsrs:
            payload["total_elapsed_time_wo_sampling"] = round(float(rsrs["total_seconds"]) * 1000)
            payload["sample_loading_time"] = round(float(rsrs.get("loading_seconds", 0.0)) * 1000)
            payload["total_elapsed_time"] = payload["total_elapsed_time_wo_sampling"] + payload["sample_loading_time"]
        payload["total_time_scope"] = "native_call_only_excludes_python_cache_read_and_test_generation"
        payload["max_sample_buffer_bytes"] = rsrs.get("sample_buffer_bytes")
        payload["max_factor_bytes"] = rsrs.get("factor_memory", {}).get("total_bytes")
        payload["sample_cache_read_time_seconds"] = timings.get("sample_cache_read")
        payload["native_total_time_seconds"] = rsrs.get("total_seconds")
        payload["numerical_factorization_time_seconds"] = rsrs.get("factorization_seconds")
        for name in ("workspace_read", "workspace_write", "workspace_compaction", "checkpoint"):
            payload[name + "_time_seconds"] = rsrs.get(name + "_seconds")
        payload["final_factor_save_time_seconds"] = timings.get("factor_snapshot_write")
        payload["native_call_time_seconds"] = timings.get("native_factorization_call")
        payload["planning_time_seconds"] = timings.get("planning")
        payload["level_time_scope"] = "wall_seconds_including_workspace_work_before_level_checkpoint"
        payload["ram_workspace_policy"] = rsrs.get("ram_workspace_policy")
        for key in ("ram_compaction_seconds", "row_activation_seconds", "row_replay_seconds",
                    "numerical_seconds_excluding_memory_management"):
            payload[key] = rsrs.get(key)
        payload["native_levels"] = levels
        payload["worker_time_scope"] = "summed_worker_times_not_wall_time"
        payload["report_completeness"] = "native_level_compatibility"
    return payload


def _print_rsrs_runtime_statistics(report: Mapping[str, Any]) -> None:
    """Print the native level/batch statistics while a case is running."""

    rsrs = dict(report.get("rsrs", {}))
    statistics = dict(rsrs.get("statistics", {}))
    print(
        "[rsrs][runtime] "
        f"samples_used={rsrs.get('max_active_samples_used', rsrs.get('active_samples', 0))} "
        f"final_active_dofs={rsrs.get('final_active_dofs', 'unknown')} "
        f"factorization_seconds={report.get('timings_seconds', {}).get('factorization', 0.0):.3f}",
        flush=True,
    )
    levels = statistics.get("levels", rsrs.get("levels", []))
    for level in levels if isinstance(levels, list) else []:
        print(
            "[rsrs][level] "
            f"level={level.get('level', '?')} boxes={level.get('boxes', '?')} "
            f"batches={level.get('batches', '?')} "
            f"active_before={level.get('active_dofs_before', '?')} "
            f"active_after={level.get('active_dofs_after', '?')} "
            f"samples={level.get('maximum_sample_rows_used', '?')} "
            f"seconds={level.get('elapsed_seconds', 0.0):.3f} "
            f"factor_bytes={level.get('retained_factor_bytes', 0)}",
            flush=True,
        )
    if statistics:
        print(
            "[rsrs][totals] "
            f"id_seconds={statistics.get('tot_id_time', 'unknown')} "
            f"lu_seconds={statistics.get('tot_lu_time', 'unknown')} "
            f"sampling_seconds={statistics.get('sampling_time', 'unknown')} "
            f"extraction_seconds={statistics.get('extraction_time', 'unknown')}",
            flush=True,
        )


def _process_environment_for_rsrs(
    environment: Mapping[str, Any], execution: Mapping[str, Any]
) -> dict[str, str]:
    """Return safe process defaults for Rayon-owned RSRS work.

    Sampling workers receive the unmodified user environment.  The target
    operator is raised separately on Python's main thread.
    """
    process_environment = {
        str(key): str(value) for key, value in dict(environment).items()
    }
    process_environment["OMP_NUM_THREADS"] = str(
        int(dict(execution).get("factorization_openmp_threads", 1))
    )
    snapshot_format = str(dict(execution).get('factor_snapshot_format', 'json'))
    if snapshot_format not in {'json', 'segments'}:
        raise ValueError('execution.factor_snapshot_format must be json or segments')
    process_environment['RSRS_CHECKPOINT_FORMAT'] = snapshot_format
    commit_policy = str(dict(execution).get('apply_commit_policy', 'serial'))
    if commit_policy not in {'serial', 'auto', 'planned'}:
        raise ValueError('execution.apply_commit_policy must be serial, auto or planned')
    process_environment['RSRS_EXPERIMENT_APPLY_COMMIT'] = commit_policy
    return process_environment


class _SingleBlasRsrsFactors:
    """Keep nested native pools serial inside Rayon-parallel RSRS applies."""

    def __init__(
        self,
        factors: Any,
        *,
        dimension: int,
        dtype: np.dtype,
        blas_threads: int = 1,
        openmp_threads: int = 1,
    ):
        self._factors = factors
        self.dimension = int(dimension)
        self.dtype = np.dtype(dtype)
        self.report = json.loads(factors.report_json)
        self._blas_threads = int(blas_threads)
        self._openmp_threads = int(openmp_threads)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._factors, name)

    def apply(self, values, **options):
        transpose = bool(options.get("transpose", False))
        conjugate = bool(options.get("conjugate", False))
        explicit_adjoint = bool(options.get("adjoint", False))
        # Older runner code used transpose+conjugate for an adjoint. The
        # modular native binding has distinct transpose and adjoint flags.
        if conjugate or explicit_adjoint:
            transpose = False
        array = np.asarray(values)
        native_options = {
            "transpose": transpose,
            "adjoint": explicit_adjoint or conjugate,
            "inverse": bool(options.get("inverse", False)),
        }
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            with threadpool_limits(limits=self._openmp_threads, user_api="openmp"):
                # The native binding deliberately exposes a matrix interface,
                # while scipy-style LinearOperator callers use one-dimensional
                # vectors for matvec.  Route those vectors through the binding's
                # shape-safe matvec adapter instead of passing a 1-D array to
                # PyArray<T, 2>.
                if array.ndim == 1:
                    return self._factors.matvec(array, **native_options)
                return self._factors.matmat(array, **native_options)

    def matvec(self, values, **options):
        return self.apply(values, **options)

    def matmat(self, values, **options):
        return self.apply(values, **options)

    def inverse_matvec(self, values):
        return self.apply(values, inverse=True)

    def inverse_matmat(self, values):
        return self.apply(values, inverse=True)

    def transpose_matvec(self, values):
        return self.apply(values, transpose=True)

    def transpose_matmat(self, values):
        return self.apply(values, transpose=True)

    def inverse_transpose_matvec(self, values):
        return self.apply(values, transpose=True, inverse=True)

    def inverse_transpose_matmat(self, values):
        return self.apply(values, transpose=True, inverse=True)

    def adjoint_matvec(self, values, *, inverse=False):
        return self.apply(values, conjugate=True, inverse=inverse)

    def adjoint_matmat(self, values, *, inverse=False):
        return self.apply(values, conjugate=True, inverse=inverse)

    def aslinearoperator(self, *, inverse: bool = False) -> LinearOperator:
        dimension = int(self.dimension)
        dtype = np.dtype(self.dtype)
        return LinearOperator(
            (dimension, dimension),
            dtype=dtype,
            matvec=lambda values: self.apply(values, inverse=inverse),
            matmat=lambda values: self.apply(values, inverse=inverse),
            rmatvec=lambda values: self.apply(
                values, conjugate=True, inverse=inverse
            ),
            rmatmat=lambda values: self.apply(
                values, conjugate=True, inverse=inverse
            ),
        )


def _rank_report(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build the compact, legacy-style rank/box report.

    The native factorization report keeps the complete cycle and batch
    diagnostics.  This view is deliberately easier to inspect: one entry per
    processed box, grouped by level, with the local box sizes, computed rank,
    eliminated DOFs, and the level aggregates that were printed by the legacy
    driver.  ``skeleton_size`` is the local RSRS rank and ``redundant_size``
    is the number eliminated by that box.
    """

    rsrs = report.get("rsrs")
    if not isinstance(rsrs, Mapping):
        return None
    statistics = rsrs.get("statistics", {})
    if not isinstance(statistics, Mapping):
        statistics = {}
    # Native reports put these under ``statistics``; older bindings exposed
    # them directly on the RSRS object.  Accept both layouts.
    cycles = rsrs.get("cycles", statistics.get("cycles", []))
    levels = rsrs.get("levels", statistics.get("levels", []))
    if not isinstance(cycles, list) or not isinstance(levels, list):
        return None

    def stats(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"min": 0, "max": 0, "mean": 0.0, "stddev": 0.0, "total": 0}
        mean = sum(values) / len(values)
        return {
            "min": min(values),
            "max": max(values),
            "mean": mean,
            "stddev": (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5,
            "total": sum(values),
        }

    boxes_by_level: dict[int, list[dict[str, Any]]] = {}
    for ordinal, raw in enumerate(cycles):
        if not isinstance(raw, Mapping):
            continue
        level = int(raw.get("level", 0))
        box = {
            "ordinal": ordinal,
            "batch": int(raw.get("batch", 0)),
            "target_size": int(raw.get("target_size", 0)),
            "near_size": int(raw.get("near_size", 0)),
            "rank": int(raw.get("skeleton_size", 0)),
            "skeleton_size": int(raw.get("skeleton_size", 0)),
            "redundant_size": int(raw.get("redundant_size", 0)),
            "elapsed_seconds": float(raw.get("elapsed_seconds", 0.0)),
        }
        boxes_by_level.setdefault(level, []).append(box)

    level_rows: list[dict[str, Any]] = []
    for raw in levels:
        if not isinstance(raw, Mapping):
            continue
        level = int(raw.get("level", 0))
        boxes = boxes_by_level.get(level, [])
        box_count = int(
            raw.get(
                "boxes",
                raw.get("num_boxes", raw.get("box_count", len(boxes))),
            )
        )
        level_rows.append(
            {
                "level": level,
                "boxes": box_count,
                "batches": int(raw.get("batches", 0)),
                "active_dofs_before": int(raw.get("active_dofs_before", 0)),
                "active_dofs_after": int(raw.get("active_dofs_after", 0)),
                "elapsed_seconds": float(raw.get("elapsed_seconds", 0.0)),
                "maximum_sample_rows_used": int(raw.get("maximum_sample_rows_used", 0)),
                "ranks": {
                    "minimum": int(raw.get("minimum_rank", 0)),
                    "maximum": int(raw.get("maximum_rank", 0)),
                    "mean": float(raw.get("mean_rank", 0.0)),
                    "stddev": float(stats([int(box["rank"]) for box in boxes])["stddev"]),
                },
                "box_sizes": {
                    "target": stats([int(box["target_size"]) for box in boxes]),
                    "near": stats([int(box["near_size"]) for box in boxes]),
                    "skeleton": stats([int(box["skeleton_size"]) for box in boxes]),
                    "redundant": stats([int(box["redundant_size"]) for box in boxes]),
                },
                "boxes_detail": boxes,
            }
        )
    level_rows.sort(key=lambda row: row["level"])
    return {
        "schema_version": 1,
        "dimension": int(rsrs.get("dimension", report.get("dimension", 0))),
        "sample_rows": {
            "available": int(rsrs.get("available_sample_rows", report.get("available_sample_count", 0))),
            "loaded": int(rsrs.get("used_sample_rows", report.get("sample_count", 0))),
            "maximum_used": int(rsrs.get("maximum_sample_rows_used", 0)),
            "required": int(rsrs.get("required_sample_rows", 0)),
        },
        "timing_seconds": {
            "loading": float(rsrs.get("loading_seconds", 0.0)),
            "factorization": float(rsrs.get("factorization_seconds", 0.0)),
            "extraction": float(rsrs.get("extraction_seconds", 0.0)),
        },
        "summary": {
            "levels": len(level_rows),
            "boxes": sum(int(row["boxes"]) for row in level_rows),
            "rank_minimum": min((row["ranks"]["minimum"] for row in level_rows), default=0),
            "rank_maximum": max((row["ranks"]["maximum"] for row in level_rows), default=0),
        },
        "levels": level_rows,
    }


def _write_report_files(output: Path, report: Mapping[str, Any]) -> None:
    """Write the combined report plus focused error and solve reports."""

    def write_json(path: Path, payload: Mapping[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(path)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "rsrs_report.json", report)
    common = {
        key: report[key]
        for key in (
            "created_utc",
            "updated_utc",
            "status",
            "completed_stages",
            "case_fingerprint",
            "cache",
            "operator",
            "sampling_operator",
            "dimension",
            "dtype",
            "sample_count",
            "configuration",
            "diagnostics_configuration",
            "execution",
            "assembly",
            "timing_report",
            "timings_seconds",
        )
        if key in report
    }
    if "errors" in report:
        error_report = {
            **common,
            "errors": report["errors"],
            "error_estimation": report.get("error_estimation", {}),
            "error_computation_seconds": report.get("timings_seconds", {}).get(
                "error_computation"
            ),
        }
        write_json(output / "errors_report.json", error_report)
        print(f"[report] errors={output / 'errors_report.json'}", flush=True)
    if "rsrs" in report:
        levels = list(report["rsrs"].get("levels", []))
        write_json(output / "level_timing_report.json", {
            "schema_version": 1,
            "timings_seconds": dict(report.get("timings_seconds", {})),
            "native_summary": {key: report["rsrs"].get(key) for key in (
                "ram_workspace_policy", "total_seconds", "factorization_seconds",
                "numerical_seconds_excluding_memory_management", "loading_seconds",
                "workspace_read_seconds", "workspace_write_seconds", "workspace_compaction_seconds",
                "checkpoint_seconds", "ram_compaction_seconds", "row_activation_seconds", "row_replay_seconds",
                "peak_resident_memory_bytes", "sample_buffer_bytes")},
            "levels": levels,
            "timer_scopes": {
                "level_elapsed": "wall before publication of the level checkpoint",
                "numerical": "wall excluding workspace I/O, RAM compaction and activation bookkeeping; includes mathematical replay and planning",
                "row_activation": "bookkeeping only; mathematical replay is separate",
                "peak_rss": "process high-water mark, cumulative through each level",
                "worker_times": "batch worker sums overlap in parallel; do not add to wall time",
            },
        })
        import csv
        import io
        fields = ("level", "active_dofs_before", "active_dofs_after", "active_sample_rows",
                  "maximum_sample_rows_used", "elapsed_seconds", "numerical_seconds",
                  "elapsed_without_row_activation_seconds", "row_activation_seconds", "row_replay_seconds",
                  "ram_compaction_seconds", "workspace_read_seconds", "workspace_write_seconds",
                  "workspace_compaction_seconds", "checkpoint_seconds", "resident_memory_before_bytes",
                  "resident_memory_bytes", "peak_resident_memory_bytes", "sample_resident_bytes")
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(levels)
        temporary_csv = output / ".level_timing.csv.tmp"
        temporary_csv.write_text(stream.getvalue())
        temporary_csv.replace(output / "level_timing.csv")
        factorization_report = {
            **common,
            "factorization_seconds": report.get("timings_seconds", {}).get(
                "factorization"
            ),
            "rsrs": report["rsrs"],
        }
        write_json(output / "factorization_report.json", factorization_report)
        print(
            f"[report] factorization={output / 'factorization_report.json'}",
            flush=True,
        )
        time_stats = _historical_time_stats(report)
        if time_stats is not None:
            write_json(output / "time_stats.json", time_stats)
            print(f"[report] times={output / 'time_stats.json'}", flush=True)
        rank_report = _rank_report(report)
        if rank_report is not None:
            write_json(output / "rank_report.json", rank_report)
            print(f"[report] ranks={output / 'rank_report.json'}", flush=True)
    if "gmres" in report:
        solves_report = {**common, "gmres": report["gmres"]}
        write_json(output / "solves_report.json", solves_report)
        print(f"[report] solves={output / 'solves_report.json'}", flush=True)
    if "timing_report" in report:
        write_json(output / "timing_report.json", report["timing_report"])
        print(f"[report] timing={output / 'timing_report.json'}", flush=True)
    print(f"[report] combined={output / 'rsrs_report.json'}", flush=True)


_MEMORY_OPTIONS = {
    "ram_workspace_policy",
    "workspace_memory_bytes", "workspace_block_columns", "adaptive_workspace",
    "snapshot_tile_columns", "maximum_batch_workspace_bytes", "maximum_batch_workspace_gib",
    "maximum_batch_workspace_fraction", "tile_scheduling_policy", "reuse_worker_workspaces",
}


def _sampling_symmetry_for_rsrs(requested, native_symmetry):
    """The declared factorisation algebra determines required sketch families."""
    if requested != 'auto':
        return requested
    return {'general':'nonsymmetric', 'symmetric':'symmetric',
            'hermitian':'hermitian'}[native_symmetry]


def _without_workspace_settings(definition):
    """Remove only storage and scheduling options, including native schema spellings."""
    from copy import deepcopy
    scientific = deepcopy(definition)
    scientific.get("diagnostics", {}).pop("error_batch_size", None)
    scientific.get("diagnostics", {}).pop("target_condition", None)
    execution = scientific.get("execution", {})
    for key in ("working_directory", "sample_handoff", "checkpoint_retention", "checkpoint_resume",
                "workspace_memory_bytes", "workspace_block_columns", "factorization_only", "profile_memory",
                "factor_snapshot_format", "apply_commit_policy"):
        execution.pop(key, None)
    rsrs = scientific.get("rsrs", {})
    for section in (rsrs, rsrs.get("sampling", {}), rsrs.get("tree", {})):
        for key in _MEMORY_OPTIONS:
            section.pop(key, None)
    # Empty optional sections are equivalent to omitted sections.
    for key in ("execution", "rsrs", "diagnostics"):
        if not scientific.get(key):
            scientific.pop(key, None)
    return scientific


def _write_case_definition(output: Path, definition: Mapping[str, Any], *, resume=False) -> str:
    """Freeze the resolved runnable case and prevent mixed-result directories."""

    serialized = json.dumps(definition, indent=2, sort_keys=True) + "\n"
    fingerprint = hashlib.sha256(serialized.encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "case_definition.json"
    saved_hash = output / "case_fingerprint.sha256"
    if resume and destination.is_file() and saved_hash.is_file():
        if saved_hash.read_text().split()[:1] != [_file_digest(destination)]:
            raise ValueError(f"stored case definition checksum mismatch: {destination}")
    if destination.is_file() and destination.read_text() != serialized:
        original = destination.read_text()
        if resume and _without_workspace_settings(json.loads(original)) == _without_workspace_settings(definition):
            # All existing artifacts carry the original fingerprint. Keep the
            # frozen definition and record the performance settings of this attempt.
            fingerprint = hashlib.sha256(original.encode()).hexdigest()
            override = output / "resume_settings.json"
            temporary = override.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(case_fingerprint=fingerprint,
                requested_utc=datetime.now(timezone.utc).isoformat(), execution=definition.get("execution", {}),
                rsrs=definition.get("rsrs", {}), diagnostics=definition.get("diagnostics", {})), indent=2) + "\n")
            temporary.replace(override)
            print(f"[resume] compatible workspace changes recorded in {override}", flush=True)
            return fingerprint
        raise ValueError(
            f"result directory {output} already belongs to a different case; "
            "choose a new output directory to avoid mixing experiments"
        )
    temporary = output / ".case_definition.json.tmp"
    temporary.write_text(serialized)
    temporary.replace(destination)
    fingerprint_path = output / "case_fingerprint.sha256"
    temporary_fingerprint = output / ".case_fingerprint.sha256.tmp"
    temporary_fingerprint.write_text(f"{fingerprint}  case_definition.json\n")
    temporary_fingerprint.replace(fingerprint_path)
    print(
        f"[experiment] case definition={destination} fingerprint={fingerprint}",
        flush=True,
    )
    return fingerprint


def _linear_operator(operator: Any) -> LinearOperator:
    if hasattr(operator, "aslinearoperator"):
        return operator.aslinearoperator()
    return LinearOperator(
        operator.shape,
        dtype=np.dtype(operator.dtype),
        matvec=operator.matvec,
        matmat=getattr(operator, "matmat", None),
    )


def _right_hand_sides(operator: Any, *, count: int, seed: int, source: str = "operator") -> np.ndarray:
    provider = getattr(operator, "right_hand_sides", None)
    if source not in {"operator", "random"}:
        raise ValueError(f"unknown RHS source: {source}")
    if source == "operator" and callable(provider):
        try:
            values = np.asarray(provider(count=count))
        except (AttributeError, NotImplementedError):
            pass
        else:
            return values.reshape(operator.shape[0], count)
    dtype = np.dtype(operator.dtype)
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((operator.shape[0], count)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        values += 1j * rng.standard_normal(values.shape)
    return values


class _StageFiles:
    """Atomically publish a small record and any arrays as one checksummed ZIP."""
    def __init__(self, output, fingerprint, resume):
        self.directory = output / "stages"
        self.fingerprint = fingerprint
        self.resume = resume

    def load(self, name):
        path = self.directory / (name + ".npz")
        if self.resume and path.is_file():
            import zipfile
            try:
                with np.load(path, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["metadata"]))
                    if meta["fingerprint"] == self.fingerprint and meta["name"] == name:
                        arrays = {k: archive[k] for k in archive.files if k != "metadata"}
                        return meta["record"], arrays
            except (EOFError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
                print(f"[resume] unreadable {path}: {error}; recomputing", flush=True)
        return None

    def save(self, name, record, **arrays):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (name + ".npz")
        temporary = path.with_suffix(".tmp")
        metadata = json.dumps(dict(fingerprint=self.fingerprint, name=name, record=record))
        with temporary.open("wb") as handle:
            np.savez(handle, metadata=metadata, **arrays)
        temporary.replace(path)


def _gmres_report(
    operator: Any,
    factors: Any | None,
    *,
    mode: str,
    tolerance: float,
    max_iterations: int,
    restart: int | None,
    rhs_count: int,
    seed: int,
    log_every: int = 1,
    rhs_source: str = "operator",
    stages=None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if mode == "none":
        return {"mode": mode, "solves": {}}, {}
    if mode not in {"unpreconditioned", "preconditioned", "both"}:
        raise ValueError(f"unknown GMRES mode {mode!r}")
    if log_every < 0:
        raise ValueError("GMRES log_every must be nonnegative")
    if mode in {"preconditioned", "both"} and factors is None:
        raise ValueError("preconditioned GMRES requires RSRS factors")
    matrix = _linear_operator(operator)
    rhs = _right_hand_sides(operator, count=rhs_count, seed=seed, source=rhs_source)
    variants = []
    if mode in {"unpreconditioned", "both"}:
        variants.append(("unpreconditioned", None))
    if mode in {"preconditioned", "both"}:
        variants.append(("preconditioned", factors.aslinearoperator(inverse=True)))
    report: dict[str, Any] = {
        "mode": mode,
        "tolerance": tolerance,
        "solves": {name: [] for name, _ in variants},
    }
    solution_arrays: dict[str, np.ndarray] = {"rhs": np.asarray(rhs).copy()}
    if factors is not None:
        solution_arrays["direct_rsrs_inverse"] = np.empty_like(rhs)
    for name, _ in variants:
        solution_arrays[name] = np.empty_like(rhs)
    direct = []
    def restore(name, column, records):
        item = stages.load(f"gmres-{name}-{column}") if stages else None
        if item is None:
            return False
        record, arrays = item
        if (record.get("rhs") != column or not np.array_equal(arrays["rhs"], rhs[:, column])
                or arrays["solution"].shape != rhs[:, column].shape
                or not np.isfinite(arrays["solution"]).all()):
            return False
        solution_arrays[name][:, column] = arrays["solution"]
        records.append(record)
        print(f"[resume] reused GMRES {name} rhs={column+1}/{rhs_count}", flush=True)
        return True

    def commit(name, column, record):
        if stages:
            stages.save(f"gmres-{name}-{column}", record, rhs=rhs[:, column],
                        solution=solution_arrays[name][:, column])

    for column in range(rhs_count):
        if factors is not None and not restore("direct_rsrs_inverse", column, direct):
            print(
                f"[gmres][direct-rsrs] rhs={column + 1}/{rhs_count} applying inverse",
                flush=True,
            )
            started = time.perf_counter()
            solution = factors.inverse_matvec(rhs[:, column])
            solution_arrays["direct_rsrs_inverse"][:, column] = solution
            denominator = max(
                float(np.linalg.norm(rhs[:, column])), np.finfo(float).tiny
            )
            direct.append(
                {
                    "rhs": column,
                    "final_true_relative_residual": float(
                        np.linalg.norm(_apply(operator, solution) - rhs[:, column])
                        / denominator
                    ),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(
                f"[gmres][direct-rsrs] rhs={column + 1}/{rhs_count} "
                f"true_relative_residual={direct[-1]['final_true_relative_residual']:.6e} "
                f"seconds={direct[-1]['seconds']:.3f}",
                flush=True,
            )

            commit("direct_rsrs_inverse", column, direct[-1])
        for name, preconditioner in variants:
            if restore(name, column, report["solves"][name]):
                continue
            history: list[float] = []
            print(
                f"[gmres][{name}] rhs={column + 1}/{rhs_count} starting "
                f"rtol={tolerance:.3e} max_iterations={max_iterations} restart={restart}",
                flush=True,
            )

            def record_residual(value: float) -> None:
                residual = float(value)
                history.append(residual)
                iteration = len(history)
                if log_every and (iteration == 1 or iteration % log_every == 0):
                    print(
                        f"[gmres][{name}] rhs={column + 1}/{rhs_count} "
                        f"iteration={iteration} callback_residual={residual:.6e}",
                        flush=True,
                    )

            started = time.perf_counter()
            solution, info = gmres(
                matrix,
                rhs[:, column],
                M=preconditioner,
                rtol=tolerance,
                atol=0.0,
                restart=restart,
                maxiter=max_iterations,
                callback=record_residual,
                # ``legacy`` reports the preconditioned residual norm while
                # interpreting maxiter as inner iterations, matching the
                # historical RSRS experiment driver and its 500-iteration cap.
                callback_type="legacy",
            )
            solve_seconds = time.perf_counter() - started
            denominator = max(float(np.linalg.norm(rhs[:, column])), np.finfo(float).tiny)
            true_residual = float(
                np.linalg.norm(_apply(operator, solution) - rhs[:, column]) / denominator
            )
            solution_arrays[name][:, column] = solution
            report["solves"][name].append(
                {
                    "rhs": column,
                    "info": int(info),
                    "iterations": len(history),
                    "solve_seconds": solve_seconds,
                    "recorded_residuals": history,
                    "final_true_relative_residual": true_residual,
                    "seconds": time.perf_counter() - started,
                }
            )
            print(
                f"[gmres][{name}] rhs={column + 1}/{rhs_count} complete "
                f"iterations={len(history)} info={int(info)} "
                f"true_relative_residual={true_residual:.6e} "
                f"seconds={report['solves'][name][-1]['seconds']:.3f}",
                flush=True,
            )
            commit(name, column, report["solves"][name][-1])
    if factors is not None:
        report["direct_rsrs_inverse"] = direct
        report["rel_err_approx_inv"] = [
            item["final_true_relative_residual"] for item in direct
        ]
    return report, solution_arrays


def _write_solutions_h5(
    output: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, Any],
) -> dict[str, str]:
    """Atomically persist RHS and solution coefficient matrices in HDF5."""

    if not arrays:
        return {}
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "storing solve vectors requires h5py; install rsrs-experiments with "
            "its standard dependencies"
        ) from exc
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "solutions.h5"
    temporary = output / ".solutions.h5.tmp"
    datasets: dict[str, str] = {}
    with h5py.File(temporary, "w") as handle:
        handle.attrs["schema_version"] = 1
        for key, value in metadata.items():
            handle.attrs[str(key)] = json.dumps(value)
        handle.create_dataset("rhs", data=np.asarray(arrays["rhs"]), chunks=True, fletcher32=True)
        datasets["rhs"] = "/rhs"
        group = handle.create_group("solutions")
        for name, values in arrays.items():
            if name == "rhs":
                continue
            group.create_dataset(name, data=np.asarray(values), chunks=True, fletcher32=True)
            datasets[name] = f"/solutions/{name}"
        handle.flush()
    temporary.replace(destination)
    print(f"[report] solutions={destination}", flush=True)
    return datasets


def _reuse_unpreconditioned_solution(
    source: Path, arrays: dict[str, np.ndarray]
) -> None:
    """Copy a compatible shared unpreconditioned solution into this run."""

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("reusing stored solutions requires h5py") from exc
    with h5py.File(source, "r") as handle:
        source_rhs = np.asarray(handle["rhs"])
        source_solution = np.asarray(handle["solutions/unpreconditioned"])
    if source_rhs.shape != arrays["rhs"].shape or not np.allclose(
        source_rhs, arrays["rhs"], rtol=1.0e-13, atol=1.0e-14
    ):
        raise ValueError(
            f"unpreconditioned solution source {source} uses incompatible right-hand sides"
        )
    arrays["unpreconditioned"] = source_solution
    print(f"[gmres][unpreconditioned] reused solutions source={source}", flush=True)


def _load_shared_unpreconditioned_solves(source: Path) -> list[dict[str, Any]] | None:
    """Load timing/residual records for a shared unpreconditioned solve.

    A bundle may reuse only the HDF5 solution vectors, while the break-even
    calculation still needs the original per-RHS timings.  Prefer the focused
    solves report and fall back to the combined report for older results.
    """
    candidates = (source.parent / "solves_report.json", source.parent / "rsrs_report.json")
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text())
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        solves = dict(payload.get("gmres", {})).get("solves", {})
        records = solves.get("unpreconditioned")
        if isinstance(records, list) and records:
            return [dict(record) for record in records if isinstance(record, Mapping)]
    return None


MAX_OPERATOR_COLUMNS = 30
DEFAULT_ERROR_BATCH_SIZE = 6


def _operator_column_limit() -> int:
    width = int(os.environ.get("RSRS_DIAGNOSTIC_BATCH_SIZE", MAX_OPERATOR_COLUMNS))
    if width < 1:
        raise ValueError("RSRS_DIAGNOSTIC_BATCH_SIZE must be positive")
    return min(width, MAX_OPERATOR_COLUMNS)


def _chunked_matrix_call(method, values: np.ndarray, width: int | None = None) -> np.ndarray:
    """Apply a matrix method without giving a backend more than 30 RHS."""

    width = _operator_column_limit() if width is None else width
    if values.ndim != 2 or values.shape[1] <= width:
        return np.asarray(method(values))
    first = np.asarray(method(values[:, :width]))
    result = np.empty((first.shape[0], values.shape[1]), dtype=first.dtype, order="F")
    result[:, :width] = first
    del first
    for start in range(width, values.shape[1], width):
        columns = slice(start, start + width)
        result[:, columns] = method(values[:, columns])
    return result


def _apply(operator: Any, values: np.ndarray) -> np.ndarray:
    if values.ndim == 1 and hasattr(operator, "matvec"):
        return np.asarray(operator.matvec(values))
    if values.ndim == 2 and _operator_column_limit() == 1 and hasattr(operator, "matvec"):
        return np.column_stack([operator.matvec(column) for column in values.T])
    if values.ndim == 2 and hasattr(operator, "matmat"):
        return _chunked_matrix_call(operator.matmat, values)
    return _chunked_matrix_call(operator.__matmul__, values)


def _progress_apply(
    operator: Any,
    values: np.ndarray,
    *,
    label: str,
    batch_size: int = DEFAULT_ERROR_BATCH_SIZE,
) -> np.ndarray:
    """Apply a block while reporting progress through expensive RHS columns."""

    if values.ndim != 2:
        return _apply(operator, values)
    columns = values.shape[1]
    batch_size = min(batch_size, _operator_column_limit())
    outputs = []
    for start in range(0, columns, batch_size):
        stop = min(start + batch_size, columns)
        print(
            f"[errors] operation={label} columns={start + 1}:{stop}/{columns} starting",
            flush=True,
        )
        started = time.perf_counter()
        outputs.append(_apply(operator, values[:, start:stop]))
        print(
            f"[errors] operation={label} columns={start + 1}:{stop}/{columns} "
            f"complete seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )
    return np.concatenate(outputs, axis=1)


def _adjoint_apply(operator: Any, values: np.ndarray) -> np.ndarray:
    """Apply the Hermitian adjoint using an explicit algebraic transpose."""

    if values.ndim == 2 and _operator_column_limit() == 1:
        return np.column_stack([_adjoint_apply(operator, column) for column in values.T])
    # Some symmetric matrix-free backends deliberately do not implement a
    # separate transpose traversal.  For A^T=A, A^*x=conj(A conj(x)).
    if bool(getattr(operator, "symmetric", False)):
        return np.conjugate(_apply(operator, np.conjugate(values)))
    transpose = getattr(operator, "transpose_operator", None)
    if transpose is not None:
        return np.conjugate(_apply(transpose, np.conjugate(values)))
    method = getattr(
        operator,
        "transpose_matvec" if values.ndim == 1 else "transpose_matmat",
        None,
    )
    if callable(method):
        return np.conjugate(_chunked_matrix_call(method, np.conjugate(values)))
    linear = operator.aslinearoperator() if hasattr(operator, "aslinearoperator") else None
    if linear is not None:
        if values.ndim == 1:
            return np.asarray(linear.rmatvec(values))
        return _chunked_matrix_call(linear.rmatmat, values)
    raise TypeError("spectral errors require an explicit transpose/adjoint application")


def _transpose_apply(operator: Any, values: np.ndarray) -> np.ndarray:
    """Apply the algebraic transpose without conjugating complex values."""

    if bool(getattr(operator, "symmetric", False)):
        return _apply(operator, values)
    transpose = getattr(operator, "transpose_operator", None)
    if transpose is not None:
        return _apply(transpose, values)
    method = getattr(
        operator,
        "transpose_matvec" if values.ndim == 1 else "transpose_matmat",
        None,
    )
    if callable(method):
        return _chunked_matrix_call(method, values)
    raise TypeError("historical right-application errors require an algebraic transpose")


def _column_max_relative(actual: np.ndarray, expected: np.ndarray) -> float:
    numerator = np.linalg.norm(actual - expected, axis=0)
    denominator = np.maximum(np.linalg.norm(expected, axis=0), np.finfo(float).tiny)
    return float(np.max(numerator / denominator))


def _adjoint_consistency(forward, adjoint, x: np.ndarray, y: np.ndarray) -> float:
    """Return max |<x,Fy>-<F*x,y>| relative to either inner product."""

    fy = np.asarray(forward(y))
    f_star_x = np.asarray(adjoint(x))
    lhs = np.sum(np.conjugate(x) * fy, axis=0)
    rhs = np.sum(np.conjugate(f_star_x) * y, axis=0)
    denominator = np.maximum(np.maximum(np.abs(lhs), np.abs(rhs)), 1.0e-14)
    return float(np.max(np.abs(lhs - rhs) / denominator))


def _block_spectral_norm(
    apply,
    adjoint,
    *,
    dimension: int,
    dtype: np.dtype,
    seed: int,
    iterations: int,
    block_size: int,
    tolerance: float,
    progress_label: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Estimate a largest singular value through block power iteration."""

    width = min(max(int(block_size), 1), dimension, MAX_OPERATOR_COLUMNS)
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((dimension, width)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        q += 1j * rng.standard_normal(q.shape)
    q, _ = np.linalg.qr(q, mode="reduced")
    previous = 0.0
    converged = False
    completed = 0
    for completed in range(1, max(int(iterations), 1) + 1):
        q, _ = np.linalg.qr(np.asarray(adjoint(np.asarray(apply(q)))), mode="reduced")
        image = np.asarray(apply(q))
        estimate = float(np.linalg.svd(image, compute_uv=False)[0])
        if progress_label is not None:
            print(
                f"[errors][spectral] estimate={progress_label} "
                f"iteration={completed}/{max(int(iterations), 1)} value={estimate:.6e}",
                flush=True,
            )
        if previous > 0.0 and abs(estimate - previous) <= tolerance * estimate:
            converged = True
            break
        previous = estimate
    return estimate, {
        "iterations": completed,
        "block_size": width,
        "converged": converged,
        "relative_tolerance": tolerance,
    }


def _lanczos_spectral_norm(
    apply,
    adjoint,
    *,
    dimension: int,
    dtype: np.dtype,
    seed: int,
    iterations: int,
    tolerance: float,
    progress_label: str | None = None,
    log_every: int = 1,
) -> tuple[float, dict[str, Any]]:
    """Estimate the largest singular value with ARPACK Lanczos on A* A."""

    if dimension < 2:
        unit = np.ones(dimension, dtype=dtype)
        estimate = float(np.linalg.norm(np.asarray(apply(unit))))
        return estimate, {
            "iterations": 1,
            "operator_applications": 1,
            "converged": True,
            "relative_tolerance": tolerance,
            "solver": "arpack_lanczos_normal_operator",
        }

    rng = np.random.default_rng(seed)
    initial = rng.standard_normal(dimension).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        initial += 1j * rng.standard_normal(dimension)
    initial /= np.linalg.norm(initial)
    applications = 0
    latest_estimate = 0.0

    def normal_matvec(vector: np.ndarray) -> np.ndarray:
        nonlocal applications, latest_estimate
        vector = np.asarray(vector)
        image = np.asarray(apply(vector))
        result = np.asarray(adjoint(image))
        applications += 1
        denominator = max(float(np.vdot(vector, vector).real), np.finfo(float).tiny)
        rayleigh = max(float(np.vdot(vector, result).real) / denominator, 0.0)
        latest_estimate = max(latest_estimate, float(np.sqrt(rayleigh)))
        if progress_label is not None and log_every > 0 and (
            applications == 1 or applications % log_every == 0
        ):
            print(
                f"[errors][spectral] estimate={progress_label} method=lanczos "
                f"normal_operator_application={applications} "
                f"best_rayleigh_lower_bound={latest_estimate:.6e}",
                flush=True,
            )
        return result

    normal = LinearOperator(
        (dimension, dimension),
        matvec=normal_matvec,
        dtype=dtype,
    )
    converged = True
    try:
        eigenvalues = eigsh(
            normal,
            k=1,
            which="LA",
            tol=max(float(tolerance), 0.0),
            maxiter=max(int(iterations), 1),
            v0=initial,
            return_eigenvectors=False,
        )
        estimate = float(np.sqrt(max(float(np.real(eigenvalues[-1])), 0.0)))
    except ArpackNoConvergence as error:
        converged = False
        partial = np.asarray(error.eigenvalues)
        estimate = (
            float(np.sqrt(max(float(np.max(np.real(partial))), 0.0)))
            if partial.size
            else latest_estimate
        )
    if progress_label is not None:
        print(
            f"[errors][spectral] estimate={progress_label} method=lanczos "
            f"converged={str(converged).lower()} "
            f"normal_operator_applications={applications} value={estimate:.6e}",
            flush=True,
        )
    return estimate, {
        "iterations": applications,
        "operator_applications": applications,
        "converged": converged,
        "relative_tolerance": tolerance,
        "solver": "arpack_lanczos_normal_operator",
    }


def _arnoldi_spectral_norm(
    apply,
    adjoint,
    *,
    dimension: int,
    dtype: np.dtype,
    seed: int,
    iterations: int,
    tolerance: float,
    progress_label: str | None = None,
    log_every: int = 1,
) -> tuple[float, dict[str, Any]]:
    """Estimate the largest singular value with ARPACK Arnoldi on A* A."""

    if dimension < 3:
        return _lanczos_spectral_norm(
            apply,
            adjoint,
            dimension=dimension,
            dtype=dtype,
            seed=seed,
            iterations=iterations,
            tolerance=tolerance,
            progress_label=progress_label,
            log_every=log_every,
        )
    rng = np.random.default_rng(seed)
    initial = rng.standard_normal(dimension).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        initial += 1j * rng.standard_normal(dimension)
    initial /= np.linalg.norm(initial)
    applications = 0
    latest_estimate = 0.0

    def normal_matvec(vector: np.ndarray) -> np.ndarray:
        nonlocal applications, latest_estimate
        vector = np.asarray(vector)
        result = np.asarray(adjoint(np.asarray(apply(vector))))
        applications += 1
        denominator = max(float(np.vdot(vector, vector).real), np.finfo(float).tiny)
        rayleigh = max(float(np.vdot(vector, result).real) / denominator, 0.0)
        latest_estimate = max(latest_estimate, float(np.sqrt(rayleigh)))
        if progress_label is not None and log_every > 0 and (
            applications == 1 or applications % log_every == 0
        ):
            print(
                f"[errors][spectral] estimate={progress_label} method=arnoldi "
                f"normal_operator_application={applications} "
                f"best_rayleigh_lower_bound={latest_estimate:.6e}",
                flush=True,
            )
        return result

    normal = LinearOperator(
        (dimension, dimension), matvec=normal_matvec, dtype=dtype
    )
    converged = True
    try:
        eigenvalues = eigs(
            normal,
            k=1,
            which="LM",
            tol=max(float(tolerance), 0.0),
            maxiter=max(int(iterations), 1),
            v0=initial,
            return_eigenvectors=False,
        )
        estimate = float(np.sqrt(max(float(np.max(np.abs(eigenvalues))), 0.0)))
    except ArpackNoConvergence as error:
        converged = False
        partial = np.asarray(error.eigenvalues)
        estimate = (
            float(np.sqrt(max(float(np.max(np.abs(partial))), 0.0)))
            if partial.size
            else latest_estimate
        )
    if progress_label is not None:
        print(
            f"[errors][spectral] estimate={progress_label} method=arnoldi "
            f"converged={str(converged).lower()} "
            f"normal_operator_applications={applications} value={estimate:.6e}",
            flush=True,
        )
    return estimate, {
        "iterations": applications,
        "operator_applications": applications,
        "converged": converged,
        "relative_tolerance": tolerance,
        "solver": "arpack_arnoldi_normal_operator",
    }


def _relerr(actual: np.ndarray, expected: np.ndarray, order: Any = 2) -> float:
    denominator = max(float(np.linalg.norm(expected, ord=order)), np.finfo(float).tiny)
    return float(np.linalg.norm(actual - expected, ord=order) / denominator)


def _diagnostic_cost_estimate(
    operator: Any,
    factors: Any,
    *,
    seed: int,
    probes: int,
    spectral_options: Mapping[str, Any] | None,
    historical_options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Time representative matvecs and estimate target-operator diagnostic work."""

    dimension = int(operator.shape[0])
    dtype = np.dtype(getattr(operator, "dtype", factors.dtype))
    rng = np.random.default_rng(seed + 7919)
    vector = rng.standard_normal(dimension).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        vector += 1j * rng.standard_normal(dimension)

    def timed(label: str, apply) -> float:
        print(f"[errors][estimate] timing={label} starting", flush=True)
        started = time.perf_counter()
        apply(vector)
        seconds = time.perf_counter() - started
        print(
            f"[errors][estimate] timing={label} seconds={seconds:.3f}",
            flush=True,
        )
        return seconds

    forward_seconds = timed("target_forward_matvec", lambda x: _apply(operator, x))
    adjoint_seconds = timed(
        "target_adjoint_matvec", lambda x: _adjoint_apply(operator, x)
    )
    rsrs_apply_seconds = timed("rsrs_apply", factors.matvec)
    rsrs_inverse_seconds = timed("rsrs_inverse_apply", factors.inverse_matvec)

    spectral = dict(spectral_options or {})
    spectral_enabled = bool(spectral.get("enabled", True))
    spectral_method = str(spectral.get("method", "lanczos")).lower()
    iterations = max(int(spectral.get("iterations", 10)), 1) if spectral_enabled else 0
    block_size = min(
        max(int(spectral.get("block_size", 2)), 1), dimension, MAX_OPERATOR_COLUMNS
    )

    # The non-spectral diagnostics use two forward probe applications plus one
    # known-solution application. Spectral diagnostics estimate the target,
    # left/right factor errors, left/right inverse errors, and RSRS operator
    # norms. This is an upper bound because estimators may converge early.
    target_forward_per_iteration = 6 if spectral_method == "power" else 3
    target_adjoint_per_iteration = 3
    forward_equivalent = (
        2 * max(int(probes), 1)
        + 1
        + target_forward_per_iteration * iterations * block_size * 7
    )
    adjoint_equivalent = 3 * iterations * block_size * 7
    target_upper_seconds = (
        forward_equivalent * forward_seconds
        + adjoint_equivalent * adjoint_seconds
    )
    print(
        "[errors][estimate] configured target-operator work "
        f"forward_matvec_equivalents<={forward_equivalent} "
        f"adjoint_matvec_equivalents<={adjoint_equivalent} "
        f"target_operator_seconds<={target_upper_seconds:.1f} "
        "(upper bound; spectral estimates may converge early; excludes RSRS and QR/SVD work)",
        flush=True,
    )
    return {
        "target_forward_matvec_seconds": forward_seconds,
        "target_adjoint_matvec_seconds": adjoint_seconds,
        "rsrs_apply_seconds": rsrs_apply_seconds,
        "rsrs_inverse_apply_seconds": rsrs_inverse_seconds,
        "forward_matvec_equivalents_upper_bound": forward_equivalent,
        "adjoint_matvec_equivalents_upper_bound": adjoint_equivalent,
        "target_operator_seconds_upper_bound": target_upper_seconds,
    }


def _gaussian_probe_matrices(rng, dimension, columns, dtype, count):
    """Preserve the seeded row-major draw order using bounded RNG scratch."""
    matrices = [np.empty((dimension, columns), dtype=dtype) for _ in range(count)]
    rows = max(1, (1 << 20) // (8 * columns))
    parts = ("real", "imag") if np.issubdtype(dtype, np.complexfloating) else ("real",)
    for part in parts:
        for matrix in matrices:
            destination = getattr(matrix, part)
            for start in range(0, dimension, rows):
                block = destination[start:start + rows]
                block[:] = rng.standard_normal(block.shape)
    return matrices


def _errors(
    operator: Any,
    factors: Any,
    *,
    seed: int,
    probes: int,
    batch_size: int | None = None,
    spectral_options: Mapping[str, Any] | None = None,
    historical_options: Mapping[str, Any] | None = None,
    stages=None,
) -> tuple[dict[str, float], dict[str, Any]]:
    dimension = int(operator.shape[0])
    dtype = np.dtype(getattr(operator, "dtype", factors.dtype))
    width = _operator_column_limit()
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("error_batch_size must be a positive integer")
        width = min(width, batch_size)
    else:
        width = min(width, DEFAULT_ERROR_BATCH_SIZE)
    if probes < 1:
        raise ValueError("error_probes must be positive")
    print(
        f"[errors] probes={probes} batch_size={width} "
        f"batches={(probes + width - 1) // width} seed={seed}",
        flush=True,
    )
    step_timings: dict[str, float] = {}

    def begin_step(name: str) -> float:
        print(f"[errors] step={name} starting", flush=True)
        return time.perf_counter()

    def end_step(name: str, started: float) -> None:
        seconds = time.perf_counter() - started
        step_timings[name] = seconds
        print(f"[errors] step={name} complete seconds={seconds:.3f}", flush=True)

    def emit_result(name: str, value: float) -> float:
        value = float(value)
        print(f"[errors][result] {name}={value:.6e}", flush=True)
        return value

    def timed_operation(name: str, operation):
        print(f"[errors] operation={name} starting", flush=True)
        started = time.perf_counter()
        value = operation()
        print(
            f"[errors] operation={name} complete "
            f"seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )
        return value

    exact_dense = callable(getattr(operator, "dense", None)) and dimension <= 2048
    prior = stages.load("frobenius") if stages else None
    if prior is None:
        probe_started = begin_step("frobenius_probes")
        rng = np.random.default_rng(seed)
        test, rhs = _gaussian_probe_matrices(rng, dimension, probes, dtype, 2)
        approximate_solution = np.empty_like(rhs) if exact_dense else None
        target_norm = rhs_norm = factor_error = residual_norm = 0.0
        for start in range(0, probes, width):
            stop = min(start + width, probes)
            block = slice(start, stop)
            batch_started = time.perf_counter()
            print(
                f"[errors][frobenius] batch={start // width + 1}/{(probes + width - 1) // width} "
                f"probes={start + 1}–{stop}/{probes} rhs={stop - start} starting",
                flush=True,
            )
            reference = _apply(operator, test[:, block])
            target_norm = np.hypot(target_norm, np.linalg.norm(reference))
            factor_error = np.hypot(factor_error, np.linalg.norm(factors.matmat(test[:, block]) - reference))
            del reference
            solution = factors.inverse_matmat(rhs[:, block])
            if exact_dense:
                approximate_solution[:, block] = solution
            residual = _apply(operator, solution) - rhs[:, block]
            residual_norm = np.hypot(residual_norm, np.linalg.norm(residual))
            rhs_norm = np.hypot(rhs_norm, np.linalg.norm(rhs[:, block]))
            del solution, residual
            elapsed = time.perf_counter() - probe_started
            eta = elapsed * (probes - stop) / stop
            print(
                f"[errors][frobenius] batch={start // width + 1}/{(probes + width - 1) // width} "
                f"probes={stop}/{probes} complete seconds={time.perf_counter() - batch_started:.3f} "
                f"elapsed={elapsed:.3f}s eta={eta:.3f}s",
                flush=True,
            )
        variance = 2 if np.issubdtype(dtype, np.complexfloating) else 1
        probe_scale = np.sqrt(probes * variance)
        metrics = {
            "probe_apply_relative_fro": float(factor_error / max(target_norm, np.finfo(float).tiny)),
            "inverse_residual_relative_fro": float(residual_norm / max(rhs_norm, np.finfo(float).tiny)),
            "norm_a_fro_estimate": float(target_norm / probe_scale),
            "norm_factor_error_fro_estimate": float(factor_error / probe_scale),
            "inverse_residual_fro_estimate": float(residual_norm / probe_scale),
        }
        metrics["norm_a_fro"] = metrics["norm_a_fro_estimate"]
        metrics["norm_apply_fro"] = metrics["norm_factor_error_fro_estimate"]
        metrics["err_solve_fro"] = metrics["inverse_residual_fro_estimate"]
        for name in (
            "probe_apply_relative_fro",
            "inverse_residual_relative_fro",
            "norm_a_fro_estimate",
            "norm_factor_error_fro_estimate",
            "inverse_residual_fro_estimate",
        ):
            emit_result(name, metrics[name])
        del test
        if not exact_dense:
            del approximate_solution, rhs
        end_step("frobenius_probes", probe_started)

        if stages:
            arrays = dict(rhs=rhs, approximate_solution=approximate_solution) if exact_dense else {}
            stages.save("frobenius", dict(metrics=metrics, normalized=True, seconds=step_timings["frobenius_probes"]), **arrays)
    else:
        record, arrays = prior
        metrics = record["metrics"]
        if not record.get("normalized") and np.issubdtype(dtype, np.complexfloating):
            for key in ("norm_a_fro_estimate", "norm_factor_error_fro_estimate", "inverse_residual_fro_estimate",
                        "norm_a_fro", "norm_apply_fro", "err_solve_fro"):
                metrics[key] /= np.sqrt(2)
        step_timings["frobenius_probes"] = record["seconds"]
        if exact_dense:
            rhs, approximate_solution = arrays["rhs"], arrays["approximate_solution"]
        print("[resume] reused Frobenius diagnostics", flush=True)

    historical = dict(historical_options or {})
    historical_seed = int(historical.pop("seed", seed + 2000))
    historical.pop("application_samples", None)
    historical.pop("adjoint_samples", None)
    if historical:
        raise ValueError(f"unknown historical-diagnostic options: {sorted(historical)}")

    prior = stages.load("adjoint_consistency") if stages else None
    if prior is None:
        adjoint_started = begin_step("adjoint_consistency")
        adjoint_width = 8
        adjoint_rng = np.random.default_rng(historical_seed + 1)
        (adjoint_test,) = _gaussian_probe_matrices(adjoint_rng, dimension, 2 * adjoint_width, dtype, 1)
        factor_adjoint = lambda x: factors.apply(x, conjugate=True)
        inverse_adjoint = lambda x: factors.apply(x, conjugate=True, inverse=True)
        forward_error = inverse_error = self_error = 0.0
        for start in range(0, adjoint_width, width):
            stop = min(start + width, adjoint_width)
            x = adjoint_test[:, start:stop]
            y = adjoint_test[:, adjoint_width + start:adjoint_width + stop]
            forward_error = np.maximum(forward_error, _adjoint_consistency(factors.matmat, factor_adjoint, x, y))
            inverse_error = np.maximum(inverse_error, _adjoint_consistency(factors.inverse_matmat, inverse_adjoint, x, y))
            self_error = np.maximum(self_error, _column_max_relative(factor_adjoint(x), factors.matmat(x)))
        del x, y, adjoint_test
        for name, value in (
            ("adjoint_consistency_error", forward_error),
            ("adjoint_consistency_error_inv", inverse_error),
            ("self_adjoint_apply_error", self_error),
        ):
            metrics[name] = emit_result(name, value)
        end_step("adjoint_consistency", adjoint_started)

        if stages:
            stages.save("adjoint_consistency", dict(metrics=metrics, seconds=step_timings["adjoint_consistency"]))
    else:
        record, _ = prior
        for key in ("adjoint_consistency_error", "adjoint_consistency_error_inv", "self_adjoint_apply_error"):
            metrics[key] = record["metrics"][key]
        step_timings["adjoint_consistency"] = record["seconds"]
        print("[resume] reused adjoint_consistency", flush=True)

    # Match the old sampled solve check: draw a known real-valued solution,
    # form b=A x, then compare F^{-1}b with x.
    prior = stages.load("known_solution_check") if stages else None
    if prior is None:
        solve_started = begin_step("known_solution_check")
        solve_rng = np.random.default_rng(historical_seed + 2)
        known_solution = solve_rng.standard_normal(dimension).astype(dtype)
        known_rhs = timed_operation(
            "known_solution_target_forward", lambda: _apply(operator, known_solution)
        )
        recovered_solution = timed_operation(
            "known_solution_rsrs_inverse", lambda: factors.inverse_matvec(known_rhs)
        )
        metrics["solve_error_rhs"] = emit_result(
            "solve_error_rhs", _relerr(recovered_solution, known_solution)
        )
        end_step("known_solution_check", solve_started)

        if stages:
            stages.save("known_solution_check", dict(metrics=metrics, seconds=step_timings["known_solution_check"]))
    else:
        record, _ = prior
        metrics["solve_error_rhs"] = record["metrics"]["solve_error_rhs"]
        step_timings["known_solution_check"] = record["seconds"]
        print("[resume] reused known_solution_check", flush=True)

    dense_builder = getattr(operator, "dense", None)
    estimator_report: dict[str, Any] = {"method": "disabled"}
    if callable(dense_builder) and dimension <= 2048:
        dense_started = begin_step("exact_dense_spectral_errors")
        dense = np.asarray(dense_builder())
        identity = np.eye(dimension, dtype=dtype)
        approximate_dense = _chunked_matrix_call(factors.matmat, identity, width)
        approximate_inverse = _chunked_matrix_call(factors.inverse_matmat, identity, width)
        exact_solution = np.linalg.solve(dense, rhs)
        norm_a = float(np.linalg.norm(dense, ord=2))
        factor_error = approximate_dense - dense
        norm_error_left = float(np.linalg.norm(factor_error, ord=2))
        norm_error_right = float(np.linalg.norm(factor_error.conj().T, ord=2))
        inverse_error_left = float(
            np.linalg.norm(approximate_inverse @ dense - identity, ord=2)
        )
        inverse_error_right = float(
            np.linalg.norm(dense @ approximate_inverse - identity, ord=2)
        )
        norm_factor = float(np.linalg.norm(approximate_dense, ord=2))
        norm_inverse = float(np.linalg.norm(approximate_inverse, ord=2))
        metrics.update(
            {
                "condition_number_2": float(np.linalg.cond(dense)),
                "norm_a_2": norm_a,
                "norm_factor_error_left_2": norm_error_left,
                "norm_factor_error_right_2": norm_error_right,
                "factor_relative_left_2": norm_error_left / max(norm_a, np.finfo(float).tiny),
                "factor_relative_right_2": norm_error_right / max(norm_a, np.finfo(float).tiny),
                "factor_relative_fro": _relerr(approximate_dense, dense, "fro"),
                "solve_relative_fro": _relerr(approximate_solution, exact_solution, "fro"),
                "inverse_error_left_2": inverse_error_left,
                "inverse_error_right_2": inverse_error_right,
                "norm_rsrs_2": norm_factor,
                "norm_rsrs_inverse_2": norm_inverse,
                "condition_rsrs_estimate_2": norm_factor * norm_inverse,
                "condition_target_via_rsrs_estimate_2": norm_a * norm_inverse,
            }
        )
        for name in (
            "condition_number_2",
            "norm_a_2",
            "norm_factor_error_left_2",
            "norm_factor_error_right_2",
            "factor_relative_left_2",
            "factor_relative_right_2",
            "factor_relative_fro",
            "solve_relative_fro",
            "inverse_error_left_2",
            "inverse_error_right_2",
            "norm_rsrs_2",
            "norm_rsrs_inverse_2",
            "condition_rsrs_estimate_2",
            "condition_target_via_rsrs_estimate_2",
        ):
            emit_result(name, metrics[name])
        estimator_report = {"method": "exact_dense"}
        end_step("exact_dense_spectral_errors", dense_started)
    else:
        settings = dict(spectral_options or {})
        enabled = bool(settings.pop("enabled", True))
        method = str(settings.pop("method", "lanczos")).lower()
        if method not in {"power", "arnoldi", "lanczos"}:
            raise ValueError(
                "spectral method must be one of 'power', 'arnoldi', or 'lanczos'"
            )
        iterations = int(settings.pop("iterations", 10))
        block_size = int(settings.pop("block_size", 2))
        tolerance = float(settings.pop("tolerance", 1.0e-3))
        spectral_seed = int(settings.pop("seed", seed + 1000))
        log_every = int(settings.pop("log_every", 1))
        if iterations < 1:
            raise ValueError("spectral iterations must be positive")
        if tolerance < 0.0:
            raise ValueError("spectral tolerance must be nonnegative")
        if log_every < 0:
            raise ValueError("spectral log_every must be nonnegative")
        if settings:
            raise ValueError(f"unknown spectral-error options: {sorted(settings)}")
        estimator_report = {
            "method": (
                {
                    "power": "block_power_normal_operator",
                    "arnoldi": "arpack_arnoldi_normal_operator",
                    "lanczos": "arpack_lanczos_normal_operator",
                }[method]
                if enabled
                else "disabled"
            ),
            "configuration": {
                "method": method,
                "iterations": iterations,
                "block_size": block_size,
                "tolerance": tolerance,
                "seed": spectral_seed,
                "log_every": log_every,
            },
            "estimates": {},
        }
        if enabled:
            def estimate(name, forward, adjoint, offset):
                unbatched_forward, unbatched_adjoint = forward, adjoint
                forward = lambda x: _chunked_matrix_call(unbatched_forward, x, width)
                adjoint = lambda x: _chunked_matrix_call(unbatched_adjoint, x, width)
                key = "spectral_" + name
                prior = stages.load(key) if stages else None
                if prior is not None:
                    record, _ = prior
                    estimator_report["estimates"][name] = record["details"]
                    step_timings[key] = record["details"]["seconds"]
                    print(f"[resume] reused spectral estimate {name}", flush=True)
                    return record["value"]
                print(
                    f"[errors][spectral] estimate={name} starting "
                    f"method={method} max_iterations={iterations} tolerance={tolerance:.3e} "
                    f"block_size={min(block_size, MAX_OPERATOR_COLUMNS) if method == 'power' else 1}",
                    flush=True,
                )
                started = time.perf_counter()
                common = {
                    "dimension": dimension,
                    "dtype": dtype,
                    "seed": spectral_seed + offset,
                    "iterations": iterations,
                    "tolerance": tolerance,
                    "progress_label": name,
                }
                if method == "power":
                    value, details = _block_spectral_norm(
                        forward, adjoint, block_size=block_size, **common
                    )
                elif method == "arnoldi":
                    value, details = _arnoldi_spectral_norm(
                        forward, adjoint, log_every=log_every, **common
                    )
                else:
                    value, details = _lanczos_spectral_norm(
                        forward, adjoint, log_every=log_every, **common
                    )
                details["seconds"] = time.perf_counter() - started
                step_timings[f"spectral_{name}"] = details["seconds"]
                estimator_report["estimates"][name] = details
                print(
                    f"[errors][spectral] estimate={name} complete value={value:.6e} "
                    f"iterations={details['iterations']} converged={details['converged']} "
                    f"seconds={details['seconds']:.3f}",
                    flush=True,
                )
                if stages:
                    stages.save(key, dict(value=value, details=details))
                return value

            factor_apply = lambda x: factors.matmat(x)
            factor_adjoint = lambda x: factors.apply(x, conjugate=True)
            inverse_apply = lambda x: factors.inverse_matmat(x)
            inverse_adjoint = lambda x: factors.apply(x, conjugate=True, inverse=True)
            operator_apply = lambda x: _apply(operator, x)
            operator_adjoint = lambda x: _adjoint_apply(operator, x)
            # Left/right diagnostics use the forward and conjugate-transpose
            # paths explicitly.  This replaces the old max-over-probes
            # application diagnostics with reproducible 2-norm estimates.
            factor_error_left = lambda x: factor_apply(x) - operator_apply(x)
            factor_error_left_adjoint = lambda x: factor_adjoint(x) - operator_adjoint(x)
            factor_error_right = lambda x: factor_adjoint(x) - operator_adjoint(x)
            factor_error_right_adjoint = lambda x: factor_apply(x) - operator_apply(x)
            inverse_error_left = lambda x: inverse_apply(operator_apply(x)) - x
            inverse_error_left_adjoint = lambda x: operator_adjoint(inverse_adjoint(x)) - x
            inverse_error_right = lambda x: operator_apply(inverse_apply(x)) - x
            inverse_error_right_adjoint = lambda x: inverse_adjoint(operator_adjoint(x)) - x

            norm_a = estimate("target_operator", operator_apply, operator_adjoint, 1)
            factor_error_left_norm = estimate(
                "factor_error_left", factor_error_left, factor_error_left_adjoint, 2
            )
            factor_error_right_norm = estimate(
                "factor_error_right", factor_error_right, factor_error_right_adjoint, 3
            )
            inverse_error_left_norm = estimate(
                "inverse_error_left", inverse_error_left, inverse_error_left_adjoint, 4
            )
            inverse_error_right_norm = estimate(
                "inverse_error_right", inverse_error_right, inverse_error_right_adjoint, 5
            )
            norm_factor = estimate("rsrs_operator", factor_apply, factor_adjoint, 6)
            norm_inverse = estimate("rsrs_inverse", inverse_apply, inverse_adjoint, 7)
            metrics.update(
                {
                    "norm_a_2": norm_a,
                    "norm_factor_error_left_2": factor_error_left_norm,
                    "norm_factor_error_right_2": factor_error_right_norm,
                    "factor_relative_left_2": factor_error_left_norm / max(norm_a, np.finfo(float).tiny),
                    "factor_relative_right_2": factor_error_right_norm / max(norm_a, np.finfo(float).tiny),
                    "inverse_error_left_2": inverse_error_left_norm,
                    "inverse_error_right_2": inverse_error_right_norm,
                    "norm_rsrs_2": norm_factor,
                    "norm_rsrs_inverse_2": norm_inverse,
                    "condition_rsrs_estimate_2": norm_factor * norm_inverse,
                    "condition_target_via_rsrs_estimate_2": norm_a * norm_inverse,
                }
            )
            for name in (
                "norm_a_2",
                "norm_factor_error_left_2",
                "norm_factor_error_right_2",
                "factor_relative_left_2",
                "factor_relative_right_2",
                "inverse_error_left_2",
                "inverse_error_right_2",
                "norm_rsrs_2",
                "norm_rsrs_inverse_2",
                "condition_rsrs_estimate_2",
                "condition_target_via_rsrs_estimate_2",
            ):
                emit_result(name, metrics[name])
    if "condition_rsrs_estimate_2" in metrics:
        metrics["cond_rsrs_estimate"] = metrics["condition_rsrs_estimate_2"]
    estimator_report["error_probes"] = probes
    estimator_report["error_seed"] = seed
    estimator_report["frobenius_batches"] = (probes + width - 1) // width
    estimator_report["error_batch_size"] = width
    estimator_report["frobenius_probe_covariance_normalized"] = True
    estimator_report["step_timings_seconds"] = step_timings
    return metrics, estimator_report


def run_rsrs(
    cache: SampleCache | Path,
    options: Mapping[str, Any] | Any,
    *,
    output: Path,
    error_probes: int = 30,
    error_batch_size: int | None = None,
    error_seed: int = 1701,
    points: np.ndarray | Path | None = None,
    gmres_options: Mapping[str, Any] | None = None,
    operator_spec: Mapping[str, Any] | None = None,
    sampling_operator_spec: Mapping[str, Any] | None = None,
    spectral_options: Mapping[str, Any] | None = None,
    historical_options: Mapping[str, Any] | None = None,
    execution_options: Mapping[str, Any] | None = None,
    environment_options: Mapping[str, Any] | None = None,
    case_definition: Mapping[str, Any] | None = None,
    case_fingerprint: str | None = None,
    catalog_path: Path | None = None,
    sample_limit: int | None = None,
    operator: Any | None = None,
    sampling_operator: Any | None = None,
    assembly_accounting: Mapping[str, Any] | None = None,
    sampling_report: Mapping[str, Any] | None = None,
    timing_options: Mapping[str, Any] | None = None,
    sample_use: str = "full_cache",
    sampling_policy: str = "fixed_then_extend",
    resume: bool = False,
    case_started: float | None = None,
) -> RsrsRunResult:
    from bempp_rsrs import (
        RsrsSessionC32,
        RsrsSessionC64,
        RsrsSessionF32,
        RsrsSessionF64,
    )
    from so_kernels import create_operator

    cache = cache if isinstance(cache, SampleCache) else SampleCache(Path(cache))
    manifest = cache.manifest
    cached_operator_spec = manifest.get("operator")
    if operator_spec is None and cached_operator_spec is None:
        raise ValueError(
            "legacy sample caches do not identify their physical operator; "
            "provide operator/operator_parameters in the experiment JSON"
        )
    target_operator_spec = dict(operator_spec or cached_operator_spec)
    reported_sampling_operator_spec = dict(
        sampling_operator_spec or cached_operator_spec or target_operator_spec
    )
    if points is None:
        cached_points = cache.path / "points.npy"
        if cached_points.is_file():
            points = np.load(cached_points)
        else:
            geometry_operator = sampling_operator
            if geometry_operator is None:
                geometry_operator = create_operator(reported_sampling_operator_spec)
            coordinates = getattr(geometry_operator, "points", None)
            points = None if coordinates is None else np.array(coordinates, copy=True)
            del geometry_operator, coordinates
    elif isinstance(points, Path):
        points = np.load(points)
    if points is None:
        raise ValueError(
            "RSRS requires point coordinates; expose operator.points, save points.npy "
            "with the cache, or pass points explicitly"
        )
    native_options, options = _native_rsrs_configuration(dict(options))
    native_options.setdefault("sampling", {})["sample_use"] = sample_use
    # Initialise RSRS before a backend operator whenever cached points are
    # available.  Bempp-rs and RSRS both use MPI internally, and constructing
    # the operator first can leave the second extension unable to initialise
    # its MPI datatype state in the same Python process.
    dtype = np.dtype(manifest["dtype"])
    session_type = {
        np.dtype(np.float32): RsrsSessionF32,
        np.dtype(np.float64): RsrsSessionF64,
        np.dtype(np.complex64): RsrsSessionC32,
        np.dtype(np.complex128): RsrsSessionC64,
    }.get(dtype)
    if session_type is None:
        raise TypeError(
            "sample caches must use float32, float64, complex64, or complex128; "
            f"got {dtype}"
        )
    native_session_options = dict(native_options)
    native_session_options.pop("planner_backend", None)
    if isinstance(native_session_options.get("tree"), Mapping):
        native_session_options["tree"] = {
            key: value for key, value in native_session_options["tree"].items()
            if key not in {"planner_backend", "backend"}
        }
    planning_started = time.perf_counter()
    session = session_type(points, json.dumps(native_session_options))
    planning_seconds = time.perf_counter() - planning_started
    available_sample_count = int(manifest["sample_count"])
    if sample_limit is not None:
        sample_limit = int(sample_limit)
        if sample_limit < 1:
            raise ValueError("sampling.load_count must be positive")
        if sample_limit > available_sample_count:
            raise ValueError(
                f"sampling.load_count={sample_limit} exceeds cache row count "
                f"{available_sample_count}"
            )
    loaded_sample_count = min(available_sample_count, sample_limit or available_sample_count)
    planner_backend = str(native_options.get("planner_backend", "bempp")).lower()
    if planner_backend in {"tetraleaf", "tetra", "tetraleaf_octree"}:
        from bempp_rsrs import sample_plan
        preflight_plan = sample_plan(points, native_options, requested_rows=loaded_sample_count)
        required_sample_count = int(preflight_plan["required_rows"])
    else:
        required_sample_count = int(session.required_sample_rows)
    rank_mode = str(
        dict(native_options.get("rank", native_options.get("rank_selection", {}))).get(
            "type", "tolerance"
        )
    ).lower()
    if sample_use == "level_budget" and rank_mode == "fixed":
        selected_prefix = required_sample_count
        if sample_limit is not None:
            selected_prefix = min(selected_prefix, sample_limit)
        if selected_prefix > available_sample_count:
            raise RuntimeError(
                f"RSRS requires {selected_prefix} sample rows but the cache has "
                f"{available_sample_count} committed rows"
            )
        loaded_sample_count = selected_prefix
    if rank_mode == "fixed":
        preflight = "sufficient" if loaded_sample_count >= required_sample_count else "insufficient"
        print(
            "[experiment] fixed-rank sample preflight "
            f"required={required_sample_count} selected={loaded_sample_count} decision={preflight}",
            flush=True,
        )
    else:
        print(
            "[experiment] tolerance-rank sample preflight "
            f"selected={loaded_sample_count} decision=runtime_check",
            flush=True,
        )
    print(
        f"[experiment] selecting raw sample prefix cache={cache.path} "
        f"available={available_sample_count} selected={loaded_sample_count}",
        flush=True,
    )
    execution = dict(execution_options or {})
    factorization_only = execution.pop("factorization_only", False)
    if not isinstance(factorization_only, bool):
        raise ValueError("execution.factorization_only must be a boolean")
    sample_handoff_mode = str(execution.pop("sample_handoff", "auto")).lower()
    if sample_handoff_mode not in {"auto", "arrays", "sketches", "hdf5"}:
        raise ValueError("execution.sample_handoff must be auto, arrays, sketches, or hdf5")
    hdf5_path = cache.hdf5_path
    if sample_handoff_mode == "auto" and hdf5_path is not None:
        sample_handoff_mode = "hdf5"
    if sample_handoff_mode == "hdf5" and hdf5_path is None:
        raise ValueError("execution.sample_handoff=hdf5 requires cache/samples.h5")
    if sample_handoff_mode == "hdf5" and not hasattr(session, "factorize_hdf5"):
        raise RuntimeError(
            "the installed RSRS extension lacks HDF5 support; rebuild it with "
            "the hdf5-store feature or use execution.sample_handoff=sketches"
        )
    sketch_inputs = None
    cache_read_started = time.perf_counter()
    if sample_handoff_mode in {"auto", "sketches"}:
        try:
            sketch_inputs = cache.sketch_inputs(max_rows=loaded_sample_count)
        except (ValueError, KeyError):
            if sample_handoff_mode == "sketches":
                raise
    if sketch_inputs is not None:
        sample_handoff_mode = "sketches"
        print("[experiment] using sketch-only native handoff; test rows regenerate in Rust", flush=True)
    elif sample_handoff_mode == "hdf5":
        print(
            f"[experiment] using compact HDF5 handoff cache={hdf5_path}; "
            "native working samples will be compacted by level",
            flush=True,
        )
    else:
        sample_handoff_mode = "arrays"
        samples = cache.sample_bundle(max_rows=loaded_sample_count)
    sample_cache_read_seconds = time.perf_counter() - cache_read_started
    # RSRS factorization deliberately uses one BLAS thread.  Rayon owns the
    # parallelism here; BLAS thread counts are process-global on most
    # backends, so calibrated per-factorization values can oversubscribe or
    # race with the per-level Rayon pools.  Keep accepting the old options so
    # existing case JSON remains readable, but do not apply calibration.
    requested_blas_threads = int(execution.pop("factorization_blas_threads", 1))
    if requested_blas_threads != 1:
        print(
            "[experiment] ignoring factorization_blas_threads="
            f"{requested_blas_threads}; RSRS factorization uses BLAS=1",
            flush=True,
        )
    factorization_blas_threads = 1
    deprecated_thread_policy = str(
        execution.pop("factorization_thread_policy", "fixed")
    ).lower()
    for deprecated_key in (
        "calibration_profile",
        "calibration_kernel",
        "calibration_size",
        "allow_unverified_backend",
    ):
        execution.pop(deprecated_key, None)
    if deprecated_thread_policy != "fixed":
        print(
            "[experiment] ignoring factorization_thread_policy="
            f"{deprecated_thread_policy!r}; RSRS factorization uses fixed BLAS=1",
            flush=True,
        )
    factorization_openmp_threads = int(
        execution.pop("factorization_openmp_threads", 1)
    )
    rsrs_apply_blas_threads = int(execution.pop("rsrs_apply_blas_threads", 1))
    rsrs_apply_openmp_threads = int(
        execution.pop("rsrs_apply_openmp_threads", 1)
    )
    apply_commit_policy = execution.pop('apply_commit_policy', 'serial')
    if apply_commit_policy != 'serial':
        import bempp_rsrs
        supported = getattr(bempp_rsrs, 'application_commit_policies', lambda: ['serial'])()
        if apply_commit_policy not in supported:
            raise ValueError('application commit policy requires the newer native RSRS build')
    factor_snapshot_format = execution.pop('factor_snapshot_format', 'json')
    if factor_snapshot_format == 'segments':
        import bempp_rsrs
        supported = getattr(bempp_rsrs, 'factor_snapshot_formats', lambda: ['json'])()
        if factor_snapshot_format not in supported:
            raise ValueError('segmented factor snapshots require the newer native RSRS build')
    hdf5_working_directory = execution.pop("working_directory", None)
    hdf5_memory_budget_bytes = execution.pop("workspace_memory_bytes", None)
    hdf5_block_columns = execution.pop("workspace_block_columns", None)
    checkpoint_directory = execution.pop("checkpoint_directory", None)
    profile_memory = execution.pop("profile_memory", checkpoint_directory is not None)
    if not isinstance(profile_memory, bool):
        raise ValueError("execution.profile_memory must be a boolean")
    factor_case = case_fingerprint
    if checkpoint_directory is not None and not factor_case:
        # Direct run_rsrs callers may omit a frozen case. Dimension alone
        # cannot identify a factor across operators or different ID settings.
        identity = _without_workspace_settings({"rsrs": native_options})
        identity.update({
            "operator": reported_sampling_operator_spec,
            "cache": str(cache.path.resolve()),
            "cache_fingerprint": manifest.get("fingerprint"),
            "recipe": manifest.get("test_generator"),
            "sample_count": loaded_sample_count, "dtype": dtype.str,
            "points": hashlib.sha256(np.ascontiguousarray(points, dtype="<f8")).hexdigest(),
        })
        factor_case = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    checkpoint_case = execution.pop("checkpoint_case", factor_case or "unidentified")
    checkpoint_resume = bool(execution.pop("checkpoint_resume", True))
    checkpoint_frequency = str(execution.pop("checkpoint_frequency", "level")).lower()
    checkpoint_retention = execution.pop("checkpoint_retention", None)
    if checkpoint_retention is not None:
        checkpoint_retention = int(checkpoint_retention)
        if checkpoint_retention <= 0:
            raise ValueError("checkpoint_retention must be positive or null")
    if checkpoint_frequency not in {"level", "final"}:
        raise ValueError("checkpoint_frequency must be 'level' or 'final'")
    if checkpoint_directory is not None and hdf5_working_directory is None:
        hdf5_working_directory = str(
            Path(checkpoint_directory).expanduser() / "workspace"
        )
    environment_options = dict(environment_options or {})
    target_openmp_value = execution.pop(
        "target_openmp_threads", environment_options.get("OMP_NUM_THREADS")
    )
    target_numba_value = execution.pop(
        "target_numba_threads",
        environment_options.get("NUMBA_NUM_THREADS", target_openmp_value),
    )
    target_openmp_threads = (
        None if target_openmp_value is None else int(target_openmp_value)
    )
    target_numba_threads = (
        None if target_numba_value is None else int(target_numba_value)
    )
    thread_counts = (
        factorization_blas_threads,
        factorization_openmp_threads,
        rsrs_apply_blas_threads,
        rsrs_apply_openmp_threads,
    )
    if any(value < 1 for value in thread_counts):
        raise ValueError("RSRS nested thread counts must be positive")
    if target_openmp_threads is not None and target_openmp_threads < 1:
        raise ValueError("target_openmp_threads must be positive")
    if target_numba_threads is not None and target_numba_threads < 1:
        raise ValueError("target_numba_threads must be positive")
    if execution:
        raise ValueError(f"unknown execution options: {sorted(execution)}")
    print(
        "[experiment] starting RSRS factorization "
        f"rayon_threads={options.threads.factorization_threads} "
        f"blas_threads={factorization_blas_threads} "
        f"openmp_threads={factorization_openmp_threads}",
        flush=True,
    )
    started = time.perf_counter()
    sample_handoff_seconds = None
    sample_cleanup_seconds = None
    factorization_only_seconds = None
    factor_snapshot_path = None
    factor_snapshot_restored = False
    native_factorization_call_seconds = None
    factor_snapshot_write_seconds = 0.0
    level_resume = None
    runtime_logging = bool(dict(timing_options or {}).get("runtime_logging", True))
    try:
        # RSRS owns its Rayon pool through ``factorization_threads``. Limit
        # BLAS/OpenMP libraries only for this section, then restore their
        # process settings before target-operator errors and GMRES begin.
        with _native_runtime_logging(runtime_logging):
            with _native_checkpointing(
                checkpoint_directory if checkpoint_frequency == "level" else None,
                checkpoint_case,
                profile_memory=profile_memory,
            ):
                with threadpool_limits(
                    limits=factorization_blas_threads, user_api="blas"
                ), threadpool_limits(
                    limits=factorization_openmp_threads, user_api="openmp"
                ):
                    handoff_started = time.perf_counter()
                    native_call_started = time.perf_counter()
                    if checkpoint_directory is not None:
                        factor_snapshot_path = (
                            Path(checkpoint_directory).expanduser() / "factor_snapshot.json"
                        )
                    factor_snapshot_meta_path = (
                        None
                        if factor_snapshot_path is None
                        else factor_snapshot_path.with_suffix(".meta.json")
                    )
                    snapshot_is_compatible = False
                    if (
                        checkpoint_resume
                        and factor_snapshot_path is not None
                        and factor_snapshot_path.exists()
                        and factor_snapshot_meta_path is not None
                        and factor_snapshot_meta_path.exists()
                    ):
                        try:
                            metadata = json.loads(
                                factor_snapshot_meta_path.read_text()
                            )
                            snapshot_is_compatible = (
                                metadata.get("case_fingerprint") == factor_case
                                and metadata.get("dtype", dtype.str) == dtype.str
                                and int(metadata.get("dimension", -1))
                                == int(session.dimension)
                            )
                        except (OSError, ValueError, TypeError, json.JSONDecodeError):
                            snapshot_is_compatible = False
                        if snapshot_is_compatible and metadata.get("sha256") != _file_digest(factor_snapshot_path):
                            raise ValueError(f"factor snapshot checksum mismatch: {factor_snapshot_path}")
                    if (
                        checkpoint_resume
                        and factor_snapshot_path is not None
                        and factor_snapshot_path.exists()
                        and snapshot_is_compatible
                        and hasattr(session, "load_factor_snapshot")
                    ):
                        print(
                            "[experiment] restoring completed RSRS factor snapshot "
                            f"path={factor_snapshot_path}",
                            flush=True,
                        )
                        factors = session.load_factor_snapshot(factor_snapshot_path)
                        factor_snapshot_restored = True
                    elif sample_handoff_mode == "sketches":
                        factors = session.factorize_sketches(
                            sketch_inputs["y_sketch"],
                            sketch_inputs["y_seed"],
                            sketch_inputs["z_sketch"],
                            sketch_inputs["z_seed"] if sketch_inputs["z_sketch"] is not None else None,
                            sketch_inputs["z_adjoint"],
                            **sketch_inputs["recipe"],
                        )
                    elif sample_handoff_mode == "hdf5":
                        resume_current_path = None
                        resume_factor_snapshot = None
                        resume_next_level = None
                        if checkpoint_resume and checkpoint_directory is not None:
                            checkpoint_path = Path(checkpoint_directory).expanduser() / "checkpoint.json"
                            if checkpoint_path.exists():
                                try:
                                    checkpoint = json.loads(checkpoint_path.read_text())
                                    generation = checkpoint.get("workspace_generation")
                                    completed_level = checkpoint.get("completed_level")
                                    if (checkpoint.get("case_fingerprint") == checkpoint_case
                                            and checkpoint.get("dimension") == session.dimension
                                            and generation is not None and completed_level is not None):
                                        candidate = (
                                            Path(hdf5_working_directory)
                                            / f"checkpoint_level_{int(completed_level)}_generation_{int(generation)}.h5"
                                        )
                                        published = checkpoint.get("workspace")
                                        if published and Path(published).is_file():
                                            candidate = Path(published)
                                        elif not candidate.is_file() and case_definition is not None:
                                            frozen = json.loads((output / "case_definition.json").read_text())
                                            previous = frozen.get("execution", {}).get("working_directory")
                                            if previous:
                                                candidate = Path(previous) / candidate.name
                                        factor_candidate = checkpoint.get("factor_snapshot")
                                        if candidate.exists() and factor_candidate and Path(factor_candidate).exists():
                                            level_resume = {key: checkpoint.get(key) for key in (
                                                "completed_level", "next_level", "factorization_seconds",
                                                "workspace_generation", "consumed_y_rows",
                                            )}
                                            resume_current_path = str(candidate)
                                            resume_factor_snapshot = str(factor_candidate)
                                            resume_next_level = int(checkpoint.get("next_level", 0))
                                            print(
                                                "[experiment] resuming native RSRS from checkpoint "
                                                f"completed_level={completed_level} next_plan_position={resume_next_level} workspace={candidate}",
                                                flush=True,
                                            )
                                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                                    pass
                        factors = session.factorize_hdf5(
                            str(hdf5_path),
                            quick_validate=True,
                            working_directory=hdf5_working_directory,
                            memory_budget_bytes=hdf5_memory_budget_bytes,
                            block_columns=hdf5_block_columns,
                            resume_current_path=resume_current_path,
                            resume_factor_snapshot=resume_factor_snapshot,
                            resume_next_level=resume_next_level,
                            rows=loaded_sample_count,
                            checkpoint_retention=checkpoint_retention,
                        )
                    else:
                        factors = session.factorize_bundle(samples)
                    native_factorization_call_seconds = time.perf_counter() - native_call_started
                    if (
                        not factor_snapshot_restored
                        and factor_snapshot_path is not None
                        and hasattr(factors, "save_snapshot")
                    ):
                        factor_snapshot_write_started = time.perf_counter()
                        factor_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                        factors.save_snapshot(factor_snapshot_path)
                        if factor_snapshot_meta_path is not None:
                            temporary_meta = factor_snapshot_meta_path.with_suffix(".tmp")
                            temporary_meta.write_text(
                                json.dumps(
                                    {
                                        "case_fingerprint": factor_case,
                                        "dtype": dtype.str,
                                        "dimension": int(session.dimension),
                                        "sha256": _file_digest(factor_snapshot_path),
                                        "created_utc": datetime.now(timezone.utc).isoformat(),
                                    },
                                    indent=2,
                                )
                                + "\n"
                            )
                            temporary_meta.replace(factor_snapshot_meta_path)
                        print(
                            "[experiment] saved RSRS factor snapshot "
                            f"path={factor_snapshot_path}",
                            flush=True,
                        )
                        factor_snapshot_write_seconds = time.perf_counter() - factor_snapshot_write_started
                    factorization_only_seconds = time.perf_counter() - handoff_started
                    sample_handoff_seconds = factorization_only_seconds

                    cleanup_started = time.perf_counter()
                    if sample_handoff_mode == "arrays":
                        del samples
                    gc.collect()
                    sample_cleanup_seconds = time.perf_counter() - cleanup_started
                    print(
                        "[experiment] native sample handoff/factorization complete; released Python buffers "
                        f"handoff_seconds={sample_handoff_seconds:.3f} "
                        f"cleanup_seconds={sample_cleanup_seconds:.3f}",
                        flush=True,
                    )

    except RuntimeError as error:
        if "sample" not in str(error).lower():
            raise
        request = _parse_sample_request(
            str(error), available=available_sample_count, selected=loaded_sample_count
        )
        print(
            "[experiment] RSRS stopped: insufficient samples "
            f"request={request}",
            flush=True,
        )
        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "insufficient_samples",
            "cache": str(cache.path),
            "sample_request": request,
            "factorization_seconds": time.perf_counter() - started,
            "sample_handoff_seconds": sample_handoff_seconds,
            "sample_cleanup_seconds": sample_cleanup_seconds,
            "factorization_only_seconds": factorization_only_seconds,
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "rsrs_report.json").write_text(json.dumps(report, indent=2) + "\n")
        attempts = output / "factorization_attempts"
        attempts.mkdir(exist_ok=True)
        report["planning_seconds"] = planning_seconds
        report["sample_cache_read_seconds"] = sample_cache_read_seconds
        (attempts / f"insufficient-{time.time_ns()}.json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    factorization_finished = time.perf_counter()
    factorization_seconds = factorization_finished - started
    print(
        "[experiment] RSRS factorization complete "
        f"total_seconds={factorization_seconds:.3f} "
        f"factorization_only_seconds={factorization_only_seconds:.3f}",
        flush=True,
    )
    diagnostic_factors = _SingleBlasRsrsFactors(
        factors,
        dimension=session.dimension,
        dtype=dtype,
        blas_threads=rsrs_apply_blas_threads,
        openmp_threads=rsrs_apply_openmp_threads,
    )
    gmres_configuration = dict(gmres_options or {})
    spectral_configuration = dict(spectral_options or {})
    historical_configuration = dict(historical_options or {})
    native_rsrs_report = json.loads(factors.report_json)
    checkpoint_artifacts = _checkpoint_artifacts(
        None
        if checkpoint_directory is None
        else (
            Path(checkpoint_directory).expanduser()
            if Path(checkpoint_directory).expanduser().suffix == ".json"
            else Path(checkpoint_directory).expanduser() / "checkpoint.json"
        )
    )
    # Keep the historical top-level aliases while exposing the richer native
    # statistics.  Existing catalog/plotting consumers use ``active_samples``.
    # Older native reports called this field ``active_samples`` while the
    # modular report uses ``maximum_sample_rows_used``.  Some valid
    # sketch-only runs omit the aggregate maximum (or report zero after all
    # rows have been folded into the hierarchy), so retain the selected cache
    # prefix as the conservative compatibility value rather than exposing a
    # misleading zero to catalogue/plotting consumers.
    selected_sample_count = loaded_sample_count
    loaded_sample_count = int(native_rsrs_report.get("used_sample_rows", selected_sample_count))
    native_rsrs_report["active_samples"] = max(
        int(native_rsrs_report.get("active_samples", 0)),
        int(native_rsrs_report.get("max_active_samples_used", 0)),
        int(native_rsrs_report.get("maximum_sample_rows_used", 0)),
    ) or loaded_sample_count
    native_rsrs_report.setdefault(
        "available_samples",
        native_rsrs_report.get("available_sample_rows", available_sample_count),
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "case_fingerprint": case_fingerprint,
        "status": "factorization_complete",
        "completed_stages": ["factorization"],
        "cache": str(cache.path),
        "operator": target_operator_spec,
        "sampling_operator": reported_sampling_operator_spec,
        "assembly": dict(assembly_accounting or {}),
        # The modular RSRS binding intentionally keeps factor metadata in
        # ``report_json`` rather than exposing duplicate Python properties.
        # Session/dtype are already authoritative here, so do not require the
        # richer legacy factor wrapper API.
        "dimension": int(session.dimension),
        "dtype": str(dtype),
        "sample_count": loaded_sample_count,
        "selected_sample_count": selected_sample_count,
        "points_sha256": hashlib.sha256(np.ascontiguousarray(points, dtype="<f8")).hexdigest(),
        "available_sample_count": available_sample_count,
        "sample_use": sample_use,
        "sampling_policy": sampling_policy,
        "level_sample_rows": None,
        "configuration": native_options,
        "diagnostics_configuration": {
            "error_probes": error_probes,
            "error_batch_size": error_batch_size,
            "error_seed": error_seed,
            "gmres": gmres_configuration,
            "spectral": spectral_configuration,
            "historical_errors": historical_configuration,
            "timing": dict(timing_options or {}),
        },
        "execution": {
            "factorization_thread_policy": "fixed_blas_one",
            "factorization_only": factorization_only,
            "profile_memory": profile_memory,
            "calibration": {
                "policy": "disabled_for_rsrs_factorization",
                "applied": False,
            },
            "factorization_blas_threads": factorization_blas_threads,
            "factorization_openmp_threads": factorization_openmp_threads,
            "rsrs_apply_blas_threads": rsrs_apply_blas_threads,
            "rsrs_apply_openmp_threads": rsrs_apply_openmp_threads,
            "target_openmp_threads": target_openmp_threads,
            "target_numba_threads": target_numba_threads,
            "sample_handoff": sample_handoff_mode,
            "checkpoint_frequency": checkpoint_frequency,
            "factor_snapshot_format": factor_snapshot_format,
            "apply_commit_policy": apply_commit_policy,
            "factor_snapshot": None
            if factor_snapshot_path is None
            else str(factor_snapshot_path),
            "factor_snapshot_restored": factor_snapshot_restored,
            "resumed_from_level_checkpoint": level_resume,
            "checkpoint_artifacts": checkpoint_artifacts,
        },
        "rsrs": native_rsrs_report,
        "timings_seconds": {
            # Retain the original aggregate field for report compatibility.
            "factorization": factorization_seconds,
            "sample_handoff": sample_handoff_seconds,
            "sample_cleanup": sample_cleanup_seconds,
            "factorization_only": factorization_only_seconds,
            "planning": planning_seconds,
            "sample_cache_read": sample_cache_read_seconds,
            "native_factorization_call": native_factorization_call_seconds,
            "factor_snapshot_write": factor_snapshot_write_seconds,
        },
    }
    # Keep a compact rank summary in the combined report as well as the
    # dedicated ``rank_report.json`` file.  The native binding deliberately
    # stores the detailed per-level data under ``statistics``; exposing this
    # summary at ``rsrs.ranks`` preserves the historical report contract and
    # lets catalog/plot consumers inspect rank information without opening a
    # second file.
    rank_report = _rank_report(report)
    failed_attempts = []
    for path in sorted((output / "factorization_attempts").glob("insufficient-*.json")):
        entry = json.loads(path.read_text())
        failed_attempts.append({"path": str(path), **entry})
    failed_seconds = sum(float(entry["factorization_seconds"]) for entry in failed_attempts)
    report["failed_factorization_attempts"] = failed_attempts
    report["timings_seconds"]["factorization_failed_attempts"] = failed_seconds
    report["timings_seconds"]["factorization_including_failed_attempts"] = factorization_seconds + failed_seconds
    if rank_report is not None:
        report["rsrs"]["ranks"] = rank_report["summary"]
    _print_rsrs_runtime_statistics(report)

    # Rust owns only the factors at this point. Drop the sampling handoff,
    # native tree and Python references before constructing the target operator.
    if operator is None and target_operator_spec == reported_sampling_operator_spec:
        operator = sampling_operator
    del sketch_inputs, session, sampling_operator
    gc.collect()
    if case_started is not None:
        early_target = (assembly_accounting or {}).get("target", {}).get("counted_seconds", 0.0)
        report["timings_seconds"]["preconditioner_setup"] = factorization_finished - case_started - early_target
    _write_report_files(output, report)
    if case_definition is not None and catalog_path is not None:
        update_catalog(catalog_path, case_definition, report)
    return _finish_factorized_case(
        diagnostic_factors, report, output, case_definition, catalog_path,
        operator=operator, points=points, sampling_report=sampling_report, resume=resume,
    )


def _finish_factorized_case(diagnostic_factors, report, output, case_definition,
                            catalog_path, *, operator=None, points=None, sampling_report=None, resume=False):
    definition_execution = (case_definition or {}).get("execution", {})
    factorization_only = (bool(definition_execution.get("factorization_only", False))
                          if case_definition is not None
                          else bool(report["execution"].get("factorization_only", False)))
    report["execution"]["factorization_only"] = factorization_only
    if factorization_only:
        print("[experiment] factorisation benchmark complete; target assembly and diagnostics deferred", flush=True)
        return RsrsRunResult(diagnostic_factors, report)
    from so_kernels import create_operator

    execution = report["execution"]
    target_openmp_threads = execution["target_openmp_threads"]
    target_numba_threads = execution["target_numba_threads"]
    rsrs_apply_blas_threads = execution["rsrs_apply_blas_threads"]
    target_operator_spec = report["operator"]
    reported_sampling_operator_spec = report["sampling_operator"]
    assembly_accounting = report["assembly"]
    config = report["diagnostics_configuration"]
    from .conditioning import condition_configuration
    diagnostic_definition = (case_definition or {}).get("diagnostics", config)
    condition_options = condition_configuration(diagnostic_definition.get("target_condition"))
    config["target_condition"] = condition_options
    gmres_configuration = config["gmres"]
    spectral_options = config["spectral"]
    historical_options = config["historical_errors"]
    error_probes, error_seed = config["error_probes"], config["error_seed"]
    case_fingerprint = report["case_fingerprint"]
    stages = _StageFiles(output, case_fingerprint, resume) if case_fingerprint else None
    condition_pending = (condition_options["enabled"] and
                         (report.get("target_condition", {}).get("status") != "converged_estimate"
                          or report.get("target_condition", {}).get("configuration") != condition_options))
    condition_only = report["status"] == "complete" and condition_pending
    if report["status"] == "complete" and not condition_pending:
        return RsrsRunResult(diagnostic_factors, report)
    target_openmp_limiter = None
    if target_openmp_threads is not None:
        target_openmp_limiter = threadpool_limits(
            limits=target_openmp_threads, user_api="openmp"
        )
    if target_numba_threads is not None:
        try:
            import numba

            numba.set_num_threads(target_numba_threads)
        except ImportError:
            pass
    assembly_accounting = dict(assembly_accounting or {})
    if operator is None:
        print("[experiment] assembling target operator for diagnostics after factorization", flush=True)
        assembly_started = time.perf_counter()
        operator = create_operator(target_operator_spec)
        elapsed = time.perf_counter() - assembly_started
        assembly_accounting["target"] = dict(seconds=elapsed, counted_seconds=elapsed,
                                              unique_seconds=elapsed, constructed=True)
    expected_shape = (int(report["dimension"]), int(report["dimension"]))
    if tuple(operator.shape) != expected_shape:
        raise ValueError(
            f"target operator shape {operator.shape} does not match sampled "
            f"operator shape {expected_shape}"
        )
    target_points = getattr(operator, "points", None)
    if target_points is not None and report.get("points_sha256") and points is None:
        if hashlib.sha256(np.ascontiguousarray(target_points, dtype="<f8")).hexdigest() != report["points_sha256"]:
            raise ValueError("target geometry differs from the geometry used for the factor snapshot")
    if points is not None and target_points is not None:
        target_points = np.asarray(target_points)
        if target_points.shape != np.asarray(points).shape or not np.allclose(
            target_points, points, rtol=1.0e-12, atol=1.0e-13
        ):
            raise ValueError(
                "target and sampling operators do not use the same ordered geometry"
            )
    print(
        "[experiment] target operator threading "
        f"openmp_threads={target_openmp_threads or 'inherited'} "
        f"numba_threads={target_numba_threads or 'inherited'} "
        f"rayon_threads={os.environ.get('RAYON_NUM_THREADS', 'inherited')}",
        flush=True,
    )
    if "gmres" not in report["completed_stages"]:
        report["assembly"] = assembly_accounting

    def persist_report() -> None:
        _write_report_files(output, report)
        if case_definition is not None and case_fingerprint and catalog_path is not None:
            update_catalog(catalog_path, case_definition, report)

    def run_target_condition():
        if not condition_options["enabled"]:
            return
        from .conditioning import estimate_condition
        directory = output / "target_condition"
        directory.mkdir(exist_ok=True)
        identity = {"operator": report["operator"], "case_fingerprint": case_fingerprint}
        identity_path = directory / "operator.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("condition checkpoint operator differs from this case")
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        dimension = int(report["dimension"])
        target = LinearOperator((dimension, dimension), dtype=np.dtype(report["dtype"]),
                                matvec=lambda x: _apply(operator, x),
                                rmatvec=lambda x: _adjoint_apply(operator, x))
        inverse = LinearOperator((dimension, dimension), dtype=np.dtype(report["dtype"]),
                                 matvec=lambda x: diagnostic_factors.inverse_matvec(x),
                                 rmatvec=lambda x: diagnostic_factors.adjoint_matvec(x, inverse=True))
        print("[condition] estimating original target; RSRS is used only inside checked inverse solves", flush=True)
        started = time.perf_counter()
        options = {key: value for key, value in condition_options.items() if key not in ("enabled", "mode")}
        try:
            with threadpool_limits(limits=rsrs_apply_blas_threads, user_api="blas"):
                result = estimate_condition(target, inverse, directory, **options)
        except Exception:
            result_path = directory / "condition_report.json"
            report["target_condition"] = (json.loads(result_path.read_text()) if result_path.exists()
                                           else {"status": "failed"})
            persist_report()
            raise
        result["configuration"] = condition_options
        report["target_condition"] = result
        report["timings_seconds"]["target_condition"] = (
            report["timings_seconds"].get("target_condition", 0.) + time.perf_counter()-started)
        report.setdefault("timing_report", {})["target_condition"] = {
            "seconds": report["timings_seconds"]["target_condition"],
            "included_in_factorization": False, "included_in_break_even_setup": False,
        }
        if result["status"] == "converged_estimate":
            report["errors"]["condition_target_estimate_2"] = result["condition_2_estimate"]
        persist_report()

    if condition_only:
        try:
            run_target_condition()
        finally:
            if target_openmp_limiter is not None:
                target_openmp_limiter.restore_original_limits()
        return RsrsRunResult(diagnostic_factors, report)

    if "gmres" not in report["completed_stages"]:
        gmres_options = dict(gmres_configuration)
        print(
            "[experiment] starting early approximate-inverse and GMRES checks "
            f"rsrs_apply_rayon_threads={report['configuration'].get('threads', {}).get('rayon_threads', 1)} "
            f"rsrs_apply_blas_threads={rsrs_apply_blas_threads}",
            flush=True,
        )
        gmres_started = time.perf_counter()
        reuse_unpreconditioned = gmres_options.pop("reuse_unpreconditioned_from", None)
        gmres_result, solution_arrays = _gmres_report(
            operator,
            diagnostic_factors,
            mode=str(gmres_options.pop("mode", "none")),
            tolerance=float(gmres_options.pop("tolerance", 1.0e-7)),
            max_iterations=int(gmres_options.pop("max_iterations", 500)),
            restart=gmres_options.pop("restart", None),
            rhs_count=int(gmres_options.pop("rhs_count", 1)),
            rhs_source=str(gmres_options.pop("rhs_source", "operator")),
            seed=int(gmres_options.pop("seed", 1701)),
            log_every=int(gmres_options.pop("log_every", 1)),
            stages=stages,
        )
        if gmres_options:
            raise ValueError(f"unknown GMRES options: {sorted(gmres_options)}")
        if reuse_unpreconditioned:
            _reuse_unpreconditioned_solution(
                Path(reuse_unpreconditioned), solution_arrays
            )
            gmres_result["reused_unpreconditioned_from"] = str(reuse_unpreconditioned)
            shared_records = _load_shared_unpreconditioned_solves(
                Path(reuse_unpreconditioned)
            )
            if shared_records:
                gmres_result.setdefault("solves", {})["unpreconditioned"] = shared_records
                gmres_result["shared_unpreconditioned"] = True
                report["shared_unpreconditioned_gmres"] = {
                    "source": str(reuse_unpreconditioned),
                    "solves": {"unpreconditioned": shared_records},
                }
                print(
                    "[gmres][unpreconditioned] reused timing records "
                    f"rhs={len(shared_records)} source={Path(reuse_unpreconditioned).parent}",
                    flush=True,
                )
        solution_datasets = _write_solutions_h5(
            output,
            solution_arrays,
            metadata={
                "case_fingerprint": report["case_fingerprint"],
                "operator": target_operator_spec,
                "sampling_operator": reported_sampling_operator_spec,
                "gmres_configuration": gmres_configuration,
            },
        )
        if solution_datasets:
            gmres_result["solutions_file"] = "solutions.h5"
            gmres_result["solution_datasets"] = solution_datasets
        gmres_seconds = time.perf_counter() - gmres_started
        print(
            f"[experiment] approximate-inverse and GMRES checks complete "
            f"seconds={gmres_seconds:.3f}",
            flush=True,
        )
        report.update(
            {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "status": "solves_complete",
                "completed_stages": ["factorization", "gmres"],
                "gmres": gmres_result,
            }
        )
        report["timings_seconds"]["gmres"] = gmres_seconds
        if "preconditioner_setup" in report["timings_seconds"]:
            # This spans planning, sketch generation/extension, I/O and factorization.
            # Target assembly is also required by unpreconditioned GMRES.
            comparison = gmres_solve_comparison(
                gmres_result["solves"], int(gmres_configuration.get("rhs_count", 1)),
                report["timings_seconds"]["preconditioner_setup"],
            )
            gmres_result["solve_comparison"] = comparison
            print(f"[gmres][comparison] {json.dumps(comparison)}", flush=True)
        report["ram_break_even"] = build_ram_break_even(report)
        for name in ("ram_sampling_and_factorization", "ram_samples_ready"):
            print(f"[gmres][ram-comparison] scenario={name} "
                  f"{json.dumps(report['ram_break_even'][name])}", flush=True)
        persist_report()
        print(
            f"[experiment] progressive report saved stage=gmres output={output}",
            flush=True,
        )
        del solution_arrays
    else:
        print("[resume] reusing saved GMRES report and solutions; starting error diagnostics", flush=True)
    cost = stages.load("diagnostic_cost") if stages else None
    if cost is None:
        diagnostic_cost_estimate = _diagnostic_cost_estimate(
            operator, diagnostic_factors, seed=error_seed, probes=error_probes,
            spectral_options=spectral_options, historical_options=historical_options,
        )
        if stages:
            stages.save("diagnostic_cost", diagnostic_cost_estimate)
    else:
        diagnostic_cost_estimate, _ = cost
    print(
        "[experiment] starting remaining error diagnostics "
        f"rsrs_apply_rayon_threads={report['configuration'].get('threads', {}).get('rayon_threads', 1)} "
        f"rsrs_apply_blas_threads={rsrs_apply_blas_threads} "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'inherited')} "
        f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'inherited')} "
        f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', 'inherited')}",
        flush=True,
    )
    error_started = time.perf_counter()
    diagnostic_options = case_definition.get("diagnostics", {}) if case_definition is not None else config
    errors, error_estimation = _errors(
        operator,
        diagnostic_factors,
        stages=stages,
        seed=error_seed,
        probes=error_probes,
        batch_size=diagnostic_options.get("error_batch_size"),
        spectral_options=spectral_options,
        historical_options=historical_options,
    )
    errors["tot_num_samples"] = int(
        report["rsrs"].get("max_active_samples_used", report["rsrs"].get("active_samples", 0))
    )
    errors["max_active_samples_used"] = errors["tot_num_samples"]
    errors["loaded_sample_count"] = report["sample_count"]
    errors["residual_size"] = int(report["rsrs"].get("residual_size", 0))
    error_seconds = time.perf_counter() - error_started
    print(
        f"[errors][result] tot_num_samples={errors['tot_num_samples']}\n"
        f"[errors][result] loaded_sample_count={errors['loaded_sample_count']}\n"
        f"[errors][result] residual_size={errors['residual_size']}",
        flush=True,
    )
    print(
        f"[experiment] error diagnostics complete seconds={error_seconds:.3f}",
        flush=True,
    )
    report.update(
        {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "completed_stages": ["factorization", "gmres", "errors"],
            "errors": errors,
            "error_estimation": error_estimation,
            "diagnostic_cost_estimate": diagnostic_cost_estimate,
        }
    )
    report["timings_seconds"]["error_computation"] = error_seconds
    # Runs produce machine-readable timing data only. Plot generation is an
    # explicit post-processing action (`plot-timings`) so large bundles do not
    # spend time rendering figures or unexpectedly create plot files.
    timing_report = build_timing_report(
        report,
        sampling_report=sampling_report,
        assembly=report["assembly"],
    )
    report["timing_report"] = timing_report
    persist_report()
    try:
        run_target_condition()
    finally:
        if target_openmp_limiter is not None:
            target_openmp_limiter.restore_original_limits()
    return RsrsRunResult(diagnostic_factors, report)


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resume_report(output, fingerprint, catalog_path, *, reports_only):
    path = output / "rsrs_report.json"
    saved = None
    if path.is_file():
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            print(f"[resume] cannot read {path}: {error}; checking catalogue", flush=True)
    if saved is None and catalog_path.is_file():
        import sqlite3
        with sqlite3.connect(catalog_path) as connection:
            row = connection.execute(
                "SELECT report_json FROM experiments WHERE fingerprint=?", (fingerprint,)
            ).fetchone()
        if row:
            saved = json.loads(row[0])
    if not saved or saved.get("status") in {"started", "insufficient_samples"}:
        return None
    if saved.get("case_fingerprint") != fingerprint:
        raise ValueError(f"report fingerprint mismatch: {path}")
    stages = saved["completed_stages"]
    if "gmres" in stages and saved["gmres"]["mode"] != "none":
        try:
            _validate_saved_solutions(output, saved, fingerprint)
        except (OSError, KeyError, ValueError) as error:
            print(f"[resume] invalid GMRES artifacts: {error}; recovering individual solves", flush=True)
            if "factorization" not in stages:
                return None
            saved["status"] = "factorization_complete"
            saved["completed_stages"] = ["factorization"]
            for key in ("gmres", "errors", "error_estimation", "timing_report", "diagnostic_cost_estimate"):
                saved.pop(key, None)
    if saved["status"] == "complete" and reports_only:
        return saved
    if "factorization" in stages and not saved["execution"].get("factor_snapshot"):
        return None
    return saved


def _validate_saved_solutions(output, saved, fingerprint):
    import h5py
    gmres_report = saved["gmres"]
    solutions = output / gmres_report["solutions_file"]
    with h5py.File(solutions, "r") as handle:
        if json.loads(handle.attrs["case_fingerprint"]) != fingerprint:
            raise ValueError(f"GMRES solution fingerprint mismatch: {solutions}")
        settings = json.loads(handle.attrs["gmres_configuration"])
        count = int(settings.get("rhs_count", 1))
        mode = gmres_report["mode"]
        variants = ["unpreconditioned", "preconditioned"] if mode == "both" else [mode]
        datasets = gmres_report["solution_datasets"]
        for name in variants:
            if (name not in datasets or
                    [r["rhs"] for r in gmres_report["solves"][name]] != list(range(count))):
                raise ValueError(f"incomplete GMRES records for {name}: {solutions}")
        for name in dict.fromkeys(["rhs", *datasets]):
            data = handle[datasets[name]]
            if data.shape != (int(saved.get("dimension", handle["rhs"].shape[0])), count):
                raise ValueError(f"incompatible GMRES dataset {name}: {solutions}")
            if not all(np.isfinite(data[:, col]).all() for col in range(count)):
                raise ValueError(f"nonfinite GMRES dataset {name}: {solutions}")


def run_case(case: Mapping[str, Any], *, operator_cache: OperatorCache | None = None, reports_only: bool = False) -> RsrsRunResult | dict[str, Any]:
    """Execute one complete Python-owned experiment definition."""
    case_started = time.perf_counter()
    definition = dict(case)
    resume = definition.pop("resume", False)
    if not isinstance(resume, bool):
        raise ValueError("resume must be a boolean")
    environment = {
        str(key): str(value) for key, value in dict(definition.get("environment", {})).items()
    }
    execution = dict(definition.get("execution", {}))
    process_environment = _process_environment_for_rsrs(environment, execution)
    # OpenMP's thread-count control is task-local.  Calling omp_set_num_threads(1)
    # on Python's main thread does not constrain OpenMP regions entered later by
    # newly-created Rayon workers.  Keep their process-wide default serial and
    # raise the target operator to target_openmp_threads only on Python's main
    # thread after factorisation.  Sampling workers still receive the original
    # user environment below.
    # Apply backend thread settings before importing/constructing an operator.
    # ExaFMM/OpenMP, Numba and Rayon commonly initialise their global pools on
    # first import or first use, after which changing only os.environ is late.
    for key, value in process_environment.items():
        os.environ[key] = value
    from so_kernels import create_operator
    operator_cache = operator_cache or OperatorCache()

    operator_spec = dict(definition["operator"])
    sampling_operator_spec = dict(definition.get("sampling_operator", operator_spec))
    if sampling_operator_spec != operator_spec:
        operator_cache.release()
    output = Path(definition["output"])
    catalog_value = definition.get("catalog")
    catalog_path = Path(catalog_value) if catalog_value else default_catalog_path(output)
    definition["catalog"] = str(catalog_path)
    case_fingerprint = _write_case_definition(output, definition, resume=resume)
    if resume:
        saved = _resume_report(output, case_fingerprint, catalog_path, reports_only=reports_only)
        if saved is not None:
            if (saved["status"] == "complete" and reports_only) or "factorization" not in saved["completed_stages"]:
                _write_report_files(output, saved)
                update_catalog(catalog_path, definition, saved)
                return saved
            from bempp_rsrs import load_factor_snapshot
            snapshot = Path(saved["execution"]["factor_snapshot"])
            metadata = json.loads(snapshot.with_suffix(".meta.json").read_text())
            if (metadata["case_fingerprint"] != case_fingerprint or
                    metadata["dimension"] != saved["dimension"] or
                    metadata.get("dtype", np.dtype(saved["dtype"]).str) != np.dtype(saved["dtype"]).str):
                raise ValueError(f"incompatible factor snapshot metadata: {snapshot}")
            if metadata.get("sha256") and _file_digest(snapshot) != metadata["sha256"]:
                raise ValueError(f"factor snapshot checksum mismatch: {snapshot}")
            print(f"[resume] loading completed factors path={snapshot} "
                  f"stage={saved['status']} (no sample workspace required)", flush=True)
            _, options = _native_rsrs_configuration(dict(definition.get("rsrs", {})))
            factors = load_factor_snapshot(snapshot, dtype=saved["dtype"],
                                           dimension=saved["dimension"], apply_threads=options.threads.apply_threads)
            saved["execution"]["factor_snapshot_restored"] = True
            wrapped = _SingleBlasRsrsFactors(
                factors, dimension=saved["dimension"], dtype=saved["dtype"],
                blas_threads=saved["execution"]["rsrs_apply_blas_threads"],
                openmp_threads=saved["execution"]["rsrs_apply_openmp_threads"],
            )
            wrapped.report = saved["rsrs"]
            cache_report = Path(saved["cache"]) / "sampling_report.json"
            result = _finish_factorized_case(
                wrapped, saved, output, definition, catalog_path, resume=True,
                sampling_report=json.loads(cache_report.read_text()) if cache_report.is_file() else None,
            )
            update_catalog(catalog_path, definition, result.report)
            return result
        execution.setdefault("checkpoint_directory", str(output / "checkpoint"))
        execution["checkpoint_resume"] = True
    now = datetime.now(timezone.utc).isoformat()
    update_catalog(
        catalog_path,
        definition,
        {
            "case_fingerprint": case_fingerprint,
            "created_utc": now,
            "updated_utc": now,
            "status": "started",
            "completed_stages": [],
            "operator": operator_spec,
            "sampling_operator": sampling_operator_spec,
        },
    )
    diagnostics = dict(definition.get("diagnostics", {}))
    gmres_options = dict(diagnostics.pop("gmres", {}))
    spectral_options = dict(diagnostics.pop("spectral", {}))
    historical_options = dict(diagnostics.pop("historical_errors", {}))
    from .conditioning import condition_configuration
    condition_configuration(diagnostics.pop("target_condition", None))
    timing_options = dict(diagnostics.pop("timing", {}))
    validate_ram_costs(timing_options.get("ram_costs"))
    # These are top-level diagnostic controls retained for compatibility with
    # generated JSON cases and the command-line interface.
    error_batch_size = diagnostics.pop("error_batch_size", None)
    error_probes = int(diagnostics.pop("error_probes", 30))
    error_seed = int(diagnostics.pop("error_seed", 1701))
    if diagnostics:
        raise ValueError(f"unknown diagnostics options: {sorted(diagnostics)}")
    gmres_mode = str(gmres_options.get("mode", "none"))
    if gmres_mode == "unpreconditioned":
        operator, assembly_seconds, constructed = operator_cache.get_timed(
            operator_spec, create_operator
        )
        gmres_result, solution_arrays = _gmres_report(
            operator,
            None,
            mode=gmres_mode,
            tolerance=float(gmres_options.get("tolerance", 1.0e-7)),
            max_iterations=int(gmres_options.get("max_iterations", 500)),
            restart=gmres_options.get("restart"),
            rhs_count=int(gmres_options.get("rhs_count", 1)),
            rhs_source=str(gmres_options.get("rhs_source", "operator")),
            seed=int(gmres_options.get("seed", 1701)),
            log_every=int(gmres_options.get("log_every", 1)),
            stages=_StageFiles(output, case_fingerprint, resume),
        )
        solution_datasets = _write_solutions_h5(
            output,
            solution_arrays,
            metadata={
                "case_fingerprint": case_fingerprint,
                "operator": operator_spec,
                "gmres_configuration": gmres_options,
            },
        )
        if solution_datasets:
            gmres_result["solutions_file"] = "solutions.h5"
            gmres_result["solution_datasets"] = solution_datasets
        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "completed_stages": ["gmres"],
            "case_fingerprint": case_fingerprint,
            "operator": operator_spec,
            "sampling_operator": sampling_operator_spec,
            "assembly": {
                "target": {
                    "seconds": assembly_seconds,
                    "counted_seconds": assembly_seconds if constructed else 0.0,
                    "unique_seconds": operator_cache.assembly_seconds(operator_spec),
                    "constructed": constructed,
                },
                "sampling": {
                    "seconds": 0.0,
                    "counted_seconds": 0.0,
                    "unique_seconds": 0.0,
                    "constructed": False,
                },
            },
            "gmres": gmres_result,
        }
        _write_report_files(output, report)
        update_catalog(catalog_path, definition, report)
        return report

    sampling = dict(definition.get("sampling", {}))
    target = int(sampling.pop("target", 0))
    save_samples = bool(sampling.pop("save_samples", True))
    sampling_workers = int(sampling.pop("workers", 1))
    sampling_batch_size = int(sampling.pop("batch_size", 10))
    sampling_blas_threads = int(sampling.pop("blas_threads", 1))
    sampling_openmp_threads = int(sampling.pop("openmp_threads", 1))
    sampling_seed = int(sampling.pop("seed", 0))
    sampling_test_distribution = str(sampling.pop("test_distribution", "auto"))
    sampling_sparse_inverse_density = int(sampling.pop("sparse_inverse_density", 8))
    sampling_generator_version = int(sampling.pop("generator_version", 2))
    max_samples_value = sampling.pop("max_samples", None)
    max_samples = None if max_samples_value is None else int(max_samples_value)
    if max_samples is not None and max_samples < 1:
        raise ValueError("sampling.max_samples must be positive")
    sampling_symmetry = str(sampling.pop("symmetry", "auto"))
    if sampling_symmetry == 'auto':
        # The factorisation's declared algebra decides which sketches are
        # required. A collocated point operator can be mathematically symmetric
        # while the user deliberately runs the general two-sided algorithm.
        sampling_native, _ = _native_rsrs_configuration(dict(definition.get('rsrs', {})))
        sampling_symmetry = _sampling_symmetry_for_rsrs(sampling_symmetry, sampling_native['symmetry'])
    sampling_validation = str(sampling.pop("validation", "none"))
    sampling_validation_workers = sampling.pop("validation_workers", None)
    sampling_validation_batch_size = sampling.pop(
        "validation_batch_size", None
    )
    sampling_validation_tolerance = float(
        sampling.pop("validation_tolerance", 5.0e-4)
    )
    store_test_matrices = bool(sampling.pop("store_test_matrices", False))
    sampling_storage = str(sampling.pop("storage", "auto")).lower()
    if sampling_storage == "auto":
        sampling_storage = "hdf5" if not save_samples else "npy"
    if sampling_storage not in {"npy", "hdf5"}:
        raise ValueError("sampling.storage must be 'npy' or 'hdf5'")
    sampling_workspace = sampling.pop("workspace", None)
    load_count_value = sampling.pop("load_count", None)
    sample_limit = None if load_count_value is None else int(load_count_value)
    if max_samples is not None:
        sample_limit = max_samples if sample_limit is None else min(sample_limit, max_samples)
    cache_value = definition.get("sample_cache")
    sampling_level = active_dofs = None
    pending_path = output / "pending_sampling_request.json"
    restored_extension = False
    if save_samples and pending_path.is_file():
        pending = json.loads(pending_path.read_text())
        if pending["case_fingerprint"] != case_fingerprint:
            raise ValueError(f"Pending sampling request belongs to a different case: {pending_path}")
        target = int(pending["rows"])
        sampling_level = pending["level"]
        active_dofs = pending["active_dofs"]
        restored_extension = pending["extension"]
        print(f"[sampling] resuming saved request level={sampling_level} rows={target}", flush=True)
    # A zero/omitted target on an empty planner cache requests native planning.
    # Existing bundles proceed directly to factorization and grow on demand.
    if (target == 0 and sampling.get("policy") == "planner_budget"
            and (not cache_value or not (Path(cache_value) / "manifest.json").exists())
            and (not cache_value or SampleCache(Path(cache_value)).legacy_directory is None)):
        from bempp_rsrs import initial_sampling_request

        print("[rsrs][plan] preparing sampling geometry", flush=True)

        geometry_operator = create_operator(sampling_operator_spec)
        points = np.asarray(geometry_operator.points, dtype=np.float64)
        del geometry_operator
        gc.collect()
        native_options, _ = _native_rsrs_configuration(dict(definition.get("rsrs", {})))
        print(f"[rsrs][plan] building tree active_dofs={len(points)}", flush=True)
        levels, sampling_level, active_dofs, required = initial_sampling_request(points, native_options)
        print(f"[rsrs][plan] levels={levels} level={sampling_level} "
              f"active_dofs={active_dofs} requested_rows={required}", flush=True)
        if required < 1:
            raise ValueError("native planner returned an empty initial sample budget")
        target = ((required + sampling_batch_size - 1) // sampling_batch_size) * sampling_batch_size
        print(f"[sampling] initial native request={required} batch_aligned_rows={target}", flush=True)
    temporary_cache = None
    if target > 0 and not save_samples:
        temporary_cache = tempfile.TemporaryDirectory(prefix="rsrs-samples-")
        cache_path = Path(temporary_cache.name)
        print(
            "[experiment] samples are ephemeral and will be removed after this run",
            flush=True,
        )
    elif cache_value:
        cache_path = Path(cache_value)
    else:
        raise ValueError("sample_cache is required when no ephemeral samples are generated")

    def fulfill_request(rows, level, dofs, *, extension):
        if save_samples:
            request = dict(case_fingerprint=case_fingerprint, rows=rows, level=level,
                           active_dofs=dofs, extension=extension)
            temporary = pending_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(request) + "\n")
            temporary.replace(pending_path)
        sampled = sample_operator(
            ParallelSamplingConfig(
                operator=sampling_operator_spec,
                sample_count=rows,
                level=level, active_dofs=dofs,
                output=cache_path,
                workers=sampling_workers,
                batch_size=sampling_batch_size,
                blas_threads=sampling_blas_threads,
                openmp_threads=sampling_openmp_threads,
                seed=sampling_seed,
                test_distribution=sampling_test_distribution,
                sparse_inverse_density=sampling_sparse_inverse_density,
                generator_version=sampling_generator_version,
                symmetry=sampling_symmetry,
                validation=sampling_validation,
                validation_workers=sampling_validation_workers,
                validation_batch_size=sampling_validation_batch_size,
                validation_tolerance=sampling_validation_tolerance,
                store_test_matrices=store_test_matrices,
                workspace=None if sampling_workspace is None else Path(sampling_workspace),
                environment=environment,
            )
        )
        if sampling_storage == "hdf5" and sampled is not None:
            hdf5_path = export_hdf5_cache(sampled.cache, remove_arrays=False)
            label = "refreshed canonical" if extension else "canonical sketch-only"
            print(f"[sampling] {label} HDF5 cache={hdf5_path} rows={rows}", flush=True)
        if save_samples:
            pending_path.unlink(missing_ok=True)

    try:
        if target > 0:
            if max_samples is not None and target > max_samples:
                print(
                    f"[sampling] target_rows={target} capped_at={max_samples}",
                    flush=True,
                )
                target = max_samples
            fulfill_request(target, sampling_level, active_dofs, extension=restored_extension)
        # Orchestration policies are consumed by the runner, not the sampler.
        auto_extend = bool(sampling.pop("auto_extend", False))
        extension_limit_value = sampling.pop("max_extensions", None)
        extension_limit = (
            None if max_samples is None or extension_limit_value is None
            else int(extension_limit_value)
        )
        sampling_policy = str(sampling.pop("policy", "fixed_then_extend")).lower()
        sample_use = str(sampling.pop("sample_use", "full_cache")).lower()
        if sampling_policy not in {"fixed_then_extend", "all_upfront", "planner_budget"}:
            raise ValueError(f"unknown sampling.policy: {sampling_policy}")
        if sample_use not in {"full_cache", "level_budget"}:
            raise ValueError(f"unknown sampling.sample_use: {sample_use}")
        if sampling_policy == "planner_budget":
            sample_use = "level_budget"
        if sampling:
            raise ValueError(f"unknown sampling options: {sorted(sampling)}")
        target_operator = None
        assembly_accounting = {}
        if sampling_operator_spec == operator_spec:
            target_operator, elapsed, constructed = operator_cache.get_timed(operator_spec, create_operator)
            assembly_accounting["target"] = dict(seconds=elapsed, counted_seconds=elapsed,
                                                 unique_seconds=operator_cache.assembly_seconds(operator_spec),
                                                 constructed=constructed)
        else:
            print("[experiment] factorizing cached sketches; target assembly deferred to diagnostics", flush=True)
        # Sampling workers own their operators and account for assembly in sampling wall time.
        assembly_accounting["sampling"] = dict(seconds=0.0, counted_seconds=0.0,
                                               unique_seconds=0.0, constructed=False)
        sampling_report = None
        sampling_report_path = cache_path / "sampling_report.json"
        if sampling_report_path.is_file():
            try:
                sampling_report = json.loads(sampling_report_path.read_text())
            except (OSError, json.JSONDecodeError):
                sampling_report = None
        # Tolerance-selected ranks may discover that the initial cache is too
        # short.  Extend the resumable Python cache and retry the native
        # factorization instead of stopping, when explicitly requested.
        capped_run = False

        def execute_factorization() -> RsrsRunResult | dict[str, Any]:
            rsrs_configuration = dict(definition.get("rsrs", {}))
            if capped_run:
                rsrs_configuration["fail_if_insufficient"] = False
            return run_rsrs(
                cache_path,
                rsrs_configuration,
                output=output,
                error_probes=error_probes,
                error_batch_size=error_batch_size,
                error_seed=error_seed,
                gmres_options=gmres_options,
                operator_spec=operator_spec,
                sampling_operator_spec=sampling_operator_spec,
                spectral_options=spectral_options,
                historical_options=historical_options,
                execution_options=execution,
                environment_options=environment,
                case_definition=definition,
                case_fingerprint=case_fingerprint,
                catalog_path=catalog_path,
                sample_limit=sample_limit,
                operator=target_operator,
                assembly_accounting=assembly_accounting,
                sampling_report=sampling_report,
                case_started=case_started,
                resume=resume,
                timing_options=timing_options,
                sample_use=sample_use,
                sampling_policy=sampling_policy,
            )

        extensions = 0
        while True:
            try:
                return execute_factorization()
            except RuntimeError as error:
                message = str(error)
                if (
                    not auto_extend
                    or "sample" not in message.lower()
                    or (extension_limit is not None and extensions >= extension_limit)
                ):
                    raise
                # A retry needs the committed prefix, including any chunks
                # published after an interrupted extension. A successful run
                # already read its own manifest and needs no second cache read.
                available_sample_count = int(SampleCache(cache_path).manifest["sample_count"])
                loaded_sample_count = min(available_sample_count, sample_limit or available_sample_count)
                request = _parse_sample_request(
                    message,
                    available=available_sample_count,
                    selected=loaded_sample_count,
                )
                additional = int(request.get("additional_rows", 0))
                if additional <= 0:
                    raise
                requested_target = available_sample_count + additional
                batch_target = (
                    (requested_target + sampling_batch_size - 1)
                    // sampling_batch_size
                    * sampling_batch_size
                )
                new_target = batch_target
                if max_samples is not None:
                    new_target = min(batch_target, max_samples)
                if new_target <= available_sample_count:
                    capped_run = True
                    loaded_sample_count = min(available_sample_count, max_samples or available_sample_count)
                    sample_limit = loaded_sample_count
                    print(
                        "[experiment] maximum sample count reached; retrying with "
                        f"available_rows={loaded_sample_count} and reporting any budget shortfall",
                        flush=True,
                    )
                    extensions += 1
                    continue
                error.__traceback__ = None
                gc.collect()
                print(
                    "[experiment] extending sample cache "
                    f"extension={extensions + 1}/{extension_limit} "
                    f"old_rows={available_sample_count} "
                    f"required_rows={requested_target} batch_aligned_rows={new_target}",
                    flush=True,
                )
                fulfill_request(new_target, request.get("level"), request.get("active_dofs"), extension=True)
                sample_limit = None
                if max_samples is not None and new_target >= max_samples:
                    sample_limit = max_samples
                extensions += 1
    finally:
        if temporary_cache is not None:
            temporary_cache.cleanup()


def run_bundle(cases: list[Mapping[str, Any]], *, reports_only: bool = False) -> list[RsrsRunResult | dict[str, Any]]:
    """Run cases in one process, reusing identical physical operators."""
    cache = OperatorCache()
    results = []
    for case in cases:
        result = run_case(case, operator_cache=cache, reports_only=reports_only)
        results.append(result.report if reports_only and isinstance(result, RsrsRunResult) else result)
        del result
    return results
