"""Timing accounting, break-even estimates, and publication pie charts.

The accounting deliberately keeps assembly separate from RSRS work.  This is
important when the sampling and target operators use different discretisation
orders, and when a bundle reuses an operator that was already assembled.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from .ram_timing import build_ram_break_even



def _number(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _mean_seconds(records: Any) -> float | None:
    if not isinstance(records, list):
        return None
    values = [_number(item.get("seconds")) for item in records if isinstance(item, Mapping)]
    values = [value for value in values if value > 0.0]
    return sum(values) / len(values) if values else None


def gmres_solve_comparison(solves, rhs_count, setup_seconds):
    """Compare matched solves using measured incremental case setup and GMRES-only times."""
    totals, converged = {}, {}
    expected = set(range(rhs_count))
    for variant in ("unpreconditioned", "preconditioned"):
        rows = solves.get(variant, [])
        complete = len(rows) == rhs_count and {row["rhs"] for row in rows} == expected
        totals[variant] = (
            sum(row["solve_seconds"] for row in rows)
            if complete and all("solve_seconds" in row for row in rows) else None
        )
        converged[variant] = sum(row.get("info") == 0 for row in rows)
    count = None
    if rhs_count and all(n == rhs_count for n in converged.values()) and None not in totals.values():
        saving = (totals["unpreconditioned"] - totals["preconditioned"]) / rhs_count
        if saving > 0.0:
            count = math.ceil(setup_seconds / saving)
    return {"rhs_count": rhs_count, "converged": converged, "solve_seconds_total": totals,
            "incremental_setup_seconds": setup_seconds, "break_even_rhs": count}


def _directory_size(path: Any) -> int:
    """Return a best-effort byte size for a checkpoint/workspace path."""
    if not path:
        return 0
    try:
        root = Path(path)
        if not root.exists() and root.is_absolute() and root.parts[:2] == ("/", "workspace"):
            root = Path.cwd() / Path(*root.parts[2:])
        if root.is_file():
            return int(root.stat().st_size)
        if not root.is_dir():
            return 0
        return sum(int(item.stat().st_size) for item in root.rglob("*") if item.is_file())
    except (OSError, ValueError):
        return 0


def _directory_files(path: Any) -> list[dict[str, Any]]:
    """Return the files retained by a checkpoint/workspace directory."""
    if not path:
        return []
    try:
        root = Path(path)
        if not root.exists() and root.is_absolute() and root.parts[:2] == ("/", "workspace"):
            root = Path.cwd() / Path(*root.parts[2:])
        if not root.is_dir():
            return []
        return [
            {"path": str(item), "bytes": int(item.stat().st_size)}
            for item in sorted(root.rglob("*"))
            if item.is_file()
        ]
    except (OSError, ValueError):
        return []


def build_timing_report(
    report: Mapping[str, Any],
    *,
    sampling_report: Mapping[str, Any] | None = None,
    assembly: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a stable timing schema and a break-even estimate.

    ``assembly`` contains target/sampling construction records.  A reused
    operator has ``counted_seconds=0`` while retaining its original assembly
    time in ``unique_seconds``; this prevents bundle restarts from charging the
    same physical assembly twice.
    """

    timings = dict(report.get("timings_seconds", {}))
    rsrs = dict(report.get("rsrs", {}))
    sampling_report = dict(sampling_report or {})
    assembly = dict(assembly or report.get("assembly", {}))
    sampling_seconds = _number(
        sampling_report.get("total_seconds", sampling_report.get("elapsed_seconds"))
    )
    sampling_profile = dict(sampling_report.get("sampling_profile", {}))
    worker_assembly_seconds = _number(
        sampling_profile.get("operator_assembly_seconds")
    )
    if not sampling_seconds:
        sampling_seconds = _number(timings.get("sampling"))
    factorization_seconds = _number(
        timings.get("factorization_only", timings.get("factorization"))
    )
    checkpoint_seconds = _number(
        timings.get("checkpoint_io", rsrs.get("checkpoint_seconds", 0.0))
    )
    workspace_read_seconds = _number(rsrs.get("workspace_read_seconds"))
    workspace_write_seconds = _number(rsrs.get("workspace_write_seconds"))
    workspace_compaction_seconds = _number(rsrs.get("workspace_compaction_seconds"))
    gmres_seconds = _number(timings.get("gmres"))
    error_seconds = _number(timings.get("error_computation"))
    target_assembly = _number(assembly.get("target", {}).get("counted_seconds"))
    sampling_assembly = _number(assembly.get("sampling", {}).get("counted_seconds"))
    unique_target_assembly = _number(assembly.get("target", {}).get("unique_seconds"))
    unique_sampling_assembly = _number(assembly.get("sampling", {}).get("unique_seconds"))

    solves = dict(report.get("gmres", {})).get("solves", {})
    no_prec = _mean_seconds(solves.get("unpreconditioned"))
    # Bundles intentionally run the expensive unpreconditioned solve once.
    # Later cases carry the shared solve records in this field (or in the
    # nested GMRES mapping), so their break-even calculation remains complete
    # even though their local GMRES mode is preconditioned-only.
    shared = report.get("shared_unpreconditioned_gmres")
    if no_prec is None and isinstance(shared, Mapping):
        no_prec = _mean_seconds(shared.get("solves", {}).get("unpreconditioned"))
    elif no_prec is None and isinstance(shared, list):
        no_prec = _mean_seconds(shared)
    precond = _mean_seconds(solves.get("preconditioned"))
    direct = _mean_seconds(dict(report.get("gmres", {})).get("direct_rsrs_inverse"))
    setup = target_assembly + sampling_assembly + factorization_seconds
    statistics = rsrs.get("statistics", {})
    levels = statistics.get("levels", rsrs.get("levels", []))
    cycles = statistics.get("cycles", rsrs.get("cycles", []))
    dimension = int(rsrs.get("dimension", report.get("dimension", 0)) or 0)
    batches = statistics.get("batches", rsrs.get("batches", []))
    checkpoint_artifacts = dict(
        dict(report.get("execution", {})).get("checkpoint_artifacts", {})
    )
    checkpoint_root = checkpoint_artifacts.get("checkpoint_directory")
    checkpoint_files = _directory_files(checkpoint_root)
    checkpoint_disk_bytes = _directory_size(checkpoint_root)
    sample_cache_disk_bytes = _directory_size(report.get("cache"))
    total_disk_bytes = checkpoint_disk_bytes + sample_cache_disk_bytes
    sample_buffer_bytes = int(rsrs.get("sample_buffer_bytes", 0) or 0)
    # ``sample_buffer_bytes`` describes the selected, unreduced sample block.
    # Once a level has eliminated DOFs, the resident working sample matrices
    # have fewer columns.  Keep the on-disk cache accounting separate and
    # estimate the resident working footprint from both dimensions that
    # actually remain in use (rows selected for this level and active DOFs
    # after the level).  This is intentionally an estimate: HDF5 chunks and
    # allocator overhead are reported separately by RSS/checkpoint fields.
    selected_sample_rows = int(
        rsrs.get("used_sample_rows", report.get("sample_count", 0)) or 0
    )
    selected_dimension = dimension
    stage_timings = {
        "id_seconds": sum(_number(row.get("id_seconds")) for row in batches if isinstance(row, Mapping)),
        "id_update_seconds": sum(_number(row.get("id_update_seconds")) for row in batches if isinstance(row, Mapping)),
        "near_extraction_seconds": sum(_number(row.get("near_extraction_seconds")) for row in batches if isinstance(row, Mapping)),
        "lu_update_seconds": sum(_number(row.get("lu_update_seconds")) for row in batches if isinstance(row, Mapping)),
        "final_extraction_seconds": _number(rsrs.get("extraction_seconds")),
    }
    batch_elapsed = sum(_number(row.get("elapsed_seconds")) for row in batches if isinstance(row, Mapping))
    stage_timings["batch_other_seconds"] = max(
        0.0,
        batch_elapsed
        - sum(stage_timings.values()),
    )
    level_rows = []
    if isinstance(levels, list):
        for level in levels:
            if not isinstance(level, Mapping):
                continue
            level_number = level.get("level")
            level_cycles = [
                cycle for cycle in cycles
                if isinstance(cycle, Mapping) and cycle.get("level") == level_number
            ] if isinstance(cycles, list) else []
            sizes = [
                _number(cycle.get("target_size"))
                for cycle in level_cycles
                if _number(cycle.get("target_size")) > 0.0
            ]
            skeleton_sizes = [
                _number(cycle.get("skeleton_size"))
                for cycle in level_cycles
                if _number(cycle.get("skeleton_size")) > 0.0
            ]
            active_after = int(level.get("active_dofs_after", 0) or 0)
            samples_used = int(
                level.get("maximum_sample_rows_used", level.get("max_sample_rows", 0))
                or 0
            )
            if sample_buffer_bytes and selected_sample_rows > 0 and selected_dimension > 0:
                # The cache is represented by matrices whose column dimension
                # follows the active skeleton.  Thus reducing DOFs reduces the
                # resident cache even when the selected row prefix is fixed.
                sample_cache_memory_bytes = int(
                    sample_buffer_bytes
                    * min(1.0, samples_used / selected_sample_rows)
                    * min(1.0, active_after / selected_dimension)
                )
            else:
                sample_cache_memory_bytes = int(
                    level.get("sample_cache_budget_bytes", 0) or sample_buffer_bytes
                )
            level_rows.append({
                "level": level_number,
                "seconds": _number(level.get("elapsed_seconds")),
                "boxes": int(level.get("boxes", len(level_cycles)) or 0),
                "average_box_size": sum(sizes) / len(sizes) if sizes else 0.0,
                "samples_used": samples_used,
                "active_dofs_after": active_after,
                "unused_dofs": max(0, dimension - active_after) if dimension else 0,
                "average_skeleton_size": (
                    sum(skeleton_sizes) / len(skeleton_sizes) if skeleton_sizes else 0.0
                ),
                "skeleton_dofs": active_after,
                "resident_memory_bytes": int(level.get("resident_memory_bytes", 0) or 0),
                "peak_resident_memory_bytes": int(
                    level.get("peak_resident_memory_bytes", 0) or 0
                ),
                "factor_memory_bytes": int(level.get("retained_factor_bytes", 0) or 0),
                "sample_cache_memory_bytes": sample_cache_memory_bytes,
                "sample_cache_available_bytes": sample_buffer_bytes,
                "checkpoint_disk_bytes": checkpoint_disk_bytes,
                "sample_cache_disk_bytes": sample_cache_disk_bytes,
                "total_disk_bytes": total_disk_bytes,
                "checkpoint": True,
            })

    def rhs_break_even(per_rhs: float | None) -> int | None:
        if per_rhs is None or per_rhs <= 0.0 or setup <= 0.0:
            return None
        if no_prec is None or no_prec <= per_rhs:
            return None
        return max(1, int(math.ceil(setup / (no_prec - per_rhs))))

    return {
        "assembly": {
            "target_counted_seconds": target_assembly,
            "sampling_counted_seconds": sampling_assembly,
            "target_unique_seconds": unique_target_assembly,
            "sampling_unique_seconds": unique_sampling_assembly,
            "counted_total_seconds": target_assembly + sampling_assembly,
            "unique_total_seconds": unique_target_assembly + unique_sampling_assembly,
        },
        "rsrs": {
            "factorization_seconds": factorization_seconds,
            "checkpoint_io_seconds": checkpoint_seconds,
            "workspace_read_seconds": workspace_read_seconds,
            "workspace_write_seconds": workspace_write_seconds,
            "workspace_compaction_seconds": workspace_compaction_seconds,
            "workspace_read_blocks": int(rsrs.get("workspace_read_blocks", 0) or 0),
            "workspace_write_blocks": int(rsrs.get("workspace_write_blocks", 0) or 0),
            "numerical_factorization_seconds": max(
                0.0,
                factorization_seconds
                - checkpoint_seconds
                - workspace_read_seconds
                - workspace_write_seconds
                - workspace_compaction_seconds,
            ),
            "sample_handoff_seconds": _number(timings.get("sample_handoff")),
            "sample_cleanup_seconds": _number(timings.get("sample_cleanup")),
            "apply_benchmark_seconds": _number(
                dict(report.get("diagnostic_cost_estimate", {})).get("rsrs_apply_seconds")
            ),
            "stages": stage_timings,
        },
        "sampling": {"total_seconds": sampling_seconds},
        "sampling_profile": {
            "worker_assembly_seconds": worker_assembly_seconds,
            "worker_startup_seconds": _number(
                sampling_profile.get("worker_startup_seconds")
            ),
            "validation_seconds": _number(sampling_profile.get("validation_seconds")),
            "consolidation_seconds": _number(
                sampling_profile.get("consolidation_seconds")
            ),
        },
        "gmres": {"total_seconds": gmres_seconds, "included": bool(solves)},
        "errors": {"total_seconds": error_seconds},
        "totals": {
            "rsrs_only_seconds": setup,
            "rsrs_plus_sampling_seconds": setup + sampling_seconds,
            "rsrs_plus_sampling_plus_gmres_seconds": setup + sampling_seconds + gmres_seconds,
        },
        "per_rhs_seconds": {
            "unpreconditioned_gmres": no_prec,
            "preconditioned_gmres": precond,
            "direct_rsrs_inverse": direct,
        },
        "break_even_rhs": {
            "preconditioned_gmres": report.get("gmres", {}).get("solve_comparison", {}).get(
                "break_even_rhs", rhs_break_even(precond)
            ),
            "direct_rsrs_inverse": rhs_break_even(direct),
        },
        "ram_break_even": build_ram_break_even(report),
        "native_statistics": statistics,
        "levels": level_rows,
        "checkpoint_memory": [
            {
                "level": row["level"],
                "resident_memory_bytes": row["resident_memory_bytes"],
                "peak_resident_memory_bytes": row["peak_resident_memory_bytes"],
                "unused_dofs": row["unused_dofs"],
                "average_skeleton_size": row["average_skeleton_size"],
                "skeleton_dofs": row["skeleton_dofs"],
                "samples_used": row["samples_used"],
                "factor_memory_bytes": row["factor_memory_bytes"],
                "sample_cache_memory_bytes": row["sample_cache_memory_bytes"],
                "sample_cache_available_bytes": sample_buffer_bytes,
                "checkpoint_disk_bytes": row["checkpoint_disk_bytes"],
                "sample_cache_disk_bytes": row["sample_cache_disk_bytes"],
                "total_disk_bytes": row["total_disk_bytes"],
            }
            # Keep every level, even when the native RSS sampler is disabled
            # (for example, a normal run without checkpoint profiling).  The
            # factor/sample/disk curves are still meaningful in that case.
            for row in level_rows
        ],
        "memory_accounting": {
            "checkpoint_disk_bytes": checkpoint_disk_bytes,
            "checkpoint_directory": checkpoint_root,
            "sample_cache_disk_bytes": sample_cache_disk_bytes,
            "total_disk_bytes": total_disk_bytes,
        },
        "disk_artifacts": {
            "raw_sample_cache": {
                "path": report.get("cache"),
                "bytes": sample_cache_disk_bytes,
            },
            "checkpoint_directory": checkpoint_root,
            "checkpoint_files": checkpoint_files,
            "checkpoint_bytes": checkpoint_disk_bytes,
            "total_bytes": total_disk_bytes,
        },
    }


def write_timing_outputs(
    output: Path,
    report: Mapping[str, Any],
    *,
    sampling_report: Mapping[str, Any] | None = None,
    assembly: Mapping[str, Any] | None = None,
    include_gmres_pie: bool = False,
) -> dict[str, Any]:
    """Write ``timing_report.json`` and the requested pie charts."""

    timing = build_timing_report(
        report, sampling_report=sampling_report, assembly=assembly
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "timing_report.json").write_text(json.dumps(timing, indent=2) + "\n")
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        timing["pie_charts"] = {"status": "matplotlib_not_installed", "files": []}
        (output / "timing_report.json").write_text(json.dumps(timing, indent=2) + "\n")
        return timing

    categories = {
        "rsrs_only": {
            "RSRS numerical factorization": timing["rsrs"]["numerical_factorization_seconds"],
            "workspace reads": timing["rsrs"]["workspace_read_seconds"],
            "workspace writes": timing["rsrs"]["workspace_write_seconds"],
            "workspace compaction": timing["rsrs"]["workspace_compaction_seconds"],
            "checkpoint I/O": timing["rsrs"]["checkpoint_io_seconds"],
            "operator assembly": timing["assembly"]["counted_total_seconds"],
        },
        "rsrs_plus_sampling": {
            "RSRS numerical factorization": timing["rsrs"]["numerical_factorization_seconds"],
            "workspace reads": timing["rsrs"]["workspace_read_seconds"],
            "workspace writes": timing["rsrs"]["workspace_write_seconds"],
            "workspace compaction": timing["rsrs"]["workspace_compaction_seconds"],
            "checkpoint I/O": timing["rsrs"]["checkpoint_io_seconds"],
            "operator assembly": timing["assembly"]["counted_total_seconds"],
            "sampling": timing["sampling"]["total_seconds"],
        },
        "rsrs_stages": {
            "ID stage (inclusive)": timing["rsrs"]["stages"]["id_seconds"],
            "ID update": timing["rsrs"]["stages"]["id_update_seconds"],
            "LU stage": timing["rsrs"]["stages"]["near_extraction_seconds"],
            "LU update": timing["rsrs"]["stages"]["lu_update_seconds"],
            "Final extraction": timing["rsrs"]["stages"]["final_extraction_seconds"],
            "Batch setup/other": timing["rsrs"]["stages"]["batch_other_seconds"],
        },
    }
    if include_gmres_pie:
        categories["rsrs_plus_sampling_plus_gmres"] = {
            **categories["rsrs_plus_sampling"],
            "GMRES solves": timing["gmres"]["total_seconds"],
        }
    files = []
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        hatch_cycle = ["", "///", "\\\\\\", "...", "xxx", "---", "+++", "ooo"]
        gray_cycle = ["0.15", "0.32", "0.48", "0.64", "0.80", "0.92"]
        for name, values in categories.items():
            values = {key: value for key, value in values.items() if value > 0.0}
            if not values:
                continue
            figure, axis = plt.subplots(figsize=(8.2, 4.8))
            wedges, _, _ = axis.pie(
                list(values.values()),
                labels=None,
                autopct=lambda pct, total=sum(values.values()): f"{pct:.1f}%\n{pct * total / 100.0:.3f} s",
                startangle=90,
                colors=[gray_cycle[i % len(gray_cycle)] for i in range(len(values))],
                wedgeprops={"edgecolor": "black", "linewidth": 0.8},
            )
            for index, wedge in enumerate(wedges):
                wedge.set_hatch(hatch_cycle[index % len(hatch_cycle)])
            axis.set_title(name.replace("_", " + ").title())
            axis.legend(
                wedges,
                list(values),
                title="Timing category",
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=True,
            )
            figure.tight_layout()
            path = output / f"{name}.png"
            figure.savefig(path, dpi=220)
            figure.savefig(path.with_suffix(".pdf"))
            plt.close(figure)
            files.extend([str(path), str(path.with_suffix(".pdf"))])
        levels = timing.get("levels", [])
        if levels:
            figure, axis = plt.subplots(figsize=(9.0, 5.2))
            labels = [
                f"L{int(row['level']) + 1} ({row['boxes']} boxes, "
                f"avg {row['average_box_size']:.1f}, "
                f"samples {row['samples_used']})"
                for row in levels
            ]
            values = [float(row["seconds"]) for row in levels]
            wedges, _, _ = axis.pie(
                values,
                labels=None,
                autopct=lambda pct, total=sum(values): f"{pct:.1f}%\n{pct * total / 100.0:.3f} s",
                startangle=90,
                colors=[gray_cycle[i % len(gray_cycle)] for i in range(len(values))],
                wedgeprops={"edgecolor": "black", "linewidth": 0.8},
            )
            for index, wedge in enumerate(wedges):
                wedge.set_hatch(hatch_cycle[index % len(hatch_cycle)])
            axis.set_title("RSRS factorization time by level")
            axis.legend(
                wedges,
                labels,
                title="Level details",
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=True,
            )
            figure.tight_layout()
            path = output / "factorization_by_level.png"
            figure.savefig(path, dpi=220)
            figure.savefig(path.with_suffix(".pdf"))
            plt.close(figure)
            files.extend([str(path), str(path.with_suffix(".pdf"))])
        memory_points = timing.get("checkpoint_memory", [])
        if memory_points:
            # Reports use native octree levels, which are not chronological
            # checkpoint numbers and may include an empty planning level.
            memory_points = [
                point for point in memory_points
                if point.get("factor_memory_bytes", 0)
                or point.get("sample_cache_memory_bytes", 0)
                or point.get("boxes", 0)
            ]
            memory_points = sorted(
                memory_points,
                key=lambda point: int(point.get("level", 0)),
                reverse=True,
            )
            figure, axis = plt.subplots(figsize=(7.2, 4.4))
            levels = list(range(1, len(memory_points) + 1))
            gib = float(2**30)
            resident = [point["resident_memory_bytes"] / gib for point in memory_points]
            peak = [point["peak_resident_memory_bytes"] / gib for point in memory_points]
            factor = [point.get("factor_memory_bytes", 0) / gib for point in memory_points]
            samples = [point.get("sample_cache_memory_bytes", 0) / gib for point in memory_points]
            other = [
                max(0.0, rss - fac - sample)
                for rss, fac, sample in zip(resident, factor, samples)
            ]
            disk_checkpoints = [point.get("checkpoint_disk_bytes", 0) / gib for point in memory_points]
            disk_total = [point.get("total_disk_bytes", 0) / gib for point in memory_points]
            styles = (
                (resident, "0.0", "o", "-", "total RSS"),
                (peak, "0.35", "s", "--", "peak RSS"),
                (factor, "black", "^", "-", "factor storage"),
                (samples, "0.25", "D", ":", "sample cache in RAM"),
                (other, "0.55", "v", "-.", "other RSS"),
            )
            for values, color, marker, linestyle, label in styles:
                if any(value > 0.0 for value in values):
                    axis.plot(
                        levels, values, color=color, marker=marker,
                        markerfacecolor="white", markeredgecolor=color,
                        linestyle=linestyle, label=label,
                    )
            axis.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            axis.set_xlabel("Checkpoint number")
            axis.set_ylabel("Memory (GiB)")
            axis.set_title("Memory components at RSRS checkpoints")
            for point, x, y in zip(memory_points, levels, resident):
                axis.annotate(
                    f"unused={point.get('unused_dofs', 0)}\n"
                    f"RSRS level={point.get('level', '?')}\n"
                    f"skeleton DOFs={point.get('skeleton_dofs', 0)}\n"
                    f"samples={point.get('samples_used', 0)}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(6, 8),
                    ha="left",
                    fontsize=8,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.4", "alpha": 0.85},
                )
            axis.grid(True, alpha=0.3)
            axis.legend()
            figure.tight_layout()
            path = output / "checkpoint_memory.png"
            figure.savefig(path, dpi=220)
            figure.savefig(path.with_suffix(".pdf"))
            plt.close(figure)
            files.extend([str(path), str(path.with_suffix(".pdf"))])

            disk_figure, disk_axis = plt.subplots(figsize=(7.2, 4.4))
            disk_axis.plot(
                levels, disk_checkpoints, color="0.25", marker="o",
                markerfacecolor="white", markeredgecolor="0.25",
                linestyle="--", label="checkpoints/workspace on disk",
            )
            if any(value > 0.0 for value in disk_total):
                disk_axis.plot(
                    levels, disk_total, color="black", marker="s",
                    markerfacecolor="0.75", markeredgecolor="black",
                    linestyle="-", label="total disk (cache + checkpoints)",
                )
            disk_axis.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            disk_axis.set_xlabel("Checkpoint number")
            disk_axis.set_ylabel("Disk usage (GiB)")
            disk_axis.set_title("Disk usage at RSRS checkpoints")
            disk_axis.grid(True, alpha=0.3)
            disk_axis.legend()
            disk_figure.tight_layout()
            disk_path = output / "checkpoint_disk.png"
            disk_figure.savefig(disk_path, dpi=220)
            disk_figure.savefig(disk_path.with_suffix(".pdf"))
            plt.close(disk_figure)
            files.extend([str(disk_path), str(disk_path.with_suffix(".pdf"))])
    timing["pie_charts"] = {"status": "complete", "files": files}
    (output / "timing_report.json").write_text(json.dumps(timing, indent=2) + "\n")
    return timing
