"""Explicit RAM setup scenarios, independent of incomplete disk I/O counters."""

from __future__ import annotations

import math
from typing import Any, Mapping


def validate_ram_costs(costs: Mapping[str, Any] | None) -> None:
    """Validate optional measured or modelled costs before an experiment starts."""
    if costs is None:
        return
    if not isinstance(costs, Mapping):
        raise ValueError("ram_costs must be an object")
    if costs.get("basis") not in {"measured", "estimate"}:
        raise ValueError("ram_costs.basis must be measured or estimate")
    if costs.get("disk_io_excluded") is not True:
        raise ValueError("ram_costs must explicitly exclude disk I/O")
    if not isinstance(costs.get("source"), str) or not costs["source"].strip():
        raise ValueError("ram_costs.source must identify the measurements or model")
    for key in ("factorization_setup_seconds", "sampling_setup_seconds"):
        value = costs.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"ram_costs.{key} must be a finite nonnegative duration")


def _matched_solve_saving(report: Mapping[str, Any]) -> tuple[float | None, str, int]:
    solves = report.get("gmres", {}).get("solves", {})
    baseline = solves.get("unpreconditioned")
    if not baseline:
        shared = report.get("shared_unpreconditioned_gmres", {})
        baseline = (shared.get("solves", {}).get("unpreconditioned")
                    if isinstance(shared, Mapping) else shared)
    preconditioned = solves.get("preconditioned")
    if not baseline or not preconditioned:
        return None, "matched_solves_unavailable", 0
    expected_count = report.get("diagnostics_configuration", {}).get("gmres", {}).get("rhs_count")
    if expected_count is None:
        expected_count = len(preconditioned)
    expected = set(range(expected_count))
    totals = []
    for rows in (baseline, preconditioned):
        if len(rows) != expected_count or {row.get("rhs") for row in rows} != expected:
            return None, "incomplete_or_unmatched_rhs", expected_count
        if any(row.get("info") != 0 for row in rows):
            return None, "solves_not_converged", expected_count
        values = [row.get("solve_seconds") for row in rows]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
               for v in values):
            return None, "solve_timings_unavailable", expected_count
        totals.append(sum(values))
    if not expected_count:
        return None, "matched_solves_unavailable", 0
    saving = (totals[0] - totals[1]) / expected_count
    return saving, "ok" if saving > 0 else "no_per_rhs_saving", expected_count


def build_ram_break_even(report: Mapping[str, Any]) -> dict[str, Any]:
    """Never infer RAM execution time by subtracting partial disk counters.

    The two setup costs exclude common target assembly. Factorisation setup
    includes planning, allocation, updates/replay and in-memory compaction.
    Sampling setup includes any additional sampling-operator assembly and
    validation. Both exclude disk access and persistence. Solve costs use the
    matched GMRES-only durations; preconditioner applications are included.
    """
    costs = report.get("diagnostics_configuration", {}).get("timing", {}).get("ram_costs")
    validate_ram_costs(costs)
    saving, solve_status, rhs_count = _matched_solve_saving(report)
    result = {
        "disk_io_excluded": True,
        "common_target_assembly_excluded": True,
        "solve_basis": "matched_gmres_solve_seconds",
        "timed_rhs_count": rhs_count,
        "per_rhs_saving_seconds": saving,
        "ram_sampling_and_factorization": {},
        "ram_samples_ready": {},
    }
    for name, needs_sampling in (("ram_sampling_and_factorization", True), ("ram_samples_ready", False)):
        row = {"status": "ram_timings_unavailable", "setup_seconds": None,
               "break_even_rhs": None, "basis": None}
        result[name] = row
        if costs is None:
            continue
        row.update(basis=costs["basis"], source=costs["source"])
        factor = costs.get("factorization_setup_seconds")
        sampling = costs.get("sampling_setup_seconds")
        if factor is None or (needs_sampling and sampling is None):
            continue
        setup = factor + (sampling if needs_sampling else 0.0)
        row.update(setup_seconds=setup, status=solve_status)
        if solve_status == "ok":
            row["break_even_rhs"] = max(1, math.ceil(setup / saving))
    return result
