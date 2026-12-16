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
            "sample_handoff_seconds": _number(timings.get("sample_handoff")),
            "sample_cleanup_seconds": _number(timings.get("sample_cleanup")),
            "apply_benchmark_seconds": _number(
                dict(report.get("diagnostic_cost_estimate", {})).get("rsrs_apply_seconds")
            ),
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
            "preconditioned_gmres": rhs_break_even(precond),
            "direct_rsrs_inverse": rhs_break_even(direct),
        },
        "native_statistics": rsrs.get("statistics", {}),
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
    except ImportError:
        timing["pie_charts"] = {"status": "matplotlib_not_installed", "files": []}
        (output / "timing_report.json").write_text(json.dumps(timing, indent=2) + "\n")
        return timing

    categories = {
        "rsrs_only": {
            "RSRS factorization": timing["rsrs"]["factorization_seconds"],
            "operator assembly": timing["assembly"]["counted_total_seconds"],
        },
        "rsrs_plus_sampling": {
            "RSRS factorization": timing["rsrs"]["factorization_seconds"],
            "operator assembly": timing["assembly"]["counted_total_seconds"],
            "sampling": timing["sampling"]["total_seconds"],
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
        for name, values in categories.items():
            values = {key: value for key, value in values.items() if value > 0.0}
            if not values:
                continue
            figure, axis = plt.subplots(figsize=(4.6, 3.6))
            axis.pie(list(values.values()), labels=list(values), autopct="%1.1f%%", startangle=90)
            axis.set_title(name.replace("_", " + ").title())
            figure.tight_layout()
            path = output / f"{name}.png"
            figure.savefig(path, dpi=220)
            figure.savefig(path.with_suffix(".pdf"))
            plt.close(figure)
            files.extend([str(path), str(path.with_suffix(".pdf"))])
    timing["pie_charts"] = {"status": "complete", "files": files}
    (output / "timing_report.json").write_text(json.dumps(timing, indent=2) + "\n")
    return timing
