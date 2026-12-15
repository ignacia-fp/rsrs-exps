"""Publication plots generated from experiment reports and catalogue records."""

from __future__ import annotations

import json
from pathlib import Path
from contextlib import contextmanager
from typing import Mapping, Any, Iterable


PUBLICATION_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
}


@contextmanager
def publication_style():
    """Apply the shared Times/monochrome paper style without global leakage."""

    import matplotlib as mpl

    with mpl.rc_context(PUBLICATION_RCPARAMS):
        yield


def _report(value: Path | Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(Path(value).read_text()) if isinstance(value, Path) else dict(value)


def plot_error_summary(report: Path | Mapping[str, Any], output: Path) -> Path:
    import matplotlib.pyplot as plt

    values = _report(report)
    errors = values.get("errors", {})
    names = list(errors)
    data = [errors[name] for name in names]
    figure, axis = plt.subplots(figsize=(7.0, 3.8))
    axis.bar(range(len(names)), data, color="black")
    axis.set_yscale("log")
    axis.set_ylabel("Relative error")
    axis.set_xticks(range(len(names)), [name.replace("_", "\n") for name in names])
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def _gmres(report: Mapping[str, Any]) -> Mapping[str, Any]:
    return dict(report.get("gmres", report))


def _tol_label(record: Mapping[str, Any]) -> str:
    import math

    tol = record.get("tol_id")
    if tol is None:
        tol = dict(record.get("definition", {}).get("rsrs", {})).get("tol_id")
    if tol is None:
        return "RSRS"
    value = float(tol)
    exponent = int(round(math.log10(value)))
    if math.isclose(value, 10.0**exponent, rel_tol=1.0e-12):
        rendered = rf"10^{{{exponent}}}"
    else:
        rendered = f"{value:.1e}"
    return rf"RSRS ($\mathtt{{id\_tol}}={rendered}$)"


def _tol_value(record: Mapping[str, Any]) -> float:
    tol = record.get("tol_id")
    if tol is None:
        tol = dict(record.get("definition", {}).get("rsrs", {})).get("tol_id")
    return float("-inf") if tol is None else float(tol)


def _preconditioned_residual_scales(
    record: Mapping[str, Any], gmres: Mapping[str, Any], rhs_count: int
) -> list[float] | None:
    """Return ||M b|| / ||b|| for SciPy's preconditioned callback norms."""

    import numpy as np

    artifacts = dict(record.get("artifacts", {}))
    solutions = artifacts.get("solutions")
    if not solutions:
        output = record.get("output")
        filename = gmres.get("solutions_file")
        if output and filename:
            solutions = str(Path(output) / str(filename))
    if not solutions or not Path(solutions).is_file():
        return None
    try:
        import h5py

        with h5py.File(solutions, "r") as file:
            rhs = np.asarray(file["rhs"])
            direct = np.asarray(file["solutions/direct_rsrs_inverse"])
    except (ImportError, KeyError, OSError):
        return None
    if rhs.ndim != 2 or direct.shape != rhs.shape or rhs.shape[1] < rhs_count:
        return None
    denominator = np.linalg.norm(rhs[:, :rhs_count], axis=0)
    numerator = np.linalg.norm(direct[:, :rhs_count], axis=0)
    scales = numerator / np.maximum(denominator, np.finfo(float).tiny)
    return [float(value) for value in scales]


def plot_gmres_residuals(
    records: Iterable[Mapping[str, Any]],
    output: Path,
    *,
    title: str | None = None,
) -> Path:
    """Plot all available RHS histories in readable grayscale.

    The unpreconditioned curve is shown once. Each matching catalogue record
    contributes its preconditioned history, labelled by ID tolerance.
    """

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = sorted(records, key=_tol_value, reverse=True)
    if not rows:
        raise ValueError("GMRES plotting requires at least one catalogue match")
    gmres_rows = [_gmres(dict(row.get("report", row))) for row in rows]
    rhs_count = max(
        (
            len(solves)
            for gmres in gmres_rows
            for solves in dict(gmres.get("solves", {})).values()
        ),
        default=0,
    )
    if rhs_count == 0:
        raise ValueError("the selected experiments contain no GMRES histories")

    # Keep the baseline visually dominant and distinguish RSRS variants by
    # dash pattern.  This remains legible in grayscale and in print.
    preconditioned_line_styles = ["--", ":", "-."]
    with publication_style():
        figure, axes = plt.subplots(
            1,
            rhs_count,
            figsize=(2.65 * rhs_count, 2.8),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        axes = axes[0, :]
        legend: list[Line2D] = []

        unpreconditioned = next(
            (
                dict(gmres.get("solves", {})).get("unpreconditioned")
                for gmres in gmres_rows
                if dict(gmres.get("solves", {})).get("unpreconditioned")
            ),
            None,
        )
        if unpreconditioned:
            legend.append(
                Line2D(
                    [0],
                    [0],
                    color="0.0",
                    ls="-",
                    lw=2.2,
                    label="No preconditioner",
                )
            )
            for rhs, solve in enumerate(unpreconditioned):
                values = solve.get("recorded_residuals", [])
                axes[rhs].semilogy(
                    range(1, len(values) + 1),
                    values,
                    color="0.0",
                    ls="-",
                    lw=2.2,
                )

        for index, (record, gmres) in enumerate(zip(rows, gmres_rows)):
            solves = dict(gmres.get("solves", {})).get("preconditioned", [])
            if not solves:
                continue
            scales = _preconditioned_residual_scales(record, gmres, len(solves))
            style = preconditioned_line_styles[index % len(preconditioned_line_styles)]
            shade = min(0.55, 0.25 + 0.22 * index)
            label = _tol_label(record)
            legend.append(
                Line2D([0], [0], color=str(shade), ls=style, lw=1.6, label=label)
            )
            for rhs, solve in enumerate(solves):
                values = solve.get("recorded_residuals", [])
                if scales is not None and scales[rhs] > 0.0:
                    values = [float(value) / scales[rhs] for value in values]
                axes[rhs].semilogy(
                    range(1, len(values) + 1),
                    values,
                    color=str(shade),
                    ls=style,
                    lw=1.6,
                )

        for rhs, axis in enumerate(axes):
            if rhs == 0:
                axis.set_ylabel("Relative GMRES residual")
            axis.set_xlabel("GMRES iteration")
            axis.grid(True, which="major", color="0.86", linewidth=0.55)
            axis.grid(True, which="minor", color="0.93", linewidth=0.35)
            axis.text(
                0.97,
                0.93,
                f"Source {rhs + 1}",
                transform=axis.transAxes,
                ha="right",
                va="top",
            )
        if title:
            figure.suptitle(title)
        if legend:
            figure.legend(handles=legend, loc="upper center", ncol=min(len(legend), 3), frameon=False)
            figure.tight_layout(rect=(0, 0, 1, 0.82))
        else:
            figure.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, bbox_inches="tight")
        if output.suffix.lower() != ".pdf":
            figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)
    return output
