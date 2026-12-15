#!/usr/bin/env python3
"""Plot preconditioned and two standalone-RSRS RCS solutions."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


STYLE = {
    # Match the blue/red palette used in the paper's parallelisation diagrams.
    # Partial opacity makes coincident portions visible without resorting to
    # dotted line styles; the black reference remains uppermost.
    "reference": {
        "color": "#202020", "linestyle": "--", "linewidth": 1.30,
        "alpha": 0.68, "zorder": 4,
    },
    "id_1e2": {
        "color": "#2697A5", "linestyle": "-", "linewidth": 1.45,
        "alpha": 0.72, "zorder": 3,
    },
    "id_1e4": {
        "color": "#D65F5F", "linestyle": "-", "linewidth": 1.45,
        "alpha": 0.72, "zorder": 2,
    },
}


def publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def load_fields(path: Path) -> tuple[np.ndarray, list[int], dict[int, np.ndarray]]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)
    theta = np.asarray(data["angle_rad"], dtype=float)
    pattern = re.compile(r"source_(\d{3})_real$")
    source_ids = sorted(
        int(match.group(1))
        for name in data.dtype.names or ()
        if (match := pattern.match(name))
    )
    fields = {}
    for panel, source_id in enumerate(source_ids):
        stem = f"source_{source_id:03d}"
        fields[panel] = np.asarray(data[f"{stem}_real"], dtype=float) + 1j * np.asarray(
            data[f"{stem}_imag"], dtype=float
        )
    # Older postprocessing emitted source_000..002, while newer output used
    # source_001..003 for the same ordered RHS columns.  Canonicalize them to
    # panel indices so those labels cannot shift otherwise corresponding data.
    return theta, list(range(len(source_ids))), fields


def rcs_db(field: np.ndarray) -> np.ndarray:
    power = np.maximum(4.0 * np.pi * np.abs(field) ** 2, np.finfo(float).tiny)
    return 10.0 * np.log10(power)


def discrepancy_text(approximation: np.ndarray, reference: np.ndarray) -> str:
    """Maximum pointwise dB discrepancy, normalized by reference range."""
    maximum = float(np.max(np.abs(approximation - reference)))
    reference_range = float(np.ptp(reference))
    percentage = 100.0 * maximum / reference_range if reference_range > 0.0 else float("nan")
    return rf"{maximum:.2f} dB ({percentage:.1f}\% of range)"


def validate(
    datasets: list[tuple[np.ndarray, list[int], dict[int, np.ndarray]]],
) -> tuple[np.ndarray, list[int]]:
    theta, source_ids, _ = datasets[0]
    for other_theta, other_ids, _ in datasets[1:]:
        if source_ids != other_ids:
            raise ValueError("RCS CSV files contain different source indices")
        if theta.shape != other_theta.shape or not np.allclose(theta, other_theta):
            raise ValueError("RCS CSV files use different angular samples")
    order = np.argsort(np.mod(theta, 2.0 * np.pi))
    return order, source_ids


def legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], label="Preconditioned GMRES", **STYLE["reference"]),
        Line2D([0], [0], label=r"RSRS inverse ($\mathtt{id\_tol}=10^{-2}$)", **STYLE["id_1e2"]),
        Line2D([0], [0], label=r"RSRS inverse ($\mathtt{id\_tol}=10^{-4}$)", **STYLE["id_1e4"]),
    ]


def save_figure(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_cartesian(
    theta: np.ndarray,
    source_ids: list[int],
    reference: dict[int, np.ndarray],
    id_1e2: dict[int, np.ndarray],
    id_1e4: dict[int, np.ndarray],
    order: np.ndarray,
    output: Path,
) -> None:
    theta_deg = np.rad2deg(np.mod(theta, 2.0 * np.pi))[order]
    figure, axes = plt.subplots(
        len(source_ids), 1, figsize=(7.1, 1.75 * len(source_ids) + 0.65), sharex=True
    )
    axes = np.atleast_1d(axes)
    for panel, (axis, source_id) in enumerate(zip(axes, source_ids)):
        axis.plot(theta_deg, rcs_db(reference[source_id])[order], **STYLE["reference"])
        axis.plot(theta_deg, rcs_db(id_1e2[source_id])[order], **STYLE["id_1e2"])
        axis.plot(theta_deg, rcs_db(id_1e4[source_id])[order], **STYLE["id_1e4"])
        axis.set_ylabel(rf"S{panel + 1} (dB)")
        axis.set_xlim(0.0, 360.0)
        axis.xaxis.set_major_locator(MultipleLocator(45.0))
        axis.xaxis.set_minor_locator(MultipleLocator(15.0))
        axis.grid(True, which="major", color="0.84", linewidth=0.55)
        axis.grid(True, which="minor", color="0.93", linewidth=0.35)
    axes[-1].set_xlabel(r"Angle $\theta$ (deg)")
    figure.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    save_figure(figure, output.with_name(output.name + "_cartesian"))


def plot_polar(
    theta: np.ndarray,
    source_ids: list[int],
    reference: dict[int, np.ndarray],
    id_1e2: dict[int, np.ndarray],
    id_1e4: dict[int, np.ndarray],
    order: np.ndarray,
    output: Path,
) -> None:
    theta_sorted = np.mod(theta, 2.0 * np.pi)[order]
    theta_closed = np.concatenate([theta_sorted, theta_sorted[:1] + 2.0 * np.pi])
    figure, axes = plt.subplots(
        1, len(source_ids), figsize=(2.55 * len(source_ids), 3.15), subplot_kw={"projection": "polar"}
    )
    axes = np.atleast_1d(axes)
    for panel, (axis, source_id) in enumerate(zip(axes, source_ids)):
        reference_db = rcs_db(reference[source_id])[order]
        id_1e2_db = rcs_db(id_1e2[source_id])[order]
        id_1e4_db = rcs_db(id_1e4[source_id])[order]
        for key, fields in (("reference", reference), ("id_1e2", id_1e2), ("id_1e4", id_1e4)):
            values = rcs_db(fields[source_id])[order]
            axis.plot(theta_closed, np.concatenate([values, values[:1]]), **STYLE[key])
        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        axis.set_title(f"Source {panel + 1}", pad=10)
        axis.grid(True, color="0.84", linewidth=0.5)
        axis.text(
            0.5,
            -0.13,
            rf"$\max|\Delta|$: $10^{{-2}}$ "
            + discrepancy_text(id_1e2_db, reference_db),
            color=STYLE["id_1e2"]["color"],
            fontsize=8,
            ha="center",
            va="top",
            transform=axis.transAxes,
        )
        axis.text(
            0.5,
            -0.21,
            rf"$\max|\Delta|$: $10^{{-4}}$ "
            + discrepancy_text(id_1e4_db, reference_db),
            color=STYLE["id_1e4"]["color"],
            fontsize=8,
            ha="center",
            va="top",
            transform=axis.transAxes,
        )
    figure.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0.0, 0.08, 1.0, 0.84))
    save_figure(figure, output.with_name(output.name + "_polar"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--id-1e2", type=Path, required=True)
    parser.add_argument("--id-1e4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    publication_style()
    reference_data = load_fields(args.reference)
    id_1e2_data = load_fields(args.id_1e2)
    id_1e4_data = load_fields(args.id_1e4)
    order, source_ids = validate([reference_data, id_1e2_data, id_1e4_data])
    theta = reference_data[0]
    plot_cartesian(theta, source_ids, reference_data[2], id_1e2_data[2], id_1e4_data[2], order, args.output)
    plot_polar(theta, source_ids, reference_data[2], id_1e2_data[2], id_1e4_data[2], order, args.output)


if __name__ == "__main__":
    main()
