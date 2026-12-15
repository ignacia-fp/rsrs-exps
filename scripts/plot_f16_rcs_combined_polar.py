#!/usr/bin/env python3
"""Create one publication figure for the three selected F16 RCS regimes."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

cache = Path(tempfile.gettempdir()) / "rsrs-matplotlib-cache"
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_f16_rcs_threeway import load_fields, rcs_db


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "latex" / "f16_rcs_data"
OUTPUT = ROOT / "latex" / "f16_selected_regimes_rcs_polar_combined"

STYLE = {
    "reference": dict(color="#303030", linestyle="--", linewidth=1.25, alpha=0.78, zorder=4),
    "id_1e2": dict(color="#2697A5", linestyle="-", linewidth=1.25, alpha=0.78, zorder=3),
    "id_1e4": dict(color="#D65F5F", linestyle="-", linewidth=1.25, alpha=0.78, zorder=2),
}

REGIMES = (
    {
        "label": r"$\kappa L=21.4$",
        "family": "f16_kappa-1p73913_target-fmm8_sampling-fmm4",
        "run": "2026-11-09-solutions-vtu",
    },
    {
        "label": r"$\kappa L=32.8$",
        "family": "f16_kappa-2p66667_target-fmm8_sampling-fmm4",
        "run": "2026-11-09-no-plots",
    },
    {
        "label": r"$\kappa L=49.2$",
        "family": "f16_kappa-4_target-fmm8-q4_sampling-fmm3-q3",
        "run": "2026-11-10-sketch-only-preconly",
    },
)


def rcs_directory(regime: dict[str, str], tolerance: str) -> Path:
    return (
        DATA_ROOT
        / regime["family"]
        / f"id-{tolerance}__ext-1e-16__Joint__NoSymm"
        / regime["run"]
        / "postprocessing"
        / "rcs"
    )


def close_curve(theta: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(np.mod(theta, 2.0 * np.pi))
    theta_sorted = np.mod(theta, 2.0 * np.pi)[order]
    values_sorted = values[order]
    return (
        np.concatenate((theta_sorted, theta_sorted[:1] + 2.0 * np.pi)),
        np.concatenate((values_sorted, values_sorted[:1])),
    )


def discrepancy_text(approximation: np.ndarray, reference: np.ndarray) -> str:
    """Maximum pointwise dB discrepancy, normalized by reference range."""
    maximum = float(np.max(np.abs(approximation - reference)))
    reference_range = float(np.ptp(reference))
    percentage = 100.0 * maximum / reference_range if reference_range > 0.0 else float("nan")
    return rf"{maximum:.2f} dB ({percentage:.1f}\% of range)"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 9.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )

    figure = plt.figure(figsize=(7.25, 8.7))
    grid = figure.add_gridspec(
        6,
        3,
        height_ratios=(1.0, 0.18, 1.0, 0.18, 1.0, 0.18),
        left=0.105,
        right=0.985,
        bottom=0.045,
        top=0.90,
        wspace=0.34,
        hspace=0.16,
    )

    polar_axes: list[list[plt.Axes]] = []
    annotation_axes: list[list[plt.Axes]] = []
    for regime_index in range(3):
        polar_axes.append(
            [figure.add_subplot(grid[2 * regime_index, column], projection="polar") for column in range(3)]
        )
        annotation_axes.append(
            [figure.add_subplot(grid[2 * regime_index + 1, column]) for column in range(3)]
        )

    for regime_index, regime in enumerate(REGIMES):
        dir_1e2 = rcs_directory(regime, "1e-2")
        dir_1e4 = rcs_directory(regime, "1e-4")
        theta, source_ids, reference = load_fields(dir_1e4 / "rcs_xy_preconditioned.csv")
        theta_1e2, ids_1e2, inverse_1e2 = load_fields(dir_1e2 / "rcs_xy_direct_rsrs_inverse.csv")
        theta_1e4, ids_1e4, inverse_1e4 = load_fields(dir_1e4 / "rcs_xy_direct_rsrs_inverse.csv")
        if source_ids != ids_1e2 or source_ids != ids_1e4:
            raise ValueError(f"source mismatch for {regime['label']}")
        if not np.allclose(theta, theta_1e2) or not np.allclose(theta, theta_1e4):
            raise ValueError(f"angle mismatch for {regime['label']}")

        for source_index, source_id in enumerate(source_ids):
            axis = polar_axes[regime_index][source_index]
            reference_db = rcs_db(reference[source_id])
            inverse_1e2_db = rcs_db(inverse_1e2[source_id])
            inverse_1e4_db = rcs_db(inverse_1e4[source_id])
            for key, values in (
                ("reference", reference_db),
                ("id_1e2", inverse_1e2_db),
                ("id_1e4", inverse_1e4_db),
            ):
                closed_theta, closed_values = close_curve(theta, values)
                axis.plot(closed_theta, closed_values, **STYLE[key])
            axis.set_theta_zero_location("N")
            axis.set_theta_direction(-1)
            axis.grid(True, color="0.84", linewidth=0.48)
            axis.tick_params(pad=2)
            if regime_index == 0:
                axis.set_title(f"Source {source_index + 1}", pad=12)

            annotation = annotation_axes[regime_index][source_index]
            annotation.axis("off")
            annotation.text(
                0.5,
                0.72,
                rf"$\max|\Delta|$: $10^{{-2}}$  "
                + discrepancy_text(inverse_1e2_db, reference_db),
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )
            annotation.text(
                0.5,
                0.26,
                rf"$\max|\Delta|$: $10^{{-4}}$  "
                + discrepancy_text(inverse_1e4_db, reference_db),
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    row_centres = (0.767, 0.493, 0.218)
    for centre, regime in zip(row_centres, REGIMES):
        figure.text(0.028, centre, regime["label"], rotation=90, ha="center", va="center", fontsize=11)

    handles = [
        Line2D([0], [0], label="Preconditioned GMRES", **STYLE["reference"]),
        Line2D([0], [0], label=r"RSRS inverse ($\mathtt{id\_tol}=10^{-2}$)", **STYLE["id_1e2"]),
        Line2D([0], [0], label=r"RSRS inverse ($\mathtt{id\_tol}=10^{-4}$)", **STYLE["id_1e4"]),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.982))
    figure.savefig(OUTPUT.with_suffix(".png"), bbox_inches="tight")
    figure.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
