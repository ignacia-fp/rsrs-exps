#!/usr/bin/env python3
"""Render the six-panel F16 total-field figure from XY/XZ VTU planes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import meshio
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xy", type=Path, required=True)
    parser.add_argument("--xz", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def triangles(mesh: meshio.Mesh) -> np.ndarray:
    blocks = [cell.data for cell in mesh.cells if cell.type == "triangle"]
    if not blocks:
        raise ValueError("geometry does not contain triangle cells")
    return np.vstack(blocks)


def plane_image(mesh: meshio.Mesh, source: int, plane: str):
    axes = {"xy": (0, 1), "xz": (0, 2)}[plane]
    points = mesh.points
    first = np.unique(points[:, axes[0]])
    second = np.unique(points[:, axes[1]])
    if first.size * second.size != points.shape[0]:
        raise ValueError(f"{plane} points do not form a rectangular grid")
    values = mesh.point_data[
        f"preconditioned_source_{source:03d}_magnitude"
    ].reshape(second.size, first.size)
    return first, second, values


def visible_geometry(
    points: np.ndarray, cells: np.ndarray, plane: str
) -> tuple[mtri.Triangulation, np.ndarray]:
    axes = {"xy": (0, 1), "xz": (0, 2)}[plane]
    view = {"xy": np.array([0.0, 0.0, 1.0]), "xz": np.array([0.0, -1.0, 0.0])}[plane]
    a = points[cells[:, 1]] - points[cells[:, 0]]
    b = points[cells[:, 2]] - points[cells[:, 0]]
    normals = np.cross(a, b)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    normals[valid] /= lengths[valid, None]
    facing = (normals @ view) > 1.0e-6
    cells = cells[facing]
    normals = normals[facing]
    light = np.array([-0.35, -0.25, 0.90])
    light /= np.linalg.norm(light)
    illumination = np.clip(np.abs(normals @ light), 0.0, 1.0)
    shade = 0.18 + 0.78 * illumination
    triangulation = mtri.Triangulation(points[:, axes[0]], points[:, axes[1]], cells)
    return triangulation, shade


def main() -> None:
    args = parse_args()
    xy = meshio.read(args.xy)
    xz = meshio.read(args.xz)
    geometry = meshio.read(args.geometry)
    geom_points = np.asarray(geometry.points)
    geom_cells = triangles(geometry)

    field_values = []
    plane_data = {}
    for plane, mesh in (("xy", xy), ("xz", xz)):
        for source in range(1, 4):
            data = plane_image(mesh, source, plane)
            plane_data[(plane, source)] = data
            field_values.append(data[2].ravel())
    combined = np.concatenate(field_values)
    visible = combined[combined > 5.0e-2]
    max_deviation = max(
        0.35,
        float(np.percentile(np.abs(visible - 1.0), 98.5)),
    )
    max_deviation = min(max_deviation, 0.65)
    vmin = 1.0 - max_deviation
    vmax = 1.0 + max_deviation
    field_norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    aircraft_cmap = LinearSegmentedColormap.from_list(
        "aircraft_grey",
        ("#3f4854", "#87919d", "#d8dce1", "#f7f8f9"),
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.25), constrained_layout=True)
    images = []
    geometry_views = {
        plane: visible_geometry(geom_points, geom_cells, plane)
        for plane in ("xy", "xz")
    }
    for row, plane in enumerate(("xy", "xz")):
        triangulation, shade = geometry_views[plane]
        for column, source in enumerate(range(1, 4)):
            ax = axes[row, column]
            first, second, values = plane_data[(plane, source)]
            image = ax.pcolormesh(
                first,
                second,
                values,
                shading="auto",
                cmap="RdYlBu_r",
                norm=field_norm,
                rasterized=True,
            )
            images.append(image)
            ax.tripcolor(
                triangulation,
                facecolors=shade,
                shading="flat",
                cmap=aircraft_cmap,
                vmin=0.0,
                vmax=1.0,
                edgecolors=(0.20, 0.23, 0.27, 0.16),
                linewidth=0.05,
                rasterized=True,
                zorder=3,
            )
            ax.set_aspect("equal")
            ax.set_xlim(first[0], first[-1])
            ax.set_ylim(second[0], second[-1])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"Source {source}", fontsize=13, fontweight="bold", pad=8)

    fig.text(0.012, 0.69, "XY plane", rotation=90, va="center", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.28, "XZ plane", rotation=90, va="center", ha="center", fontsize=13, fontweight="bold")
    colorbar = fig.colorbar(images[0], ax=axes, orientation="horizontal", fraction=0.035, pad=0.035, aspect=45)
    colorbar.set_label(r"Total field magnitude $|u|$")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.output} and {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
