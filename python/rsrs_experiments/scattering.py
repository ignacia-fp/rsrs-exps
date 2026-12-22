"""Bempp-cl scattering postprocessing for stored RSRS experiment solutions."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .plotting import publication_style


PLANES = ("xy", "xz", "yz")


def _directions(count: int) -> np.ndarray:
    if count == 1:
        return np.array([[1.0, 0.0, 0.0]])
    indices = np.arange(count, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / count)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    values = np.column_stack(
        (np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi))
    )
    return values / np.linalg.norm(values, axis=1)[:, None]


def _plane_directions(plane: str, angles: np.ndarray) -> np.ndarray:
    if plane == "xy":
        return np.vstack((-np.cos(angles), -np.sin(angles), np.zeros_like(angles)))
    if plane == "xz":
        return np.vstack((-np.cos(angles), np.zeros_like(angles), -np.sin(angles)))
    if plane == "yz":
        return np.vstack((np.zeros_like(angles), -np.cos(angles), -np.sin(angles)))
    raise ValueError(f"unknown plane {plane!r}")


def _plane_grid(vertices: np.ndarray, plane: str, size: int, padding: float):
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    span = upper - lower
    center = 0.5 * (lower + upper)
    axes = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
    # Use a square *physical* observation window. Equal point counts alone do
    # not make XZ/YZ square because an aircraft's vertical span is much smaller
    # than its length or width. Base both axes on the larger in-plane span and
    # then add the requested padding around that square.
    side = float(max(span[axes[0]], span[axes[1]]) * (1.0 + 2.0 * padding))
    half_side = 0.5 * side
    first = np.linspace(center[axes[0]] - half_side, center[axes[0]] + half_side, size)
    second = np.linspace(center[axes[1]] - half_side, center[axes[1]] + half_side, size)
    aa, bb = np.meshgrid(first, second, indexing="xy")
    points = np.empty((size * size, 3), dtype=float)
    points[:, axes[0]] = aa.ravel()
    points[:, axes[1]] = bb.ravel()
    points[:, axes[2]] = center[axes[2]]
    cells = []
    for row in range(size - 1):
        start = row * size
        for column in range(size - 1):
            i = start + column
            cells.append((i, i + 1, i + 1 + size, i + size))
    return points, np.asarray(cells, dtype=np.int64), (first, second), float(center[axes[2]])


def _bempp_context(definition: Mapping[str, Any]):
    from so_kernels.backends import load_bempp_cl

    spec = dict(definition["operator"])
    parameters = dict(spec["parameters"])
    if spec["operator_type"] not in {"bempp_cl_helmholtz_combined", "bempp_cl_helmholtz_combined_optimized"}:
        raise NotImplementedError("scattering postprocessing currently supports Bempp-cl Helmholtz combined")
    api = load_bempp_cl().api
    api.DEFAULT_PRECISION = parameters.get("precision", "double")
    api.GLOBAL_PARAMETERS.quadrature.regular = int(parameters.get("regular_quadrature", 4))
    api.GLOBAL_PARAMETERS.quadrature.singular = int(parameters.get("singular_quadrature", 4))
    grid = api.import_grid(str(parameters["grid"]))
    space = api.function_space(grid, "DP", 0)
    return api, grid, space, float(parameters["kappa"])


def _load_solutions(output: Path):
    import h5py

    with h5py.File(output / "solutions.h5", "r") as handle:
        rhs = np.asarray(handle["rhs"])
        solutions = {
            name: np.asarray(dataset) for name, dataset in handle["solutions"].items()
        }
    return rhs, solutions


def _require_converged_preconditioned(output: Path, source_count: int) -> list[dict[str, Any]]:
    report = json.loads((output / "solves_report.json").read_text())
    solves = list(report.get("gmres", {}).get("solves", {}).get("preconditioned", []))
    if len(solves) != source_count:
        raise ValueError(
            f"expected {source_count} preconditioned GMRES records, found {len(solves)}"
        )
    failed = [
        solve
        for solve in solves
        if int(solve.get("info", 1)) != 0
        or not np.isfinite(float(solve.get("final_true_relative_residual", np.inf)))
    ]
    if failed:
        raise ValueError(
            "RCS reference requires converged preconditioned GMRES for every source; "
            f"failed RHS indices: {[item.get('rhs') for item in failed]}"
        )
    return solves


def _write_rcs_csv(path: Path, angles: np.ndarray, fields: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["angle_rad", "angle_deg"]
    for source in range(fields.shape[1]):
        source_number = source + 1
        header.extend((f"source_{source_number:03d}_real", f"source_{source_number:03d}_imag"))
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for index, angle in enumerate(angles):
            row: list[float] = [float(angle), float(np.rad2deg(angle))]
            for source in range(fields.shape[1]):
                value = fields[index, source]
                row.extend((float(value.real), float(value.imag)))
            writer.writerow(row)


def _rcs_db(values: np.ndarray) -> np.ndarray:
    power = np.maximum(4.0 * np.pi * np.abs(values) ** 2, np.finfo(float).tiny)
    return 10.0 * np.log10(power)


def _rcs_error_statistics(fields: Mapping[str, np.ndarray]) -> list[dict[str, float]]:
    reference = _rcs_db(fields["preconditioned"])
    approximate = _rcs_db(fields["direct_rsrs_inverse"])
    return [
        {
            "source": source + 1,
            "max_abs_delta_db": float(np.max(np.abs(approximate[:, source] - reference[:, source]))),
            "rms_delta_db": float(
                np.sqrt(np.mean((approximate[:, source] - reference[:, source]) ** 2))
            ),
        }
        for source in range(reference.shape[1])
    ]


def _plot_rcs(
    path: Path,
    angles: np.ndarray,
    fields: Mapping[str, np.ndarray],
    plane: str,
    statistics: list[dict[str, float]],
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    labels = {
        "preconditioned": "Preconditioned GMRES",
        "direct_rsrs_inverse": "Approx. inverse",
    }
    styles = {"preconditioned": "-", "direct_rsrs_inverse": "--"}
    source_count = next(iter(fields.values())).shape[1]
    with publication_style():
        fig, axes = plt.subplots(source_count, 1, figsize=(6.5, 1.8 * source_count + 0.5), sharex=True)
        axes = np.atleast_1d(axes)
        for source, axis in enumerate(axes):
            for name, values in fields.items():
                axis.plot(
                    np.rad2deg(angles),
                    _rcs_db(values[:, source]),
                    color="black",
                    ls=styles[name],
                )
            axis.set_ylabel(f"S{source + 1} (dB)")
            axis.grid(True, color="0.85", lw=0.5)
            axis.set_xlim(0.0, 360.0)
            axis.text(
                0.99,
                0.04,
                rf"max $|\Delta|$ = {statistics[source]['max_abs_delta_db']:.2f} dB",
                transform=axis.transAxes,
                ha="right",
                va="bottom",
                bbox={"facecolor": "white", "edgecolor": "0.75", "pad": 2.0},
            )
        axes[-1].set_xlabel(r"Angle $\theta$ (deg)")
        fig.legend(
            [Line2D([0], [0], color="black", ls=styles[name]) for name in fields],
            [labels[name] for name in fields], loc="upper center", ncol=len(fields), frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def _plot_rcs_polar(
    path: Path,
    angles: np.ndarray,
    fields: Mapping[str, np.ndarray],
    statistics: list[dict[str, float]],
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = {"preconditioned": "-", "direct_rsrs_inverse": "--"}
    labels = {
        "preconditioned": "Preconditioned GMRES",
        "direct_rsrs_inverse": "Approx. inverse",
    }
    source_count = next(iter(fields.values())).shape[1]
    closed_angles = np.concatenate((angles, angles[:1]))
    with publication_style():
        figure, axes = plt.subplots(
            1,
            source_count,
            figsize=(3.0 * source_count, 3.15),
            subplot_kw={"projection": "polar"},
            squeeze=False,
        )
        for source, axis in enumerate(axes[0]):
            for name, values in fields.items():
                db = _rcs_db(values[:, source])
                axis.plot(
                    closed_angles,
                    np.concatenate((db, db[:1])),
                    color="black",
                    ls=styles[name],
                )
            axis.set_theta_zero_location("E")
            axis.set_theta_direction(1)
            axis.set_title(f"Source {source + 1}")
            axis.text(
                0.5,
                -0.14,
                rf"max $|\Delta|$ = {statistics[source]['max_abs_delta_db']:.2f} dB",
                transform=axis.transAxes,
                ha="center",
                va="top",
            )
        figure.legend(
            [Line2D([0], [0], color="black", ls=styles[name]) for name in fields],
            [labels[name] for name in fields],
            loc="upper center",
            ncol=2,
            frameon=False,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.90))
        figure.savefig(path, bbox_inches="tight")
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)


def _plot_field_maps(
    directory: Path,
    plane: str,
    coordinates: tuple[np.ndarray, np.ndarray],
    size: int,
    fields: Mapping[str, list[np.ndarray]],
) -> dict[str, str]:
    import matplotlib.pyplot as plt

    first, second = coordinates
    labels = {"xy": ("x", "y"), "xz": ("x", "z"), "yz": ("y", "z")}[plane]
    outputs: dict[str, str] = {}
    with publication_style():
        for name, source_fields in fields.items():
            figure, axes = plt.subplots(
                1, len(source_fields), figsize=(2.35 * len(source_fields), 2.45), squeeze=False
            )
            magnitudes = [np.abs(values).reshape(size, size) for values in source_fields]
            lower = min(float(values.min()) for values in magnitudes)
            upper = max(float(values.max()) for values in magnitudes)
            image = None
            for source, (axis, values) in enumerate(zip(axes[0], magnitudes)):
                image = axis.pcolormesh(first, second, values, shading="auto", cmap="viridis", vmin=lower, vmax=upper)
                axis.set_aspect("equal")
                axis.set_title(f"Source {source + 1}")
                axis.set_xlabel(labels[0])
                if source == 0:
                    axis.set_ylabel(labels[1])
            if image is not None:
                figure.colorbar(image, ax=axes.ravel().tolist(), label="Total field magnitude", shrink=0.82)
            destination = directory / f"field_{plane}_{name}.png"
            figure.savefig(destination, bbox_inches="tight")
            figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(figure)
            outputs[name] = str(destination)
    return outputs


def _evaluate_potential_tiles(api, space, points, kappa, coefficients, tile_points, cache_directory=None):
    """Bound dense potential assembly by observation points, reusing each tile for all RHS."""
    if tile_points < 1:
        raise ValueError("potential tile size must be positive")
    functions = [api.GridFunction(space, coefficients=coefficients[:, j]) for j in range(coefficients.shape[1])]
    shape = (len(points), len(functions))
    completed = 0
    progress = None
    if cache_directory is None:
        values = np.empty(shape, dtype=np.complex128)
    else:
        cache_directory = Path(cache_directory)
        cache_directory.mkdir(parents=True, exist_ok=True)
        signature = hashlib.sha256(b"negative-single-layer-coefficients-v1")
        signature.update(np.asarray([kappa], dtype=np.float64).tobytes())
        for data in (points, coefficients):
            data = np.ascontiguousarray(data)
            signature.update(str((data.shape, data.dtype.str)).encode())
            signature.update(data.tobytes())
        signature = signature.hexdigest()
        progress = cache_directory / "progress.json"
        data_path = cache_directory / "scattered.npy"
        if progress.exists():
            state = json.loads(progress.read_text())
            if state["signature"] != signature:
                raise ValueError("potential checkpoint does not match points, coefficients or wavenumber")
            values = np.load(data_path, mmap_mode="r+")
            completed = int(state["completed_points"])
            if values.shape != shape or values.dtype != np.complex128 or not 0 <= completed <= len(points):
                raise ValueError("invalid potential checkpoint shape or progress")
        else:
            values = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.complex128, shape=shape)
        print(f"[postprocess][potential] restored_points={completed}/{len(points)}", flush=True)
    started = time.monotonic()
    for first in range(completed, len(points), tile_points):
        last = min(first + tile_points, len(points))
        potential = api.operators.potential.helmholtz.single_layer(space, points[first:last].T, kappa)
        for j, function in enumerate(functions):
            values[first:last, j] = -np.asarray(potential * function).reshape(-1)
        del potential
        if progress is not None:
            values.flush()
            temporary = progress.with_suffix(".tmp")
            temporary.write_text(json.dumps({"signature": signature, "completed_points": last}) + "\n")
            temporary.replace(progress)
        if first == 0 or last == len(points) or (first // tile_points) % 16 == 0:
            elapsed = time.monotonic() - started
            eta = elapsed * (len(points) - last) / (last - completed)
            print(f"[postprocess][potential] points={last}/{len(points)} rhs={len(functions)} elapsed={elapsed:.1f}s eta={eta:.1f}s", flush=True)
    return values


def postprocess_scattering(
    output: Path,
    *,
    planes: tuple[str, ...] = PLANES,
    angle_count: int = 361,
    plane_points: int = 300,
    plane_padding: float = 0.75,
    include_incident: bool = True,
    generate_rcs: bool = True,
    generate_field_planes: bool = True,
    potential_tile_points: int = 64,
    destination: Path | None = None,
) -> dict[str, Any]:
    """Create RCS CSV/figures and reusable plane-field VTU files."""

    import meshio

    output = Path(output).expanduser().resolve()
    definition = json.loads((output / "case_definition.json").read_text())
    _, solutions = _load_solutions(output)
    api, grid, space, kappa = _bempp_context(definition)
    rcs_solutions = {
        key: solutions[key]
        for key in ("preconditioned", "direct_rsrs_inverse")
        if key in solutions
    }
    if set(rcs_solutions) != {"preconditioned", "direct_rsrs_inverse"}:
        raise ValueError(
            "RCS comparison requires preconditioned and direct_rsrs_inverse datasets"
        )
    field_solutions = {"preconditioned": solutions["preconditioned"]}
    source_count = rcs_solutions["preconditioned"].shape[1]
    converged_solves = _require_converged_preconditioned(output, source_count)
    incident_directions = _directions(source_count)
    root = Path(destination).expanduser().resolve() if destination is not None else output / "postprocessing"
    root.mkdir(parents=True, exist_ok=True)
    surface_data = {"normal": [np.asarray(grid.normals)]}
    for name, values in solutions.items():
        for j in range(values.shape[1]):
            prefix = f"{name}_source_{j+1:03d}"
            for suffix, data in (("real", values[:,j].real), ("imag", values[:,j].imag), ("magnitude", np.abs(values[:,j]))):
                surface_data[f"{prefix}_{suffix}"] = [data]
    meshio.write_points_cells(root / "surface.vtu", np.asarray(grid.vertices).T,
                             [("triangle", np.asarray(grid.elements).T)], cell_data=surface_data)
    report = root / "postprocessing_report.json"
    if report.is_file():
        result = json.loads(report.read_text())
        result.setdefault("rcs", {})
        result.setdefault("field_planes", {})
    else:
        result = {"rcs": {}, "field_planes": {}}
    angles = np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False)
    vertices = np.asarray(grid.vertices).T

    for plane in planes:
        if not generate_rcs:
            break
        print(f"[postprocess][rcs] plane={plane} starting", flush=True)
        observation = _plane_directions(plane, angles)
        far = api.operators.far_field.helmholtz.single_layer(space, observation, kappa)
        rcs_fields: dict[str, np.ndarray] = {}
        for name, values in rcs_solutions.items():
            columns = []
            for source in range(source_count):
                # The experiment solves the Bempp weak-form system
                # A_weak x = b_proj, so each stored solution column is a
                # coefficient vector.  Treating it as projections applies an
                # unintended inverse mass-matrix conversion.
                function = api.GridFunction(space, coefficients=values[:, source])
                columns.append(np.asarray(far * function).reshape(-1))
            field = np.column_stack(columns)
            rcs_fields[name] = field
            csv_path = root / "rcs" / f"rcs_{plane}_{name}.csv"
            _write_rcs_csv(csv_path, angles, field)
        statistics = _rcs_error_statistics(rcs_fields)
        plot_path = root / "rcs" / f"rcs_{plane}_comparison.png"
        polar_path = root / "rcs" / f"rcs_{plane}_polar.png"
        _plot_rcs(plot_path, angles, rcs_fields, plane, statistics)
        _plot_rcs_polar(polar_path, angles, rcs_fields, statistics)
        result["rcs"][plane] = {
            "cartesian_plot": str(plot_path),
            "polar_plot": str(polar_path),
            "csv": [str(p) for p in sorted((root / "rcs").glob(f"rcs_{plane}_*.csv"))],
            "error_statistics": statistics,
            "reference": "preconditioned",
            "comparison": "direct_rsrs_inverse",
            "observation_directions": {
                "xy": "(-cos(theta), -sin(theta), 0)",
                "xz": "(-cos(theta), 0, -sin(theta))",
                "yz": "(0, -cos(theta), -sin(theta))",
            }[plane],
        }
        print(f"[postprocess][rcs] plane={plane} complete", flush=True)

    for plane in planes:
        if not generate_field_planes:
            break
        print(f"[postprocess][field] plane={plane} points={plane_points} starting", flush=True)
        points, quads, coordinates, cut_coordinate = _plane_grid(
            vertices, plane, plane_points, plane_padding
        )
        fixed_axis = {"xy": "z", "xz": "y", "yz": "x"}[plane]
        print(
            f"[postprocess][field] plane={plane} cut={fixed_axis}={cut_coordinate:.8g}",
            flush=True,
        )
        point_data: dict[str, np.ndarray] = {}
        map_fields: dict[str, list[np.ndarray]] = {}
        for name, values in field_solutions.items():
            map_fields[name] = []
            scattered = _evaluate_potential_tiles(
                api, space, points, kappa, values, potential_tile_points,
                root / "potential_checkpoints" / plane / name,
            )
            for source in range(source_count):
                # As above, GMRES returns coefficients for the weak-form
                # operator; no projection-to-coefficient conversion is needed.
                # The combined-field unknown is the exterior Neumann trace.
                # With the convention used by the experiment RHS, the
                # scattered single-layer potential enters the representation
                # formula with a minus sign:
                #
                #     u_total = u_incident - S phi.
                #
                # This matches the historical F16 field exporter.  The sign
                # is immaterial for scattered-field RCS magnitudes, but it is
                # essential for the incident/scattered interference pattern.
                field = scattered[:, source]
                prefix = f"{name}_source_{source + 1:03d}"
                point_data[f"{prefix}_scattered_real"] = field.real.copy()
                point_data[f"{prefix}_scattered_imag"] = field.imag.copy()
                point_data[f"{prefix}_scattered_magnitude"] = np.abs(field)
                if include_incident:
                    field = field + np.exp(1j * kappa * (points @ incident_directions[source]))
                map_fields[name].append(field)
                prefix = f"{name}_source_{source + 1:03d}"
                point_data[f"{prefix}_real"] = field.real
                point_data[f"{prefix}_imag"] = field.imag
                point_data[f"{prefix}_magnitude"] = np.abs(field)
        vtu = root / "field_planes" / f"field_{plane}.vtu"
        vtu.parent.mkdir(parents=True, exist_ok=True)
        meshio.write_points_cells(vtu, points, [("quad", quads)], point_data=point_data)
        plot_paths = _plot_field_maps(vtu.parent, plane, coordinates, plane_points, map_fields)
        result["field_planes"][plane] = {
            "vtu": str(vtu),
            "potential_tile_points": potential_tile_points,
            "plots": plot_paths,
            "fixed_axis": fixed_axis,
            "cut_coordinate": cut_coordinate,
            "centering": "mesh_bounding_box_center",
            "grid_shape": "square",
            "padding_fraction_per_axis": plane_padding,
            "point_count_per_axis": plane_points,
            "coordinate_extents": {
                {"xy": "x", "xz": "x", "yz": "y"}[plane]: [
                    float(coordinates[0][0]),
                    float(coordinates[0][-1]),
                ],
                {"xy": "y", "xz": "z", "yz": "z"}[plane]: [
                    float(coordinates[1][0]),
                    float(coordinates[1][-1]),
                ],
            },
            "solution": "preconditioned",
            "gmres": converged_solves,
        }
        print(f"[postprocess][field] plane={plane} complete vtu={vtu}", flush=True)

    report.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[postprocess] report={report}", flush=True)
    return result
