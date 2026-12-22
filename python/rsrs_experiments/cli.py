"""Command-line interface for the reusable RSRS experiment pipeline."""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path

from .cache import SampleCache
from .calibration import calibration_parser
from .catalog import search_catalog, search_catalog_request
from .configuration import load_definition, option_guide, render_script
from .plotting import plot_error_summary, plot_gmres_residuals
from .timing import write_timing_outputs
from .scattering import postprocess_scattering
from .sampling import ParallelSamplingConfig, sample_operator


def _json(value: str) -> dict:
    if value.lstrip().startswith(("{", "[")):
        return json.loads(value)
    path = Path(value)
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    return json.loads(path.read_text()) if is_file else json.loads(value)


def _postprocessing_stop_marker() -> Path | None:
    configured = os.environ.get("RSRS_POSTPROCESSING_STOP_FILE")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend(parent / ".rsrs-stop-postprocessing" for parent in (Path.cwd(), *Path.cwd().parents))
    return next((path for path in candidates if path.exists()), None)


def _sample(args: argparse.Namespace) -> int:
    spec = {"operator_type": args.operator, "parameters": _json(args.parameters)}
    result = sample_operator(
        ParallelSamplingConfig(
            operator=spec,
            sample_count=args.samples,
            output=args.output,
            workers=args.workers,
            batch_size=args.batch_size,
            blas_threads=args.blas_threads,
            openmp_threads=args.openmp_threads,
            seed=args.seed,
            test_distribution=args.test_distribution,
            sparse_inverse_density=args.sparse_inverse_density,
            generator_version=args.generator_version,
            symmetry=args.symmetry,
            resume=not args.no_resume,
            validation=args.validate,
            validation_workers=args.validation_workers,
            validation_batch_size=args.validation_batch_size,
            validation_tolerance=args.validation_tolerance,
            store_test_matrices=args.store_test_matrices,
            workspace=args.workspace,
        )
    )
    print(result.cache.path)
    return 0


def _run(args: argparse.Namespace) -> int:
    from .runner import run_rsrs

    result = run_rsrs(
        SampleCache(args.cache),
        _json(args.options),
        output=args.output,
        error_probes=args.error_probes,
        error_batch_size=args.error_batch_size,
        error_seed=args.error_seed,
        points=args.points,
    )
    print(json.dumps(result.report["errors"], indent=2))
    return 0


def _run_case(args: argparse.Namespace) -> int:
    from .runner import run_case

    result = run_case(_json(args.case))
    report = result.report if hasattr(result, "report") else result
    print(json.dumps(report, indent=2))
    return 0


def _generate_mesh(args: argparse.Namespace) -> int:
    from .geometries import generate_mesh
    report = generate_mesh(args.geometry, args.wavenumber, args.ppwl, args.output,
                           intersection_checker=args.intersection_checker,
                           nominal_only=args.nominal_only)
    print(json.dumps(report, indent=2))
    return 0


def _run_bundle(args: argparse.Namespace) -> int:
    from .runner import run_bundle

    raw = _json(str(args.cases))
    cases = raw if isinstance(raw, list) else raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("bundle JSON must be a non-empty array or {\"cases\": [...]}")
    reports = run_bundle(cases, reports_only=True)
    print(json.dumps(reports, indent=2, default=str))
    return 0


def _plot(args: argparse.Namespace) -> int:
    print(plot_error_summary(args.report, args.output))
    return 0


def _plot_timings(args: argparse.Namespace) -> int:
    report = json.loads(args.report.read_text())
    timing = write_timing_outputs(
        args.output,
        report,
        include_gmres_pie=args.include_gmres,
    )
    print(json.dumps(timing, indent=2))
    return 0


def _options(args: argparse.Namespace) -> int:
    print(option_guide(), end="")
    return 0


def _catalog_search(args: argparse.Namespace) -> int:
    filters = {}
    for item in args.parameter:
        if "=" not in item:
            raise ValueError(f"parameter filter must be PATH=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        filters[key] = value
    rows = search_catalog(
        args.catalog,
        operator=args.formulation,
        name=args.name,
        status=args.status,
        tol_id=args.tol_id,
        tol_ext_near=args.tol_ext_near,
        kappa=args.kappa,
        contains=args.contains,
        parameter_filters=filters,
        limit=args.limit,
    )
    if args.paths:
        for row in rows:
            print(row["output"])
    elif args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("STATUS\tFORMULATION\tKAPPA\tID_TOL\tEXT_NEAR\tNAME\tOUTPUT")
        for row in rows:
            print(
                "\t".join(
                    str(row.get(key, ""))
                    for key in (
                        "status",
                        "operator_type",
                        "kappa",
                        "tol_id",
                        "tol_ext_near",
                        "name",
                        "output",
                    )
                )
            )
    return 0


def _catalog_query(args: argparse.Namespace) -> int:
    request = json.loads(args.request.expanduser().read_text())
    rows = search_catalog_request(request)
    output = str(request.get("output", "table")).lower()
    if output == "paths":
        for row in rows:
            print(row["output"])
    elif output == "json":
        print(json.dumps(rows, indent=2))
    elif output == "table":
        print("STATUS\tFORMULATION\tKAPPA\tID_TOL\tEXT_NEAR\tNAME\tOUTPUT")
        for row in rows:
            print(
                "\t".join(
                    str(row.get(key, ""))
                    for key in (
                        "status",
                        "operator_type",
                        "kappa",
                        "tol_id",
                        "tol_ext_near",
                        "name",
                        "output",
                    )
                )
            )
    else:
        raise ValueError("catalog request output must be table, paths, or json")
    return 0


def _plot_request(args: argparse.Namespace) -> int:
    stop_file = _postprocessing_stop_marker()
    if stop_file:
        print(f"[postprocess] skipped because stop marker exists: {stop_file}")
        return 0
    request = json.loads(args.request.expanduser().read_text())
    rows = search_catalog_request(request)
    if not rows:
        raise ValueError("plot request matched no experiments")
    plots = dict(request.get("plots", {}))
    destination = Path(plots.get("output_directory", "plots")).expanduser()
    if plots.get("gmres_residuals", {}).get("enabled", False):
        settings = dict(plots["gmres_residuals"])
        path = destination / settings.get("filename", "gmres_residuals.png")
        print(plot_gmres_residuals(rows, path, title=settings.get("title")))
    if plots.get("timings", {}).get("enabled", False):
        settings = dict(plots["timings"])
        timing_output = destination / settings.get("directory", "timings")
        report = rows[0].get("report", rows[0])
        print(write_timing_outputs(
            timing_output,
            report,
            include_gmres_pie=bool(settings.get("include_gmres_pie", False)),
        ))
    unsupported = [
        name
        for name in ("rcs", "field_planes")
        if dict(plots.get(name, {})).get("enabled", False)
    ]
    if unsupported:
        raise NotImplementedError(
            "catalogue selection works, but these plots still need the physical "
            f"postprocessor adapter: {', '.join(unsupported)}"
        )
    return 0


def _scattering(args: argparse.Namespace) -> int:
    stop_file = _postprocessing_stop_marker()
    if stop_file:
        print(f"[postprocess] skipped because stop marker exists: {stop_file}")
        return 0
    result = postprocess_scattering(
        args.output,
        planes=tuple(args.planes),
        angle_count=args.angles,
        plane_points=args.plane_points,
        plane_padding=args.plane_padding,
        include_incident=not args.scattered_only,
        generate_rcs=not args.skip_rcs,
        generate_field_planes=not args.skip_field_planes,
        potential_tile_points=args.potential_tile_points,
        destination=args.destination,
    )
    print(json.dumps(result, indent=2))
    return 0


def _condition(args: argparse.Namespace) -> int:
    from .conditioning import estimate_saved_case
    result = estimate_saved_case(
        args.output, destination=args.destination,
        apply_threads=args.apply_threads, target_threads=args.target_threads,
        max_iterations=args.max_iterations, inner_tolerance=args.inner_tolerance,
        outer_tolerance=args.outer_tolerance, inner_cycles=args.inner_cycles,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "converged_estimate" else 2


def _check_backends(args: argparse.Namespace) -> int:
    from so_kernels.backends import optimized_backend_provenance
    result = optimized_backend_provenance(args.fmm_backend)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    return 0


def _render(args: argparse.Namespace) -> int:
    created = date.fromisoformat(args.date) if args.date else None
    path = render_script(
        load_definition(args.config),
        args.selection,
        output_dir=args.output_dir,
        script_name=args.name,
        kind=args.kind,
        creation_date=created,
        executable=args.executable,
    )
    print(path)
    return 0


def _build(args: argparse.Namespace) -> int:
    """Render using generation settings stored inside one JSON/Python file."""
    definition = load_definition(args.config)
    raw = definition.get("GENERATE", {})
    jobs = raw if isinstance(raw, list) else [raw]
    if not jobs:
        raise ValueError("GENERATE must contain at least one generation request")
    for item in jobs:
        settings = dict(item)
        required = [key for key in ("selection", "name") if not settings.get(key)]
        if required:
            raise ValueError(
                f"GENERATE is missing required field(s): {', '.join(required)}"
            )
        created = date.fromisoformat(settings["date"]) if settings.get("date") else None
        path = render_script(
            definition,
            settings["selection"],
            output_dir=Path(settings.get("output_dir", "generated_jobs")),
            script_name=settings["name"],
            kind=settings.get("kind", "sh"),
            creation_date=created,
            executable=settings.get("executable", "rsrs-experiment run-case"),
        )
        print(path)
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="rsrs-experiment")
    commands = root.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="generate and optionally validate samples")
    sample.add_argument("--operator", required=True)
    sample.add_argument("--parameters", default="{}", help="JSON object or JSON file")
    sample.add_argument("--samples", type=int, required=True)
    sample.add_argument("--workers", type=int, default=1)
    sample.add_argument("--batch-size", type=int, default=10)
    sample.add_argument("--blas-threads", type=int, default=1)
    sample.add_argument("--openmp-threads", type=int, default=1)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument(
        "--test-distribution",
        choices=(
            "auto", "gaussian", "circular_complex_gaussian",
            "sparse_jl", "complex_sparse_jl", "srht",
        ),
        default="auto",
    )
    sample.add_argument("--sparse-inverse-density", type=int, default=8)
    sample.add_argument("--generator-version", type=int, choices=(1, 2), default=2)
    sample.add_argument("--symmetry", choices=("auto", "symmetric", "hermitian", "nonsymmetric"), default="auto")
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--no-resume", action="store_true")
    sample.add_argument("--validate", choices=("none", "sampled", "all"), default="none")
    sample.add_argument("--validation-workers", type=int)
    sample.add_argument("--validation-batch-size", type=int)
    sample.add_argument("--validation-tolerance", type=float, default=5.0e-4)
    sample.add_argument(
        "--store-test-matrices",
        action="store_true",
        help="store dense test matrices instead of regenerating the selected distribution",
    )
    sample.add_argument(
        "--workspace",
        type=Path,
        help="temporary chunk/worker workspace, preferably node-local scratch",
    )
    sample.set_defaults(handler=_sample)
    geometry = commands.add_parser("generate-mesh", help="generate a named geometry at a requested wavelength resolution")
    geometry.add_argument("--geometry", choices=("f16", "f16wt"), required=True)
    geometry.add_argument("--wavenumber", type=float, required=True)
    geometry.add_argument("--ppwl", type=float, required=True)
    geometry.add_argument("--output", type=Path, required=True)
    geometry.add_argument("--intersection-checker", type=Path)
    geometry.add_argument("--nominal-only", action="store_true", help="use Gmsh's nominal width without enforcing a longest-edge bound")
    geometry.set_defaults(handler=_generate_mesh)
    run = commands.add_parser("run", help="factorize a saved sample cache and report errors")
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--options", required=True, help="RSRS options JSON object or file")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--error-probes", type=int, default=30)
    run.add_argument("--error-batch-size", type=int, default=6)
    run.add_argument("--error-seed", type=int, default=1701)
    run.add_argument("--points", type=Path)
    run.set_defaults(handler=_run)
    case = commands.add_parser(
        "run-case", help="run one JSON-defined sampling/factorisation/solve case"
    )
    case.add_argument("case", help="JSON object or path to a JSON case")
    case.set_defaults(handler=_run_case)
    bundle = commands.add_parser(
        "run-bundle", help="run a JSON array of cases while reusing physical operators"
    )
    bundle.add_argument("cases", help="JSON array/path or {cases: [...]} file")
    bundle.set_defaults(handler=_run_bundle)
    plot = commands.add_parser("plot-errors", help="plot errors from an RSRS JSON report")
    plot.add_argument("--report", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    plot.set_defaults(handler=_plot)
    timing_plot = commands.add_parser(
        "plot-timings", help="write timing accounting and pie charts from an RSRS report"
    )
    timing_plot.add_argument("--report", type=Path, required=True)
    timing_plot.add_argument("--output", type=Path, required=True)
    timing_plot.add_argument("--include-gmres", action="store_true")
    timing_plot.set_defaults(handler=_plot_timings)
    options = commands.add_parser("options", help="print the numbered option guide")
    options.set_defaults(handler=_options)
    search = commands.add_parser(
        "search", help="search the SQLite experiment catalogue"
    )
    search.add_argument("--catalog", type=Path, default=Path("results/experiment_index.sqlite"))
    search.add_argument("--formulation", help="operator type, such as bempp_cl_helmholtz_combined")
    search.add_argument("--name")
    search.add_argument("--status")
    search.add_argument("--tol-id", type=float)
    search.add_argument("--tol-ext-near", type=float)
    search.add_argument("--kappa", type=float)
    search.add_argument("--contains", help="free-text search in the resolved case JSON")
    search.add_argument(
        "--parameter",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="exact nested case filter; repeat as needed",
    )
    search.add_argument("--limit", type=int, default=50)
    search.add_argument("--json", action="store_true", help="return definitions and reports as JSON")
    search.add_argument("--paths", action="store_true", help="return only matching output directories")
    search.set_defaults(handler=_catalog_search)
    query = commands.add_parser(
        "query", help="search the experiment catalogue using a fill-in JSON request"
    )
    query.add_argument("request", type=Path, help="catalog request JSON file")
    query.set_defaults(handler=_catalog_query)
    plot_request = commands.add_parser(
        "plot-request", help="create publication plots selected by a JSON catalogue request"
    )
    plot_request.add_argument("request", type=Path)
    plot_request.set_defaults(handler=_plot_request)
    scattering = commands.add_parser(
        "postprocess-scattering",
        help="write RCS curves and plane-field VTU files from solutions.h5",
    )
    scattering.add_argument("output", type=Path, help="completed experiment directory")
    scattering.add_argument("--planes", nargs="+", choices=("xy", "xz", "yz"), default=("xy", "xz", "yz"))
    scattering.add_argument("--angles", type=int, default=361)
    scattering.add_argument("--plane-points", type=int, default=300)
    scattering.add_argument("--potential-tile-points", type=int, default=64)
    scattering.add_argument("--destination", type=Path, help="separate postprocessing directory, preserving previous exports")
    scattering.add_argument("--plane-padding", type=float, default=0.75)
    scattering.add_argument("--scattered-only", action="store_true")
    scattering.add_argument("--skip-rcs", action="store_true")
    scattering.add_argument("--skip-field-planes", action="store_true")
    scattering.set_defaults(handler=_scattering)
    condition = commands.add_parser(
        "estimate-condition", help="separately estimate original-target conditioning using saved factors",
    )
    condition.add_argument("output", type=Path, help="experiment directory containing saved factors")
    condition.add_argument("--destination", type=Path, help="independent checkpoint/report directory")
    condition.add_argument("--max-iterations", type=int, default=40)
    condition.add_argument("--inner-tolerance", type=float, default=1e-10)
    condition.add_argument("--outer-tolerance", type=float, default=1e-3)
    condition.add_argument("--inner-cycles", type=int, default=100)
    condition.add_argument("--apply-threads", type=int)
    condition.add_argument("--target-threads", type=int)
    condition.set_defaults(handler=_condition)
    backend_check = commands.add_parser("check-backends", help="verify actual optimized backend paths, native ABI and threading")
    backend_check.add_argument("--output", type=Path)
    backend_check.add_argument("--fmm-backend", choices=('kifmm', 'tetraleaf'), default='kifmm')
    backend_check.set_defaults(handler=_check_backends)
    build = commands.add_parser(
        "build", help="build a script using settings contained in one configuration file"
    )
    build.add_argument("config", type=Path, help="fill-in JSON or Python configuration")
    build.set_defaults(handler=_build)
    render = commands.add_parser("render", help="render a named test or bundle as a dated script")
    render.add_argument("--config", type=Path, required=True, help="Python or JSON experiment dictionary")
    render.add_argument("--selection", required=True, help="name in TESTS or BUNDLES")
    render.add_argument("--name", required=True, help="user-facing filename prefix")
    render.add_argument("--kind", choices=("sh", "sbatch"), default="sh")
    render.add_argument("--output-dir", type=Path, default=Path("generated_jobs"))
    render.add_argument("--date", help="override creation date (YYYY-MM-DD)")
    render.add_argument("--executable", default="rsrs-experiment run-case", help="driver command")
    render.set_defaults(handler=_render)
    calibration_parser(commands)
    return root


def main() -> int:
    args = parser().parse_args()
    return int(args.handler(args))
