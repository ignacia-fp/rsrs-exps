"""Declarative Python-native RSRS cases and dated script rendering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import itertools
import json
from pathlib import Path
import re
import runpy
import shlex
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class Choice:
    value: str
    description: str


CATALOGS: dict[str, dict[int, Choice]] = {
    "operator": {
        0: Choice("biegrid_real_symmetric", "real transpose-symmetric BIEGrid"),
        1: Choice("biegrid_real_nonsymmetric", "real nonsymmetric BIEGrid"),
        2: Choice("biegrid_complex_symmetric", "complex transpose-symmetric BIEGrid"),
        3: Choice("biegrid_complex_nonsymmetric", "complex nonsymmetric BIEGrid"),
        4: Choice("bempp_cl_laplace_single_layer", "Bempp-cl Laplace single layer"),
        5: Choice("bempp_cl_helmholtz_combined", "Bempp-cl combined Helmholtz"),
        6: Choice("bempp_rs_laplace_single_layer", "Bempp-rs Laplace single layer"),
        7: Choice("laplace_particle_fmm", "KiFMM Laplace particle operator"),
        8: Choice("regularized_helmholtz_fmm", "regularised Helmholtz particles, selected native backend"),
        9: Choice("bempp_cl_helmholtz_combined_optimized", "fused DP0 CFIE, selected native backend"),
        10: Choice("regularized_laplace_fmm", "regularised Laplace particles, selected native backend"),
    },
    "fmm_backend": {
        0: Choice("kifmm", "optimised KiFMM (default remains unchanged)"),
        1: Choice("tetraleaf", "experimental Tetraleaf CPU bridge"),
    },
    "symmetry": {
        0: Choice("NoSymm", "general nonsymmetric"),
        1: Choice("Symmetric", "algebraic-transpose symmetric"),
        2: Choice("Hermitian", "conjugate-transpose symmetric"),
    },
    "sampling_symmetry": {
        0: Choice("auto", "infer from the operator"),
        1: Choice("symmetric", "generate Y only"),
        2: Choice("nonsymmetric", "generate Y and Z"),
        3: Choice("hermitian", "generate Y only for a Hermitian operator"),
    },
    "test_distribution": {
        0: Choice("auto", "Gaussian for real operators; circular complex Gaussian for complex operators"),
        1: Choice("gaussian", "independent real Gaussian entries"),
        2: Choice("circular_complex_gaussian", "unit-variance circular complex Gaussian entries"),
        3: Choice("sparse_jl", "sparse real Rademacher JL entries"),
        4: Choice("complex_sparse_jl", "sparse complex four-phase JL entries"),
        5: Choice("srht", "randomly signed subsampled Hadamard rows"),
    },
    "gmres": {
        0: Choice("none", "do not run GMRES"),
        1: Choice("unpreconditioned", "unpreconditioned only; no samples or factors"),
        2: Choice("preconditioned", "RSRS-preconditioned only"),
        3: Choice("both", "unpreconditioned and RSRS-preconditioned"),
    },
    "null_method": {
        0: Choice("Projection", "projector nullification"),
        1: Choice("Svd", "SVD null space"),
        2: Choice("Qr", "QR null space"),
    },
    "block_extraction": {
        0: Choice("LuLstSq", "LU regularised least squares"),
        1: Choice("Svd", "SVD least squares"),
        2: Choice("Cholesky", "Cholesky least squares for positive-definite systems"),
    },
    "pivot": {
        0: Choice("LuHybrid", "hybrid LU pivoting"),
        1: Choice("Lu", "standard LU pivoting"),
        2: Choice("DirectInverse", "direct inverse pivot solve"),
    },
    "qr": {0: Choice("RRQR", "rank-revealing QR"), 1: Choice("SRRQR", "strong RRQR")},
    "rank_picking": {
        i: Choice(value, value)
        for i, value in enumerate(("Min", "Max", "Avg", "Mid", "DoubleMin", "Tol"))
    },
    "rank_selection": {
        0: Choice("tolerance", "select rank from the ID tolerance"),
        1: Choice("fixed", "use the prescribed fixed rank"),
        2: Choice("frobenius_tolerance", "select rank using a Frobenius tail tolerance"),
        3: Choice("tolerance_with_minimum_rank", "tolerance selection with a rank floor"),
        4: Choice("tolerance_with_maximum_rank", "tolerance selection with a rank ceiling"),
    },
    "factorization": {
        0: Choice("Split", "split factorisation"),
        1: Choice("Joint", "joint factorisation"),
    },
    "batching": {
        0: Choice("historical_active_near_fields", "historical launched-box near-field coloring"),
        1: Choice("target_near_fields", "target-near-field coloring"),
        2: Choice("conservative_disjoint_near_fields", "full disjoint near-field coloring"),
        3: Choice("serial", "one cycle per batch"),
    },
    "fixed_rank_sampling": {
        0: Choice("PerLevel", "per-level sample budget"),
        1: Choice("Constant", "constant sample budget"),
    },
    "nonsymmetric_combination": {
        0: Choice("Sum", "combine Y and Z by summation"),
        1: Choice("Concat", "combine Y and Z by concatenation"),
    },
}


DEFAULTS: dict[str, Any] = {
    "resume": False,
    # These values are applied before Python starts, so BLAS and OpenMP-backed
    # kernels see them during library initialisation. ``None`` preserves the
    # surrounding shell or scheduler setting.
    "environment": {
        "OPENBLAS_NUM_THREADS": None,
        "MKL_NUM_THREADS": None,
        "OMP_NUM_THREADS": None,
        "NUMBA_NUM_THREADS": None,
        "RAYON_NUM_THREADS": None,
    },
    "execution": {
        "factor_snapshot_format": "json",
        "apply_commit_policy": "serial",
        "factorization_blas_threads": 1,
        "factorization_openmp_threads": 1,
        "rsrs_apply_blas_threads": 1,
        "rsrs_apply_openmp_threads": 1,
        "target_openmp_threads": None,
        "target_numba_threads": None,
    },
    "operator": 0,
    "operator_parameters": {"cells_per_axis": 8},
    # Optional shorthand; per-operator parameters override this bundle choice.
    "fmm_backend": None,
    # Used only to resolve an omitted fixed-rank leaf size. BIEGrid operators
    # are inferred as ``square``; mesh-backed operators should state whether
    # their degrees of freedom form a surface or a volume.
    "geometry_class": None,
    # Sample-budget planner used by the Python preflight.  ``bempp`` is the
    # historical/default planner; ``tetraleaf`` is optional and requires the
    # native extension to be built with its feature.
    "planner_backend": "bempp",
    "sampling_operator": None,
    "sampling_operator_parameters": None,
    "sample_cache": None,
    "output": None,
    "catalog": None,
    "sampling": {
        "target": 0,
        # Optional prefix to load from an existing cache.  For fixed-rank
        # plans this can be checked against the native octree budget before
        # factorization; tolerance-ranked plans are tested by RSRS itself.
        "load_count": None,
        "save_samples": True,
        # ``hdf5`` keeps only sketches in the reusable raw cache and lets
        # native RSRS compact the working copy as active DOFs disappear.
        # Ephemeral single runs select this automatically when omitted.
        "storage": "auto",
        "workers": 1,
        "batch_size": 10,
        "seed": 0,
        "test_distribution": 0,
        "sparse_inverse_density": 8,
        "generator_version": 2,
        "symmetry": 0,
        "validation": "none",
        "store_test_matrices": False,
    },
    "rsrs": {
        "oversampling": 8,
        "oversampling_diag_blocks": 16,
        "min_num_samples": 0,
        "initial_num_samples": 0,
        "tol_null": 1.0e-16,
        "tol_id": 1.0e-2,
        "tol_ext_near": 1.0e-16,
        "tol_diag_ext": 1.0e-16,
        "min_rank": 1,
        "min_level": 1,
        "max_tree_depth": 6,
        "leaf_size": None,
        "symmetry": 0,
        "fixed_rank_sampling_mode": 0,
        "nonsymmetric_id_combination": 1,
        "null_method": 0,
        "qr_method": 0,
        "near_block_extraction_method": 0,
        "diag_block_extraction_method": 0,
        "near_pivot_method": 0,
        "diagonal_pivot_method": 0,
        # Historical spellings remain accepted as aliases.
        "lu_pivot_method": 0,
        "diag_pivot_method": 0,
        "srrqr_coefficient_bound": 2.0,
        "fail_if_insufficient": True,
        "sample_rows": None,
        "rank_picking": 0,
        "rank_selection": None,
        "minimum_rank": None,
        "maximum_rank": None,
        "batching_strategy": None,
        "fact_type": 1,
        "factorization_threads": 1,
        "apply_threads": 1,
        "rayon_threads_by_level": None,
        "flush_factors": False,
        "store_far": False,
        "snapshot_tile_columns": None,
        "maximum_batch_workspace_bytes": None,
        "maximum_batch_workspace_gib": None,
        "maximum_batch_workspace_fraction": None,
        "workspace_memory_bytes": None,
        "workspace_block_columns": None,
        "adaptive_workspace": None,
        "tile_scheduling_policy": "parallelism_first",
        "reuse_worker_workspaces": True,
        "ram_workspace_policy": "compact",
        "near_pivot_shift": 0.0,
        "diagonal_pivot_shift": 0.0,
        "io": {},
        "checkpoint": "full_level",
        "factor_storage": {"mode": "in_memory"},
    },
    "diagnostics": {
        "error_probes": 30,
        "error_batch_size": 6,
        "error_seed": 1701,
        "spectral": {
            "enabled": True,
            "method": "lanczos",
            "iterations": 10,
            "block_size": 2,
            "tolerance": 1.0e-3,
            "seed": 2701,
            "log_every": 1,
        },
        "historical_errors": {
            "application_samples": 10,
            "adjoint_samples": 8,
            "seed": 3701,
        },
        "timing": {
            "include_gmres_pie": False,
            "runtime_logging": True,
        },
        "gmres": {
            "mode": 0,
            "tolerance": 1.0e-7,
            "max_iterations": 500,
            "restart": None,
            "rhs_count": 1,
            "seed": 1701,
            "log_every": 1,
        },
    },
}


_GEOMETRY_CLASS_ALIASES = {
    "square": "square",
    "2d": "square",
    "surface": "surface",
    "3d_surface": "surface",
    "volume": "volume",
    "3d_volume": "volume",
}

_FIXED_RANK_LEAF_MULTIPLIERS = {
    "square": 4,
    "surface": 6,
    "volume": 8,
}


def resolve_leaf_size(
    requested: Any,
    *,
    tol_id: Any,
    geometry_class: Any = None,
) -> int:
    """Resolve the octree leaf size using the current experiment policy.

    An explicit positive leaf size always wins. Adaptive ID uses 50 points per
    leaf. In fixed-rank mode, rank ``k`` uses ``4k`` for square/2D problems,
    ``6k`` for 3D surfaces, and ``8k`` for 3D volumes.
    """
    if requested is not None:
        leaf_size = int(requested)
        if leaf_size <= 0 or float(requested) != leaf_size:
            raise ValueError("rsrs.leaf_size must be a positive integer")
        return leaf_size

    id_value = float(tol_id)
    if id_value < 1.0:
        return 50
    rank = int(id_value)
    if rank <= 0 or id_value != rank:
        raise ValueError(
            "fixed-rank rsrs.tol_id must be a positive integer when "
            "rsrs.leaf_size is omitted"
        )
    try:
        normalized_geometry = _GEOMETRY_CLASS_ALIASES[str(geometry_class).lower()]
    except KeyError as exc:
        allowed = ", ".join(_FIXED_RANK_LEAF_MULTIPLIERS)
        raise ValueError(
            "geometry_class is required when fixed-rank rsrs.tol_id is used "
            f"without an explicit rsrs.leaf_size; choose {allowed}"
        ) from exc
    return _FIXED_RANK_LEAF_MULTIPLIERS[normalized_geometry] * rank


def _choice(catalog: str, value: Any) -> str:
    if isinstance(value, str):
        allowed_values = {item.value for item in CATALOGS[catalog].values()}
        if value in allowed_values:
            return value
    try:
        return CATALOGS[catalog][int(value)].value
    except (KeyError, TypeError, ValueError) as exc:
        allowed = ", ".join(f"{key}={item.value}" for key, item in CATALOGS[catalog].items())
        raise ValueError(f"invalid {catalog} option {value!r}; choose {allowed}") from exc


def option_guide() -> str:
    lines = ["RSRS numbered option guide", "============================"]
    for name, choices in CATALOGS.items():
        lines.extend(("", name + ":"))
        lines.extend(
            f"  {number}: {item.value} — {item.description}"
            for number, item in choices.items()
        )
    return "\n".join(lines) + "\n"


def _deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _compact_number(value: Any) -> str:
    number = float(value)
    if number == 0.0:
        return "0"
    rendered = f"{number:.0e}"
    return rendered.replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")


def _default_result_path(name: str, operator_type: str, rsrs: Mapping[str, Any]) -> str:
    formulation = _slug(operator_type)
    case = _slug(name)
    details = "__".join(
        (
            f"id-{_compact_number(rsrs['tol_id'])}",
            f"ext-{_compact_number(rsrs['tol_ext_near'])}",
            _slug(str(rsrs["fact_type"])),
            _slug(str(rsrs["symmetry"])),
        )
    )
    return f"results/experiments/{formulation}/{case}__{details}"


def compile_case(values: Mapping[str, Any], *, name: str = "case") -> dict[str, Any]:
    """Resolve numbered choices into one self-contained Python experiment case."""
    unknown = sorted(set(values) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown case keys: {unknown}")
    case = _deep_merge(DEFAULTS, values)
    # Operator constructors have unrelated parameter vocabularies.  Replacing
    # this mapping avoids leaking BIEGrid's default ``cells_per_axis`` into a
    # Bempp or KiFMM constructor.
    if "operator_parameters" in values:
        case["operator_parameters"] = dict(values["operator_parameters"])
    if "sampling_operator_parameters" in values:
        parameters = values["sampling_operator_parameters"]
        case["sampling_operator_parameters"] = (
            None if parameters is None else dict(parameters)
        )
    operator = case["operator"]
    operator_type = _choice("operator", operator) if not isinstance(operator, Mapping) else None
    operator_spec = (
        dict(operator)
        if isinstance(operator, Mapping)
        else {"operator_type": operator_type, "parameters": dict(case["operator_parameters"])}
    )
    sampling_operator = case["sampling_operator"]
    sampling_parameters = case["sampling_operator_parameters"]
    if sampling_operator is None:
        sampling_operator_spec = {
            "operator_type": operator_spec["operator_type"],
            "parameters": {
                **dict(operator_spec.get("parameters", {})),
                **({} if sampling_parameters is None else dict(sampling_parameters)),
            },
        }
    else:
        selected = sampling_operator
        if isinstance(selected, Mapping):
            if sampling_parameters is not None:
                raise ValueError(
                    "sampling_operator_parameters cannot accompany a complete "
                    "sampling_operator mapping"
                )
            sampling_operator_spec = dict(selected)
        else:
            sampling_type = _choice("operator", selected)
            parameters = dict(case["operator_parameters"])
            if sampling_parameters is not None:
                parameters.update(sampling_parameters)
            sampling_operator_spec = {
                "operator_type": sampling_type,
                "parameters": parameters,
            }
    if case['fmm_backend'] is not None:
        backend = _choice('fmm_backend', case['fmm_backend'])
        supported = {'laplace_particle_fmm', 'helmholtz_particle_fmm',
            'regularized_laplace_fmm', 'regularized_helmholtz_fmm',
            'regularized_laplace_kifmm', 'regularized_helmholtz_kifmm',
            'bempp_cl_laplace_single_layer', 'bempp_cl_helmholtz_combined',
            'bempp_cl_helmholtz_combined_optimized'}
        for spec in (operator_spec, sampling_operator_spec):
            if spec['operator_type'] not in supported:
                raise ValueError('fmm_backend requires a supported point or Bempp-cl operator')
            spec['parameters'] = dict(spec.get('parameters', {}))
            spec['parameters'].setdefault('fmm_backend', backend)
    rsrs = dict(case["rsrs"])
    for key, catalog in (
        ("symmetry", "symmetry"),
        ("fixed_rank_sampling_mode", "fixed_rank_sampling"),
        ("nonsymmetric_id_combination", "nonsymmetric_combination"),
        ("null_method", "null_method"),
        ("qr_method", "qr"),
        ("near_block_extraction_method", "block_extraction"),
        ("diag_block_extraction_method", "block_extraction"),
        ("near_pivot_method", "pivot"),
        ("diagonal_pivot_method", "pivot"),
        ("lu_pivot_method", "pivot"),
        ("diag_pivot_method", "pivot"),
        ("rank_picking", "rank_picking"),
        ("rank_selection", "rank_selection"),
        ("fact_type", "factorization"),
    ):
        # ``None`` means retain the historical inference (tol_id determines
        # fixed versus tolerance rank selection, and fact_type determines the
        # legacy batching policy).
        if isinstance(rsrs[key], Mapping):
            continue
        if rsrs[key] is not None:
            rsrs[key] = _choice(catalog, rsrs[key])
    if rsrs.get("batching_strategy") is not None:
        rsrs["batching_strategy"] = _choice("batching", rsrs["batching_strategy"])
    geometry_class = case["geometry_class"]
    if geometry_class is None and operator_spec["operator_type"].startswith("biegrid_"):
        geometry_class = "square"
    tree = {
        "max_tree_depth": int(rsrs.pop("max_tree_depth")),
        "leaf_size": resolve_leaf_size(
            rsrs.pop("leaf_size"),
            tol_id=rsrs["tol_id"],
            geometry_class=geometry_class,
        ),
    }
    # Keep planner selection outside the serde RSRS tree configuration.  It is
    # consumed by the Python sample preflight and must not reach native RSRS.
    planner_backend = str(rsrs.pop("planner_backend", case.get("planner_backend", "bempp")))
    threads = {
        "factorization_threads": int(rsrs.pop("factorization_threads")),
        "apply_threads": int(rsrs.pop("apply_threads")),
        "rayon_threads_by_level": rsrs.pop("rayon_threads_by_level", None),
    }
    rsrs.update({"schema_version": 1, "tree": tree, "threads": threads,
                 "planner_backend": planner_backend})
    sampling = dict(case["sampling"])
    sampling["symmetry"] = _choice("sampling_symmetry", sampling["symmetry"])
    sampling["test_distribution"] = _choice(
        "test_distribution", sampling.get("test_distribution", 0)
    )
    diagnostics = dict(case["diagnostics"])
    diagnostics["gmres"] = dict(diagnostics["gmres"])
    diagnostics["gmres"]["mode"] = _choice("gmres", diagnostics["gmres"]["mode"])
    mode = diagnostics["gmres"]["mode"]
    ephemeral_samples = (
        int(sampling.get("target", 0)) > 0
        and not bool(sampling.get("save_samples", True))
    )
    if mode != "unpreconditioned" and not case["sample_cache"] and not ephemeral_samples:
        raise ValueError(
            "sample_cache is required unless GMRES is unpreconditioned or newly "
            "generated samples are ephemeral"
        )
    return {
        "schema_version": 1,
        "name": name,
        "geometry_class": geometry_class,
        "resume": case["resume"],
        "operator": operator_spec,
        "sampling_operator": sampling_operator_spec,
        "sample_cache": case["sample_cache"],
        "output": case["output"]
        or _default_result_path(name, operator_spec["operator_type"], rsrs),
        "catalog": case["catalog"],
        "sampling": sampling,
        "rsrs": rsrs,
        "diagnostics": diagnostics,
        "environment": {
            str(key): value
            for key, value in dict(case["environment"]).items()
            if value is not None
        },
        "execution": dict(case["execution"]),
    }


def _expanded(test: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    base = dict(test.get("options", test))
    sweep = dict(test.get("sweep", {})) if "options" in test else {}
    if not sweep:
        yield base
        return
    for values in itertools.product(*(sweep[key] for key in sweep)):
        update: dict[str, Any] = {}
        for dotted, value in zip(sweep, values):
            target = update
            parts = dotted.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        yield _deep_merge(base, update)


def load_definition(path: Path) -> dict[str, Any]:
    if path.suffix == ".json":
        values = json.loads(path.read_text())
        return {key: value for key, value in values.items() if not key.startswith("_")}
    namespace = runpy.run_path(str(path))
    return {
        key: namespace.get(key, True if key == "SHARE_UNPRECONDITIONED" else {})
        for key in ("DEFAULTS", "TESTS", "BUNDLES", "SLURM", "SHARE_UNPRECONDITIONED", "GENERATE")
    }


def select_tests(definition: Mapping[str, Any], name: str) -> list[tuple[str, dict[str, Any]]]:
    common = dict(definition.get("DEFAULTS", {}))
    tests = definition.get("TESTS", {})
    selected = definition.get("BUNDLES", {}).get(name, [name])
    if name not in definition.get("BUNDLES", {}) and name not in tests:
        raise ValueError(f"unknown test or bundle {name!r}")
    answer = []
    for test_name in selected:
        if test_name not in tests:
            raise ValueError(f"bundle {name!r} refers to unknown test {test_name!r}")
        for number, options in enumerate(_expanded(tests[test_name]), start=1):
            expanded_name = test_name if number == 1 else f"{test_name}_{number}"
            answer.append((expanded_name, _deep_merge(common, options)))
    return answer


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    if not slug:
        raise ValueError("script name must contain a letter or number")
    return slug


def render_script(
    definition: Mapping[str, Any],
    selection: str,
    *,
    output_dir: Path,
    script_name: str,
    kind: str = "sh",
    creation_date: date | None = None,
    executable: str = "rsrs-experiment run-case",
) -> Path:
    tests = select_tests(definition, selection)
    stamp = (creation_date or date.today()).isoformat()
    extension = "sbatch" if kind == "sbatch" else "sh"
    path = output_dir / f"{_slug(script_name)}_{stamp}.{extension}"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing script: {path}")
    lines = ["#!/bin/bash"]
    if kind == "sbatch":
        lines.extend(
            f"#SBATCH --{key.replace('_', '-')}={value}"
            for key, value in definition.get("SLURM", {}).items()
            if value is not None
        )
    lines += ["", "set -euo pipefail", ""]
    baseline_outputs: dict[str, str] = {}
    share_baseline = bool(definition.get("SHARE_UNPRECONDITIONED", True))
    for test_name, options in tests:
        case = compile_case(options, name=test_name)
        if options.get("output") is None:
            case["output"] = str(Path(case["output"]) / stamp)
        gmres = case["diagnostics"]["gmres"]
        identity = json.dumps(
            [case["operator"], gmres["tolerance"], gmres["rhs_count"], gmres["seed"],
             gmres.get("rhs_source", "operator"), gmres.get("restart"), gmres.get("max_iterations")],
            sort_keys=True,
        )
        if share_baseline and gmres["mode"] == "both":
            if identity in baseline_outputs:
                gmres["mode"] = "preconditioned"
                gmres["reuse_unpreconditioned_from"] = str(
                    Path(baseline_outputs[identity]) / "solutions.h5"
                )
            else:
                baseline_outputs[identity] = case["output"]
        environment = " ".join(
            f"{key}={shlex.quote(str(value))}"
            for key, value in case.get("environment", {}).items()
        )
        command = (
            f"env {environment} {executable} "
            f"{shlex.quote(json.dumps(case, separators=(',', ':')))}"
            if environment
            else f"{executable} {shlex.quote(json.dumps(case, separators=(',', ':')))}"
        )
        lines.extend((f"echo {shlex.quote('Starting ' + test_name)}", command, ""))
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    path.chmod(0o755)
    return path
