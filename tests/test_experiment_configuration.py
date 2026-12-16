from datetime import date
import json
from pathlib import Path

import pytest

from rsrs_experiments.configuration import (
    compile_case,
    render_script,
    resolve_leaf_size,
    select_tests,
)
from rsrs_experiments.cli import main
import rsrs_experiments.runner as runner


def base_case(**updates):
    values = {
        "operator": 3,
        "operator_parameters": {"cells_per_axis": 4},
        "sample_cache": "results/sample_cache/biegrid",
        "sampling": {"target": 100, "workers": 2, "validation": "sampled"},
        "rsrs": {"symmetry": 0, "nonsymmetric_id_combination": 1},
        "diagnostics": {"gmres": {"mode": 3, "tolerance": 1.0e-7}},
    }
    values.update(updates)
    return values


def test_numbered_options_compile_to_python_case():
    case = compile_case(base_case(), name="complex")
    assert case["operator"]["operator_type"] == "biegrid_complex_nonsymmetric"
    assert case["rsrs"]["nonsymmetric_id_combination"] == "Concat"
    assert case["rsrs"]["symmetry"] == "NoSymm"
    assert case["diagnostics"]["gmres"]["mode"] == "both"
    assert case["sampling"]["target"] == 100
    assert case["geometry_class"] == "square"
    assert case["rsrs"]["tree"]["leaf_size"] == 50
    assert case["output"] == (
        "results/experiments/biegrid_complex_nonsymmetric/"
        "complex__id-1e-2__ext-1e-16__Joint__NoSymm"
    )


def test_native_batching_and_rank_selection_options_are_exposed():
    case = compile_case(
        base_case(
            rsrs={
                "tol_id": 1.0e-4,
                "batching_strategy": 1,
                "rank_selection": 3,
                "minimum_rank": 4,
            }
        ),
        name="native-options",
    )
    assert case["rsrs"]["batching_strategy"] == "target_near_fields"
    assert case["rsrs"]["rank_selection"] == "tolerance_with_minimum_rank"
    assert case["rsrs"]["minimum_rank"] == 4


def test_native_rank_mapping_is_preserved():
    case = compile_case(
        base_case(
            rsrs={
                "rank_selection": {"type": "frobenius_tolerance", "tolerance": 1.0e-5}
            }
        ),
        name="native-rank-mapping",
    )
    assert case["rsrs"]["rank_selection"] == {
        "type": "frobenius_tolerance",
        "tolerance": 1.0e-5,
    }


def test_runner_maps_native_batching_and_rank_policies():
    native, _ = runner._native_rsrs_configuration(
        {
            "tol_id": 1.0e-4,
            "rank_selection": "tolerance_with_maximum_rank",
            "maximum_rank": 32,
            "batching_strategy": "TargetNearFields",
        }
    )
    assert native["rank"] == {
        "type": "tolerance_with_maximum_rank",
        "tolerance": 1.0e-4,
        "maximum_rank": 32,
    }
    assert native["batching_strategy"] == "target_near_fields"


@pytest.mark.parametrize(
    ("geometry_class", "expected"),
    (("square", 240), ("surface", 360), ("volume", 480)),
)
def test_fixed_rank_leaf_size_depends_on_geometry(geometry_class, expected):
    assert resolve_leaf_size(None, tol_id=60, geometry_class=geometry_class) == expected


def test_explicit_leaf_size_overrides_fixed_rank_policy():
    assert resolve_leaf_size(123, tol_id=60, geometry_class="surface") == 123


def test_adaptive_leaf_size_is_geometry_independent():
    assert resolve_leaf_size(None, tol_id=1.0e-4) == 50


def test_biegrid_fixed_rank_infers_square_geometry():
    case = compile_case(base_case(rsrs={"tol_id": 60}), name="fixed-rank")
    assert case["geometry_class"] == "square"
    assert case["rsrs"]["tree"]["leaf_size"] == 240


def test_mesh_fixed_rank_requires_geometry_or_explicit_leaf_size():
    with pytest.raises(ValueError, match="geometry_class is required"):
        compile_case(
            base_case(
                operator=5,
                operator_parameters={"grid_path": "f16.msh"},
                rsrs={"tol_id": 60},
            ),
            name="fixed-rank-surface",
        )


def test_mesh_fixed_rank_uses_surface_policy():
    case = compile_case(
        base_case(
            operator=5,
            operator_parameters={"grid_path": "f16.msh"},
            geometry_class="surface",
            rsrs={"tol_id": 60},
        ),
        name="fixed-rank-surface",
    )
    assert case["rsrs"]["tree"]["leaf_size"] == 360


def test_native_thread_environment_is_preserved_in_case():
    case = compile_case(
        base_case(
            environment={
                "OPENBLAS_NUM_THREADS": 8,
                "MKL_NUM_THREADS": 8,
                "OMP_NUM_THREADS": 4,
            }
        )
    )
    assert case["environment"] == {
        "OPENBLAS_NUM_THREADS": 8,
        "MKL_NUM_THREADS": 8,
        "OMP_NUM_THREADS": 4,
    }


def test_rsrs_process_keeps_openmp_serial_for_rayon_workers():
    process_environment = runner._process_environment_for_rsrs(
        {
            "OPENBLAS_NUM_THREADS": 64,
            "OMP_NUM_THREADS": 64,
            "NUMBA_NUM_THREADS": 64,
            "RAYON_NUM_THREADS": 64,
        },
        {
            "factorization_openmp_threads": 1,
            "target_openmp_threads": 64,
        },
    )
    assert process_environment["OPENBLAS_NUM_THREADS"] == "64"
    assert process_environment["OMP_NUM_THREADS"] == "1"
    assert process_environment["NUMBA_NUM_THREADS"] == "64"
    assert process_environment["RAYON_NUM_THREADS"] == "64"


def test_rendered_script_applies_native_threads_before_python_starts(tmp_path):
    definition = {
        "DEFAULTS": base_case(
            environment={"OPENBLAS_NUM_THREADS": 6, "OMP_NUM_THREADS": 3}
        ),
        "TESTS": {"threaded": {}},
        "BUNDLES": {"all": ["threaded"]},
    }
    path = render_script(
        definition,
        "all",
        output_dir=tmp_path,
        script_name="threaded",
        creation_date=date(2026, 11, 8),
    )
    text = path.read_text()
    assert "env OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=3 rsrs-experiment" in text
    assert "export OPENBLAS_NUM_THREADS=1" not in text


def test_operator_parameters_replace_unrelated_defaults():
    case = compile_case(
        base_case(
            operator=6,
            operator_parameters={"refinement_level": 0, "expansion_order": 4},
        ),
        name="bempp-rs",
    )
    assert case["operator"]["parameters"] == {
        "refinement_level": 0,
        "expansion_order": 4,
    }


def test_sampling_and_target_operators_can_use_different_parameters():
    case = compile_case(
        base_case(
            operator=7,
            operator_parameters={
                "sources": [[0.0, 0.0, 0.0]],
                "targets": [[0.0, 0.0, 0.0]],
                "expansion_order": 8,
            },
            sampling_operator_parameters={
                "expansion_order": 4,
            },
        ),
        name="mixed-order",
    )
    assert case["operator"]["parameters"]["expansion_order"] == 8
    assert case["sampling_operator"]["parameters"]["expansion_order"] == 4
    assert case["sampling_operator"]["parameters"]["sources"] == [[0.0, 0.0, 0.0]]


def test_ephemeral_sampling_does_not_require_a_cache_path():
    case = compile_case(
        base_case(
            sample_cache=None,
            sampling={"target": 128, "save_samples": False},
        ),
        name="ephemeral",
    )
    assert case["sample_cache"] is None
    assert case["sampling"]["save_samples"] is False


def test_ephemeral_samples_are_removed_after_the_run(monkeypatch, tmp_path):
    observed: dict[str, Path] = {}
    sentinel = object()

    def fake_sample(config):
        observed["cache"] = Path(config.output)
        assert observed["cache"].is_dir()
        (observed["cache"] / "generated").write_text("temporary")

    def fake_run(cache, *_args, **_kwargs):
        assert Path(cache) == observed["cache"]
        assert (Path(cache) / "generated").is_file()
        return sentinel

    monkeypatch.setattr(runner, "sample_operator", fake_sample)
    monkeypatch.setattr(runner, "run_rsrs", fake_run)
    result = runner.run_case(
        compile_case(
            base_case(
                sample_cache=None,
                output=str(tmp_path / "result"),
                sampling={"target": 128, "save_samples": False},
            ),
            name="ephemeral",
        )
    )
    assert result is sentinel
    assert not observed["cache"].exists()


def test_unpreconditioned_case_needs_no_cache_or_sampling():
    case = compile_case(
        {
            "operator": 0,
            "operator_parameters": {"cells_per_axis": 4},
            "sample_cache": None,
            "diagnostics": {"gmres": {"mode": 1}},
        },
        name="baseline",
    )
    assert case["diagnostics"]["gmres"]["mode"] == "unpreconditioned"


def test_bundle_sweep_and_dated_slurm_render(tmp_path):
    definition = {
        "DEFAULTS": base_case(),
        "TESTS": {
            "a": {
                "options": {},
                "sweep": {"rsrs.tol_ext_near": [1.0e-8, 1.0e-16]},
            }
        },
        "BUNDLES": {"all": ["a"]},
        "SLURM": {"job_name": "check", "cpus_per_task": 4},
    }
    assert [name for name, _ in select_tests(definition, "all")] == ["a", "a_2"]
    path = render_script(
        definition,
        "all",
        output_dir=tmp_path,
        script_name="my run",
        kind="sbatch",
        creation_date=date(2026, 11, 7),
    )
    text = path.read_text()
    assert "#SBATCH --cpus-per-task=4" in text
    assert text.count("rsrs-experiment run-case") == 2
    cases = [
        json.loads(line.split("run-case ", 1)[1].strip("'"))
        for line in text.splitlines()
        if "rsrs-experiment run-case" in line
    ]
    assert cases[0]["diagnostics"]["gmres"]["mode"] == "both"
    assert cases[1]["diagnostics"]["gmres"]["mode"] == "preconditioned"
    assert cases[1]["diagnostics"]["gmres"]["reuse_unpreconditioned_from"] == str(
        Path(cases[0]["output"]) / "solutions.h5"
    )
    assert cases[0]["output"].endswith("/2026-11-07")
    assert "biegrid_complex_nonsymmetric" in cases[0]["output"]
    with pytest.raises(FileExistsError):
        render_script(
            definition,
            "all",
            output_dir=tmp_path,
            script_name="my run",
            kind="sbatch",
            creation_date=date(2026, 11, 7),
        )


def test_unknown_numeric_choice_is_rejected():
    with pytest.raises(ValueError, match="invalid symmetry option"):
        compile_case(base_case(rsrs={"symmetry": 99}))


def test_json_build_generates_bundle(tmp_path, monkeypatch):
    config = tmp_path / "jobs.json"
    config.write_text(
        json.dumps(
            {
                "GENERATE": {
                    "selection": "all",
                    "name": "bundle",
                    "kind": "sh",
                    "output_dir": str(tmp_path),
                },
                "DEFAULTS": base_case(),
                "TESTS": {"a": {}, "b": {"rsrs": {"tol_id": 1.0e-4}}},
                "BUNDLES": {"all": ["a", "b"]},
            }
        )
    )
    monkeypatch.setattr("sys.argv", ["rsrs-experiment", "build", str(config)])
    assert main() == 0
    bundle = next(tmp_path.glob("bundle_*.sh"))
    assert bundle.read_text().count("rsrs-experiment run-case") == 2
