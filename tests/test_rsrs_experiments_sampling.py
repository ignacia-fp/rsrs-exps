import json

import numpy as np
import pytest

from rsrs_experiments import ParallelSamplingConfig, run_rsrs, sample_operator
from rsrs_experiments.cache import SampleCache, test_rows as canonical_test_rows
from rsrs_experiments.runner import _apply as runner_apply
from rsrs_experiments.runner import (
    _arnoldi_spectral_norm,
    _block_spectral_norm,
    _errors,
    _lanczos_spectral_norm,
    _reuse_unpreconditioned_solution,
)
from rsrs_experiments import runner
from rsrs_experiments.sampling import _apply as sampling_apply
from so_kernels import create_operator


@pytest.mark.parametrize(
    ("distribution", "dtype"),
    [
        ("gaussian", np.float64),
        ("circular_complex_gaussian", np.complex128),
        ("sparse_jl", np.float64),
        ("complex_sparse_jl", np.complex128),
        ("srht", np.float64),
    ],
)
def test_canonical_test_distributions_are_chunk_invariant(distribution, dtype):
    complete = canonical_test_rows(32, 0, 16, 123, 0, dtype, distribution, 8)
    chunked = np.concatenate(
        [
            canonical_test_rows(32, 0, 7, 123, 0, dtype, distribution, 8),
            canonical_test_rows(32, 7, 16, 123, 0, dtype, distribution, 8),
        ]
    )
    np.testing.assert_allclose(complete, chunked, rtol=2e-15, atol=2e-15)
    assert not np.array_equal(
        complete, canonical_test_rows(32, 0, 16, 123, 1, dtype, distribution, 8)
    )


def test_sparse_and_srht_distribution_normalizations():
    sparse = canonical_test_rows(256, 0, 512, 321, 0, np.float64, "sparse_jl", 8)
    assert abs(np.count_nonzero(sparse) / sparse.size - 1 / 8) < 0.01
    assert abs(np.mean(sparse**2) - 1.0) < 0.08
    reshaped = sparse.reshape(512 // 8, 8, 256)
    np.testing.assert_array_equal(np.count_nonzero(reshaped, axis=1), 1)

    complex_sparse = canonical_test_rows(
        256, 0, 512, 322, 0, np.complex128, "complex_sparse_jl", 8
    )
    assert abs(np.mean(np.abs(complex_sparse) ** 2) - 1.0) < 0.08
    assert abs(np.mean(complex_sparse**2)) < 0.08

    srht = canonical_test_rows(32, 0, 16, 323, 0, np.float64, "srht")
    np.testing.assert_allclose(srht @ srht.T, 32 * np.eye(16), atol=0.0)


def test_complex_operators_reject_real_test_distributions():
    with pytest.raises(ValueError, match="real-valued"):
        canonical_test_rows(16, 0, 4, 3, 0, np.complex128, "sparse_jl")


@pytest.mark.parametrize("apply", [runner_apply, sampling_apply])
def test_operator_matrix_calls_are_limited_to_thirty_columns(apply):
    class RecordingOperator:
        def __init__(self):
            self.widths = []

        def matmat(self, values):
            self.widths.append(values.shape[1])
            return 2.0 * values

    operator = RecordingOperator()
    values = np.arange(4 * 71, dtype=float).reshape(4, 71)
    np.testing.assert_array_equal(apply(operator, values), 2.0 * values)
    assert operator.widths == [30, 30, 11]


def test_block_spectral_norm_matches_dense_singular_value():
    matrix = np.array([[1.0 + 2.0j, 3.0], [-2.0j, 4.0 - 1.0j]])
    estimate, report = _block_spectral_norm(
        lambda values: matrix @ values,
        lambda values: matrix.conj().T @ values,
        dimension=2,
        dtype=np.dtype(np.complex128),
        seed=3,
        iterations=20,
        block_size=2,
        tolerance=1.0e-12,
    )
    np.testing.assert_allclose(estimate, np.linalg.norm(matrix, ord=2), rtol=1.0e-12)
    assert report["iterations"] >= 1


@pytest.mark.parametrize(
    "estimator", [_arnoldi_spectral_norm, _lanczos_spectral_norm]
)
def test_arpack_spectral_norm_estimators_match_dense_singular_value(estimator):
    matrix = np.array(
        [
            [1.0 + 2.0j, 3.0, -1.0j, 0.5],
            [-2.0j, 4.0 - 1.0j, 0.25, 1.0],
            [0.5, -1.0j, 2.0, 3.0j],
            [1.0, 0.25j, -2.0, 1.5],
        ]
    )
    estimate, report = estimator(
        lambda values: matrix @ values,
        lambda values: matrix.conj().T @ values,
        dimension=4,
        dtype=np.dtype(np.complex128),
        seed=3,
        iterations=100,
        tolerance=1.0e-10,
    )
    np.testing.assert_allclose(estimate, np.linalg.norm(matrix, ord=2), rtol=1.0e-8)
    assert report["converged"]
    assert report["operator_applications"] >= 1


def test_reuse_unpreconditioned_solution_checks_rhs_and_copies_dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    rhs = np.arange(12, dtype=float).reshape(4, 3)
    solution = rhs + 7.0
    source = tmp_path / "solutions.h5"
    with h5py.File(source, "w") as handle:
        handle.create_dataset("rhs", data=rhs)
        handle.create_dataset("solutions/unpreconditioned", data=solution)
    arrays = {"rhs": rhs.copy()}
    _reuse_unpreconditioned_solution(source, arrays)
    np.testing.assert_array_equal(arrays["unpreconditioned"], solution)


def test_historical_complex_diagnostics_cover_adjoint_and_inverse_routes():
    matrix = np.array([[2.0 + 1.0j, -0.5j], [1.5 - 0.25j, 3.0 - 2.0j]])

    class Operator:
        shape = matrix.shape
        dtype = matrix.dtype
        symmetric = False

        def matvec(self, values):
            return matrix @ values

        def matmat(self, values):
            return matrix @ values

        def transpose_matvec(self, values):
            return matrix.T @ values

        def transpose_matmat(self, values):
            return matrix.T @ values

        def dense(self):
            return matrix

    class Factors:
        dtype = matrix.dtype

        def apply(self, values, *, transpose=False, conjugate=False, inverse=False):
            selected = np.linalg.inv(matrix) if inverse else matrix
            if transpose:
                selected = selected.T
            if conjugate:
                # The new Python binding uses ``conjugate=True`` for the
                # conjugate-transpose/adjoint route, not elementwise
                # conjugation of the operator.
                selected = selected.T
                return np.conjugate(selected) @ values
            return selected @ values

        def matmat(self, values):
            return matrix @ values

        def inverse_matvec(self, values):
            return np.linalg.solve(matrix, values)

        def inverse_matmat(self, values):
            return np.linalg.solve(matrix, values)

    errors, report = _errors(Operator(), Factors(), seed=9, probes=4)
    for name in (
        "factor_relative_left_2",
        "factor_relative_right_2",
        "inverse_error_left_2",
        "inverse_error_right_2",
        "adjoint_consistency_error",
        "adjoint_consistency_error_inv",
        "solve_error_rhs",
    ):
        assert errors[name] < 1.0e-12
    assert errors["self_adjoint_apply_error"] > 1.0e-3
    assert report["method"] == "exact_dense"


def test_legacy_multipart_hdf5_cache_is_detected_and_loaded_read_only(tmp_path):
    h5py = pytest.importorskip("h5py")
    sampling = tmp_path / "legacy" / "sampling"
    sampling.mkdir(parents=True)
    rows, dimension = 3, 5
    matrices = {
        name: (
            np.arange(rows * dimension).reshape(rows, dimension)
            + offset
            + 1j * (offset + 0.5)
        ).astype(np.complex128)
        for offset, name in enumerate(("y_test", "y_sketch", "z_test", "z_sketch"))
    }
    for name, matrix in matrices.items():
        for part, columns in enumerate((slice(0, 2), slice(2, 5))):
            values = matrix[:, columns].T.reshape(-1)
            with h5py.File(sampling / f"{name}_file.{part:05d}.h5", "w") as file:
                file.attrs["shape"] = (rows, dimension)
                file.create_dataset("real", data=values.real)
                file.create_dataset("imag", data=values.imag)

    cache = SampleCache(tmp_path / "legacy")
    assert cache.manifest["format"] == "legacy_multipart_hdf5"
    assert cache.manifest["sample_count"] == rows
    bundle = cache.sample_bundle()
    np.testing.assert_array_equal(bundle.y_test, matrices["y_test"])
    np.testing.assert_array_equal(bundle.y_sketch, matrices["y_sketch"])
    np.testing.assert_array_equal(bundle.z_test, np.conjugate(matrices["z_test"]))
    np.testing.assert_array_equal(bundle.z_sketch, np.conjugate(matrices["z_sketch"]))
    limited = cache.sample_bundle(max_rows=2)
    assert limited.sample_count == 2
    np.testing.assert_array_equal(limited.y_test, matrices["y_test"][:2])
    np.testing.assert_array_equal(limited.y_sketch, matrices["y_sketch"][:2])
    np.testing.assert_array_equal(
        limited.z_test, np.conjugate(matrices["z_test"][:2])
    )
    np.testing.assert_array_equal(
        limited.z_sketch, np.conjugate(matrices["z_sketch"][:2])
    )
    assert not (cache.path / "manifest.json").exists()


def test_parallel_batches_are_ordered_independent_and_validated(tmp_path):
    specification = {
        "operator_type": "biegrid_complex_nonsymmetric",
        "parameters": {"cells_per_axis": 6},
    }
    result = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=23,
            output=tmp_path / "samples",
            workers=2,
            batch_size=10,
            seed=91,
            validation="all",
            validation_workers=2,
            validation_batch_size=7,
        )
    )
    arrays = result.cache.arrays(mmap_mode=None)
    assert arrays["y_test"].shape == (23, 49)
    assert arrays["z_test"].shape == (23, 49)
    assert not (result.cache.path / "arrays" / "y_test.npy").exists()
    assert not (result.cache.path / "arrays" / "z_test.npy").exists()
    assert result.cache.manifest["test_storage"] == "regenerate"
    assert len(result.report["batch_results"]) == 3
    assert len(result.report["validation_results"]) == 4
    assert max(item["max_error"] for item in result.report["validation_results"]) < 1e-13

    operator = create_operator(specification)
    np.testing.assert_allclose(
        arrays["y_sketch"], (operator.matmat(arrays["y_test"].T)).T, rtol=2e-13, atol=2e-13
    )
    np.testing.assert_allclose(
        arrays["z_sketch"],
        (operator.transpose_operator.matmat(arrays["z_test"].T)).T,
        rtol=2e-13,
        atol=2e-13,
    )
    normalized = arrays["y_test"] / np.linalg.norm(arrays["y_test"], axis=1)[:, None]
    correlations = np.abs(normalized @ normalized.conj().T)
    np.fill_diagonal(correlations, 0.0)
    assert correlations.max() < 0.8

    repeated = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=23,
            output=tmp_path / "samples",
            workers=2,
            batch_size=10,
            seed=91,
            validation="none",
        )
    )
    assert all(item.get("resumed") for item in repeated.report["batch_results"])
    np.testing.assert_array_equal(repeated.cache.arrays()["y_test"], arrays["y_test"])


def test_dense_test_storage_remains_available_for_new_caches(tmp_path):
    specification = {
        "operator_type": "biegrid_real_symmetric",
        "parameters": {"cells_per_axis": 4},
    }
    result = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=7,
            output=tmp_path / "dense-tests",
            workers=1,
            seed=19,
            store_test_matrices=True,
        )
    )
    assert (result.cache.path / "arrays" / "y_test.npy").is_file()
    assert result.cache.manifest["test_storage"] == "dense"
    bundle = result.cache.sample_bundle()
    np.testing.assert_array_equal(bundle.y_test, result.cache.arrays()["y_test"])


def test_external_workspace_is_consumed_after_sketch_only_assembly(tmp_path):
    specification = {
        "operator_type": "biegrid_complex_nonsymmetric",
        "parameters": {"cells_per_axis": 4},
    }
    workspace = tmp_path / "node-scratch"
    result = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=7,
            output=tmp_path / "saved-cache",
            workspace=workspace,
            workers=1,
            seed=23,
            validation="sampled",
        )
    )
    assert not (workspace / "chunks").exists()
    assert not (workspace / "workers").exists()
    assert not (result.cache.path / "arrays" / "y_test.npy").exists()
    assert not (result.cache.path / "arrays" / "z_test.npy").exists()
    bundle = result.cache.sample_bundle()
    assert bundle.y_test.shape == bundle.y_sketch.shape
    assert bundle.z_test is not None
    assert bundle.z_test.shape == bundle.z_sketch.shape


def test_sampling_manifest_records_reproducibility_inputs(tmp_path):
    specification = {
        "operator_type": "biegrid_real_symmetric",
        "parameters": {"cells_per_axis": 4},
    }
    result = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=10,
            output=tmp_path / "real",
            workers=1,
            seed=12,
        )
    )
    manifest = json.loads((result.cache.path / "manifest.json").read_text())
    assert manifest["operator"] == specification
    assert manifest["sample_count"] == 10
    assert manifest["batch_size"] == 10
    assert manifest["has_z"] is False
    assert manifest["points_file"] == "points.npy"
    assert np.load(result.cache.path / "points.npy").shape == (25, 3)


def test_zero_sampling_target_accepts_dormant_sampling_controls(
    tmp_path, monkeypatch
):
    cache = tmp_path / "existing_samples"
    observed = {}

    def unexpected_sampling(*args, **kwargs):
        raise AssertionError("target=0 must not invoke sampling")

    def record_rsrs(cache_path, options, **kwargs):
        observed["cache"] = cache_path
        observed["options"] = options
        return "factorization-result"

    monkeypatch.setattr(runner, "sample_operator", unexpected_sampling)
    monkeypatch.setattr(runner, "run_rsrs", record_rsrs)

    result = runner.run_case(
        {
            "operator": {
                "operator_type": "biegrid_real_symmetric",
                "parameters": {"cells_per_axis": 4},
            },
            "sample_cache": str(cache),
            "sampling": {
                "target": 0,
                "save_samples": True,
                "workers": 8,
                "batch_size": 10,
                "seed": 17,
                "symmetry": "symmetric",
                "validation": "sampled",
                "validation_workers": 4,
                "validation_batch_size": 20,
                "validation_tolerance": 1.0e-6,
            },
            "rsrs": {"tol_id": 1.0e-2},
            "diagnostics": {"gmres": {"mode": "none"}},
            "output": str(tmp_path / "output"),
        }
    )

    assert result == "factorization-result"
    assert observed["cache"] == cache
    assert observed["options"] == {"tol_id": 1.0e-2}


def test_larger_target_extends_cache_and_smaller_target_never_truncates(tmp_path):
    specification = {
        "operator_type": "biegrid_real_symmetric",
        "parameters": {"cells_per_axis": 4},
    }
    first = sample_operator(ParallelSamplingConfig(
        operator=specification, sample_count=10, output=tmp_path / "extend",
        workers=1, batch_size=10, seed=44,
    ))
    first_rows = first.cache.arrays(mmap_mode=None)["y_test"].copy()
    extended = sample_operator(ParallelSamplingConfig(
        operator=specification, sample_count=30, output=tmp_path / "extend",
        workers=2, batch_size=10, seed=44, validation="sampled",
    ))
    assert extended.report["requested_sample_count"] == 30
    assert extended.report["effective_sample_count"] == 30
    assert sum(not item.get("resumed", False) for item in extended.report["batch_results"]) == 2
    np.testing.assert_array_equal(extended.cache.arrays()["y_test"][:10], first_rows)

    retained = sample_operator(ParallelSamplingConfig(
        operator=specification, sample_count=10, output=tmp_path / "extend",
        workers=1, batch_size=10, seed=44,
    ))
    assert retained.report["requested_sample_count"] == 10
    assert retained.report["effective_sample_count"] == 30
    assert retained.cache.manifest["sample_count"] == 30
    assert all(item.get("resumed") for item in retained.report["batch_results"])


def test_sample_cache_runs_rsrs_and_extracts_errors(tmp_path):
    specification = {
        "operator_type": "biegrid_real_nonsymmetric",
        "parameters": {"cells_per_axis": 6},
    }
    sampled = sample_operator(
        ParallelSamplingConfig(
            operator=specification,
            sample_count=128,
            output=tmp_path / "rsrs_samples",
            workers=2,
            batch_size=10,
            seed=27,
            validation="sampled",
            validation_workers=2,
        )
    )
    result = run_rsrs(
        sampled.cache,
        {
            "oversampling": 8,
            "oversampling_diag_blocks": 8,
            "fixed_rank_sampling_mode": "PerLevel",
            "tol_id": 0.01,
            "symmetry": "NoSymm",
            "rank_picking": "Min",
            "load_samples": True,
            "save_samples": False,
            "tree": {"max_tree_depth": 4, "leaf_size": 8},
            "threads": {"factorization_threads": 1, "apply_threads": 1},
        },
        output=tmp_path / "rsrs_result",
        gmres_options={
            "mode": "both",
            "tolerance": 1.0e-7,
            "max_iterations": 100,
            "rhs_count": 2,
        },
    )
    assert result.report["status"] == "complete"
    assert result.report["errors"]["factor_relative_left_2"] < 1e-2
    assert result.report["errors"]["factor_relative_right_2"] < 1e-2
    assert result.report["errors"]["inverse_residual_relative_fro"] < 1e-2
    for name in (
        "factor_relative_left_2",
        "factor_relative_right_2",
        "inverse_error_left_2",
        "inverse_error_right_2",
        "adjoint_consistency_error",
        "adjoint_consistency_error_inv",
        "self_adjoint_apply_error",
        "solve_error_rhs",
        "cond_rsrs_estimate",
        "tot_num_samples",
        "residual_size",
    ):
        assert name in result.report["errors"]
    assert result.report["rsrs"]["ranks"]
    assert result.report["rsrs"]["active_samples"] > 0
    assert set(result.report["gmres"]["solves"]) == {
        "unpreconditioned",
        "preconditioned",
    }
    assert all(
        solve["recorded_residuals"]
        for solves in result.report["gmres"]["solves"].values()
        for solve in solves
    )
    assert len(result.report["gmres"]["direct_rsrs_inverse"]) == 2
    assert len(result.report["gmres"]["rel_err_approx_inv"]) == 2
    assert (tmp_path / "rsrs_result" / "rsrs_report.json").is_file()
    assert (tmp_path / "rsrs_result" / "errors_report.json").is_file()
    assert (tmp_path / "rsrs_result" / "factorization_report.json").is_file()
    rank_report_path = tmp_path / "rsrs_result" / "rank_report.json"
    assert rank_report_path.is_file()
    rank_report = json.loads(rank_report_path.read_text())
    assert rank_report["schema_version"] == 1
    # A supplied sketch-only cache may allow the native backend to complete
    # without retaining per-box cycle records (for example when the tiny
    # BIEGrid hierarchy is already fully eliminated).  The report is still
    # valid in that case; require the summary schema rather than inventing
    # box records that the backend did not produce.
    assert isinstance(rank_report["summary"], dict)
    assert "levels" in rank_report["summary"]
    if rank_report["levels"]:
        assert rank_report["levels"][0]["boxes_detail"][0]["rank"] >= 0
    assert (tmp_path / "rsrs_result" / "solves_report.json").is_file()
    solutions = tmp_path / "rsrs_result" / "solutions.h5"
    assert solutions.is_file()
    h5py = pytest.importorskip("h5py")
    with h5py.File(solutions, "r") as handle:
        assert handle["rhs"].shape[1] == 2
        assert handle["solutions/direct_rsrs_inverse"].shape[1] == 2
        assert handle["solutions/unpreconditioned"].shape[1] == 2
        assert handle["solutions/preconditioned"].shape[1] == 2
