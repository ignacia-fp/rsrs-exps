"""Check complex sample conventions at each native handoff against dense algebra."""

import json

import numpy as np
import pytest

from rsrs_experiments.cache import SampleCache, export_hdf5_cache, test_rows as generate_rows
from rsrs_experiments.runner import _native_rsrs_configuration


@pytest.mark.parametrize("z_mode,version", [("transpose", 2), ("adjoint", 1)])
def test_complex_sparse_cache_handoffs_match_dense(tmp_path, z_mode, version):
    import bempp_rsrs
    import h5py

    rng = np.random.default_rng(5721)
    points = np.indices((5, 5, 5)).reshape(3, -1).T.copy() / 4.0
    n = len(points)
    rows = 2 * n

    def normal(shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    matrix = np.diag(3 + np.linspace(0, 1, n) + 0.2j) + normal((n, 2)) @ normal((2, n)) / n
    rhs = normal((n, 7))[:, ::-2]
    native, _ = _native_rsrs_configuration({
        "tol_id": 1e-9, "leaf_size": 8, "rank_picking": "Tol",
        "max_tree_depth": 4, "oversampling": 20,
    })
    session = bempp_rsrs.RsrsSessionC64(points, json.dumps(native))
    path = tmp_path / "arrays"
    path.mkdir()
    recipe = {
        "type": "rsrs_counter_based", "seed": 42, "version": version,
        "distribution": "complex_sparse_jl", "sparse_inverse_density": 3,
        "z_convention": z_mode,
    }
    manifest = {
        "sample_count": rows, "dimension": n, "dtype": "<c16", "has_z": True,
        "stored_families": ["y_sketch", "z_sketch"], "test_generator": recipe,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    y, z = (generate_rows(n, 0, rows, 42, i, np.complex128, "complex_sparse_jl", 3, version)
            for i in (0, 1))
    Y = y @ matrix.T
    Z = z @ (matrix if z_mode == "transpose" else matrix.conj())
    # Exercise both legal NPY storage orders in the same cache.
    np.save(path / "y_sketch.npy", np.asfortranarray(Y))
    np.save(path / "z_sketch.npy", np.ascontiguousarray(Z))
    cache = SampleCache(tmp_path)
    bundle = cache.sample_bundle()
    inputs = cache.sketch_inputs()
    factors = [
        session.factorize_bundle(bundle),
        session.factorize_sketches(
            inputs["y_sketch"], inputs["y_seed"], inputs["z_sketch"], inputs["z_seed"],
            inputs["z_adjoint"], **inputs["recipe"],
        ),
        bempp_rsrs.factorize(points, bundle, native),
    ]
    raw = export_hdf5_cache(cache)
    with h5py.File(raw) as handle:
        assert json.loads(handle.attrs["metadata_json"])["z_mode"] == z_mode
        np.testing.assert_array_equal(handle["sketches/z/imag"][11:19, 17:35], Z.imag[11:19, 17:35])
    factors.append(session.factorize_hdf5(str(raw), working_directory=str(tmp_path / "work"),
                                          block_columns=16, memory_budget_bytes=2**20))
    for factor in factors:
        for dense, apply, solve in [
            (matrix, factor.matmat, factor.inverse_matmat),
            (matrix.T, factor.transpose_matmat, factor.inverse_transpose_matmat),
            (matrix.conj().T, factor.adjoint_matmat, factor.inverse_adjoint_matmat),
        ]:
            np.testing.assert_allclose(apply(rhs), dense @ rhs, atol=2e-10, rtol=2e-10)
            np.testing.assert_allclose(solve(rhs), np.linalg.solve(dense, rhs), atol=2e-10, rtol=2e-10)


def test_validation_detects_adjoint_miswired_as_transpose(tmp_path, monkeypatch):
    from rsrs_experiments import sampling

    a = np.array([[1 + 2j, 3 - 4j], [2j, 4 + 5j]])
    class Operator:
        transpose_operator = a.conj().T

        def matmat(self, x):
            return a @ x

    monkeypatch.setattr(sampling, "_OPERATOR", Operator())
    arrays = tmp_path / "arrays"
    arrays.mkdir()
    u, v = (generate_rows(2, 0, 5, 19, family, np.complex128) for family in (0, 1))
    np.save(arrays / "y_sketch.npy", u @ a.T)
    np.save(arrays / "z_sketch.npy", v @ a.conj())
    task = dict(cache=tmp_path, row_start=0, row_stop=5, dimension=2, seed=19,
                dtype="complex128", test_distribution="auto", sparse_inverse_density=8,
                generator_version=2)
    errors = sampling._validate_batch(task)["errors"]
    assert max(errors["y"], errors["z"]) < 1e-14
    assert errors["transpose_pairing"] > 0.1


@pytest.mark.parametrize("symmetry", ["NoSymm", "Symmetric", "Hermitian"])
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_complex_symmetry_modes_compress_and_solve(symmetry, dtype, tmp_path):
    import bempp_rsrs

    rng = np.random.default_rng(175)
    n = 256
    points = rng.random((n, 3))

    def normal(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    u = normal((n, 2))
    if symmetry == "Hermitian":
        matrix = np.diag(3 + points[:, 0]) + u @ u.conj().T / n
    elif symmetry == "Symmetric":
        matrix = np.diag(3 + points[:, 0] + 0.2j) + u @ u.T / n
    else:
        matrix = np.diag(3 + points[:, 0] + 0.2j) + u @ normal((2, n)) / n
    matrix = matrix.astype(dtype)
    rhs = normal((n, 4)).astype(dtype)
    tol = 1e-8 if dtype == np.complex128 else 1e-4
    native, _ = _native_rsrs_configuration({
        "tol_id": tol, "leaf_size": 12, "rank_picking": "Tol",
        "max_tree_depth": 4, "oversampling": 20, "symmetry": symmetry,
    })
    cls = bempp_rsrs.RsrsSessionC64 if dtype == np.complex128 else bempp_rsrs.RsrsSessionC32
    session = cls(points, json.dumps(native))
    y = generate_rows(n, 0, 2*n, 74, 0, dtype)
    z = generate_rows(n, 0, 2*n, 74, 1, dtype) if symmetry == "NoSymm" else None
    factors = session.factorize(y, y @ matrix.T, z, None if z is None else z @ matrix)
    assert factors.report["final_active_dofs"] < n
    for exact, apply, solve in [
        (matrix, factors.matmat, factors.inverse_matmat),
        (matrix.T, factors.transpose_matmat, factors.inverse_transpose_matmat),
        (matrix.conj().T, factors.adjoint_matmat, factors.inverse_adjoint_matmat),
    ]:
        assert np.linalg.norm(apply(rhs) - exact @ rhs) / np.linalg.norm(exact @ rhs) < tol
        assert np.linalg.norm(exact @ solve(rhs) - rhs) / np.linalg.norm(rhs) < tol
    if dtype == np.complex128 and symmetry == "Hermitian":
        # Y-only disk-backed factorization, active-row updates, persisted factor.
        (tmp_path / "arrays").mkdir()
        np.save(tmp_path / "arrays/y_sketch.npy", y @ matrix.T)
        manifest = {
            "sample_count": len(y), "dimension": n, "dtype": "<c16", "has_z": False,
            "stored_families": ["y_sketch"], "test_generator": {
                "type": "rsrs_counter_based", "seed": 74, "version": 2, "distribution": "auto",
            },
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        native["sampling"]["sample_use"] = "level_budget"
        disk_session = cls(points, json.dumps(native))
        disk = disk_session.factorize_hdf5(
            str(export_hdf5_cache(SampleCache(tmp_path))), working_directory=str(tmp_path / "work"),
            block_columns=16, memory_budget_bytes=2**20,
        )
        snapshot = tmp_path / "factor.json"
        disk.save_snapshot(snapshot)
        restored = disk_session.load_factor_snapshot(str(snapshot))
        for factor in (disk, restored):
            assert np.linalg.norm(factor.matmat(rhs) - matrix @ rhs) / np.linalg.norm(matrix @ rhs) < tol
            assert np.linalg.norm(matrix @ factor.inverse_adjoint_matmat(rhs) - rhs) / np.linalg.norm(rhs) < tol


@pytest.mark.parametrize("symmetry", ["NoSymm", "Symmetric", "Hermitian"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_imaginary_only_probes_survive_factorization(symmetry, dtype):
    """Every input probe vanishes if a handoff or an extraction takes its real part."""
    import bempp_rsrs

    rng = np.random.default_rng(318)
    n = 125
    points = rng.random((n, 3))
    u = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    if symmetry == "Hermitian":
        diagonal = 4 + points[:, 0]
        v = u.conj().T
    elif symmetry == "Symmetric":
        diagonal = 4 + points[:, 0] + 0.3j
        v = u.T
    else:
        diagonal = 4 + points[:, 0] + 0.3j
        v = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    matrix = (np.diag(diagonal) + u @ v / n).astype(dtype)
    y = (1j * rng.normal(size=(2*n, n))).astype(dtype)
    z = (1j * rng.normal(size=(2*n, n))).astype(dtype) if symmetry == "NoSymm" else None
    rhs = (rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))).astype(dtype)
    tol = 3e-5 if dtype == np.complex64 else 2e-9
    native, _ = _native_rsrs_configuration({
        "tol_id": tol, "rank_picking": "Tol", "symmetry": symmetry,
        "leaf_size": 8, "max_tree_depth": 4, "oversampling": 20,
    })
    cls = bempp_rsrs.RsrsSessionC64 if dtype == np.complex128 else bempp_rsrs.RsrsSessionC32
    factors = cls(points, json.dumps(native)).factorize(
        y, y @ matrix.T, z, None if z is None else z @ matrix,
    )
    assert factors.report["final_active_dofs"] < n
    for exact, apply, solve in [
        (matrix, factors.matmat, factors.inverse_matmat),
        (matrix.T, factors.transpose_matmat, factors.inverse_transpose_matmat),
        (matrix.conj().T, factors.adjoint_matmat, factors.inverse_adjoint_matmat),
    ]:
        assert np.linalg.norm(apply(rhs) - exact @ rhs) / np.linalg.norm(exact @ rhs) < tol
        assert np.linalg.norm(exact @ solve(rhs) - rhs) / np.linalg.norm(rhs) < tol


def test_bundle_preserves_strided_inputs_and_checks_scalar_kind():
    import bempp_rsrs

    storage = np.asfortranarray(np.arange(36).reshape(6, 6) * (1 + 2j))
    for values in (storage, storage[::2, ::-1]):
        bundle = bempp_rsrs.SampleBundle(values, values)
        assert np.shares_memory(bundle.y_test, storage)
        assert bundle.y_test.strides == values.strides
    class RealSession:
        _dtype = np.dtype("float64")
        dimension = 6
    with pytest.raises(TypeError, match="complex sample bundles"):
        bempp_rsrs.RsrsSessionF64.factorize_bundle(RealSession(), bundle)


def test_real_factors_keep_imaginary_rhs():
    import bempp_rsrs
    from bempp_rsrs.factors import RsrsFactors

    matrix = np.array([[2., 3.], [-1., 5.]])
    class Native:
        report_json = '{"dimension":2}'

        def matmat(self, values, transpose=False, adjoint=False, inverse=False):
            assert values.dtype == np.float64
            a = matrix.T if transpose or adjoint else matrix
            return np.linalg.solve(a, values) if inverse else a @ values

    low = bempp_rsrs.RsrsFactorsF64(Native(), 1, np.float64)
    v = np.array([2+1j, -3j])
    for f in [low, RsrsFactors(low)]:
        np.testing.assert_allclose(f.matvec(v), matrix @ v)
        np.testing.assert_allclose(f.inverse_adjoint_matmat(v[:, None]), np.linalg.solve(matrix.T, v[:, None]))
