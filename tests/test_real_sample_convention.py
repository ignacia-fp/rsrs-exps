"""Compare the production sampler and native real factors to an explicit matrix."""

import json

import numpy as np
import pytest

from rsrs_experiments import sampling
from rsrs_experiments.cache import SampleCache, export_hdf5_cache, test_rows as probe_rows
from rsrs_experiments.runner import _native_rsrs_configuration


@pytest.mark.parametrize("symmetry", ["NoSymm", "Symmetric"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_real_samples_and_factors(symmetry, dtype, monkeypatch, tmp_path):
    import bempp_rsrs

    n, count = 256, 512
    rng = np.random.default_rng(175)
    points = rng.random((n, 3))
    u = rng.normal(size=(n, 2))
    general = symmetry == "NoSymm"
    v = rng.normal(size=(2, n)) if general else u.T
    matrix = (np.diag(3 + points[:, 0]) + u @ v / n).astype(dtype)
    rhs = rng.normal(size=(n, 4)).astype(dtype)

    class Operator:
        shape = matrix.shape
        dtype = matrix.dtype
        transpose_operator = matrix.T

        def matmat(self, x):
            return matrix @ x

    monkeypatch.setattr(sampling, "_OPERATOR", Operator())
    chunk = tmp_path / "samples.npz"
    task = dict(row_start=0, row_stop=count, seed=74, test_distribution="auto",
                sparse_inverse_density=8, generator_version=2, warmup=False,
                cache=tmp_path, chunk=chunk, fingerprint="fixture", store_test_matrices=True,
                symmetry="nonsymmetric" if general else "symmetric")
    sampling._sample_batch(task)
    with np.load(chunk) as data:
        y, Y = data["y_test"], data["y_sketch"]
        z, Z = (data["z_test"], data["z_sketch"]) if general else (None, None)
        assert ("z_sketch" in data) == general
    assert y.dtype == dtype
    np.testing.assert_array_equal(y, probe_rows(n, 0, count, 74, 0, dtype))
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(Y, y @ matrix.T, rtol=40*eps, atol=40*eps)
    if general:
        np.testing.assert_array_equal(z, probe_rows(n, 0, count, 74, 1, dtype))
        np.testing.assert_allclose(Z, z @ matrix, rtol=40*eps, atol=40*eps)
        assert np.linalg.norm(Z - z @ matrix.T) > 0.01 * np.linalg.norm(Z)

    tol = 1e-8 if dtype == np.float64 else 1e-4
    opts, _ = _native_rsrs_configuration(dict(tol_id=tol, leaf_size=12, max_tree_depth=4,
                                              rank_picking="Tol", oversampling=20, symmetry=symmetry))
    cls = bempp_rsrs.RsrsSessionF64 if dtype == np.float64 else bempp_rsrs.RsrsSessionF32
    session = cls(points, json.dumps(opts))
    factors = [session.factorize(y, Y, z, Z)]
    if dtype == np.float64:
        arrays = tmp_path / "arrays"
        arrays.mkdir()
        np.save(arrays / "y_sketch.npy", Y)
        if general:
            np.save(arrays / "z_sketch.npy", Z)
        (tmp_path / "manifest.json").write_text(json.dumps({
            "sample_count": count, "dimension": n, "dtype": np.dtype(dtype).str, "has_z": general,
            "stored_families": ["y_sketch", "z_sketch"] if general else ["y_sketch"],
            "test_generator": {"type": "rsrs_counter_based", "version": 2, "seed": 74,
                               "distribution": "auto"},
        }))
        raw = export_hdf5_cache(SampleCache(tmp_path))
        factors.append(session.factorize_hdf5(str(raw), working_directory=str(tmp_path / "work"),
                                              block_columns=16, memory_budget_bytes=2**20))
    for factor in factors:
        assert factor.report["final_active_dofs"] < n
        apply_errors, solve_errors = [], []
        for exact, apply, solve in (
            (matrix, factor.matmat, factor.inverse_matmat),
            (matrix.T, factor.transpose_matmat, factor.inverse_transpose_matmat),
            (matrix.T, factor.adjoint_matmat, factor.inverse_adjoint_matmat),
        ):
            target = exact @ rhs
            apply_errors.append(np.linalg.norm(apply(rhs) - target) / np.linalg.norm(target))
            solve_errors.append(np.linalg.norm(exact @ solve(rhs) - rhs) / np.linalg.norm(rhs))
        print(dtype.__name__, symmetry, factor.report["final_active_dofs"],
              "max apply/solve", float(max(apply_errors)), float(max(solve_errors)))
        assert max(apply_errors + solve_errors) < tol
