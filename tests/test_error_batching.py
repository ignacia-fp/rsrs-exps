import numpy as np
import pytest

from rsrs_experiments.runner import _errors


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("probes", [7, 30])
def test_error_batches_preserve_probes_and_metrics(complex_data, dense, probes):
    rng = np.random.default_rng(445)
    a = np.eye(12) * 6 + rng.normal(size=(12, 12))
    if complex_data:
        a = a + 1j * rng.normal(size=a.shape)
    f = a + 0.15 * np.eye(12)
    inverse = np.linalg.inv(f)
    widths = []
    target_widths = []

    def product(matrix, values):
        if values.ndim == 2:
            widths.append(values.shape[1])
            if matrix is a:
                target_widths.append(values.shape[1])
        return matrix @ values

    class Target:
        shape = a.shape
        dtype = a.dtype
        matvec = matmat = staticmethod(lambda x: product(a, x))
        transpose_matmat = transpose_matvec = staticmethod(lambda x: product(a.T, x))

    class Factors:
        dtype = a.dtype
        matmat = staticmethod(lambda x: product(f, x))
        inverse_matmat = inverse_matvec = staticmethod(lambda x: product(inverse, x))

        def apply(self, x, *, conjugate, inverse=False):
            assert conjugate
            return product((np.linalg.inv(f) if inverse else f).conj().T, x)

    target = Target()
    if dense:
        target.dense = lambda: a
    options = dict(seed=17, probes=probes, spectral_options=dict(method="power", iterations=4, block_size=4))
    expected, default_report = _errors(target, Factors(), **options)
    expected_widths = [min(6, probes - start) for start in range(0, probes, 6)]
    assert target_widths[:2 * len(expected_widths)] == [w for w in expected_widths for _ in range(2)]
    assert max(widths) == 6
    assert default_report["error_batch_size"] == 6
    assert default_report["error_probes"] == probes
    assert default_report["frobenius_batches"] == (probes + 5) // 6
    rng = np.random.default_rng(options["seed"])
    x = rng.standard_normal((12, probes)).astype(a.dtype)
    b = rng.standard_normal(x.shape).astype(a.dtype)
    if complex_data:
        x += 1j * rng.standard_normal(x.shape)
        b += 1j * rng.standard_normal(b.shape)
    assert expected["probe_apply_relative_fro"] == pytest.approx(np.linalg.norm((f-a) @ x) / np.linalg.norm(a @ x))
    assert expected["inverse_residual_relative_fro"] == pytest.approx(np.linalg.norm(a @ inverse @ b-b) / np.linalg.norm(b))
    for width in (1, 3, 6):
        widths.clear()
        actual, report = _errors(target, Factors(), batch_size=width, **options)
        assert max(widths) == width
        assert report["error_batch_size"] == width
        assert actual == pytest.approx(expected, rel=1e-11, abs=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex64, np.complex128])
def test_probe_drawing_crosses_rng_scratch_boundaries(dtype):
    from rsrs_experiments.runner import _gaussian_probe_matrices
    shape = (5001, 29)
    rng = np.random.default_rng(361)
    expected = [rng.standard_normal(shape).astype(dtype) for _ in range(2)]
    if np.issubdtype(dtype, np.complexfloating):
        for matrix in expected:
            matrix += 1j * rng.standard_normal(shape)
    actual = _gaussian_probe_matrices(np.random.default_rng(361), *shape, dtype, 2)
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)
