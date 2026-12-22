"""Checkpoint recovery across the native/Python boundary."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pytest

def test_post_gmres_resume_without_raw_cache(tmp_path):
    from rsrs_experiments import runner

    cache = tmp_path / "raw"
    output = tmp_path / "case"
    case = {
        "operator": {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": 6}},
        "sample_cache": str(cache), "output": str(output),
        "sampling": {"target": 96, "batch_size": 6, "workers": 1, "storage": "hdf5"},
        "rsrs": {"tol_id": 3, "oversampling": 4, "leaf_size": 16, "symmetry": "Symmetric"},
        "execution": {"checkpoint_directory": str(output / "checkpoint"), "checkpoint_resume": False},
        "diagnostics": {"error_probes": 2, "gmres": {"mode": "both", "rhs_count": 2, "log_every": 0}},
    }
    with patch.object(runner, "_diagnostic_cost_estimate", side_effect=InterruptedError):
        with unittest.TestCase().assertRaises(InterruptedError):
            runner.run_case(case)
    saved = json.loads((output / "rsrs_report.json").read_text())
    assert saved["status"] == "solves_complete"
    stamp = (output / "solutions.h5").stat().st_mtime_ns
    cache.rename(tmp_path / "offline")
    case["resume"] = True
    case["diagnostics"]["error_batch_size"] = 1
    with patch.object(runner, "_gmres_report", side_effect=AssertionError), patch.object(
            runner, "run_rsrs", side_effect=AssertionError):
        report = runner.run_case(case).report
    assert report["status"] == "complete"
    assert report["error_estimation"]["error_batch_size"] == 1
    assert report["execution"]["factor_snapshot_restored"]
    assert report["gmres"] == saved["gmres"]
    assert report["timings_seconds"]["factorization"] == saved["timings_seconds"]["factorization"]
    assert (output / "solutions.h5").stat().st_mtime_ns == stamp

    # The catalogue also holds the last committed combined report.
    (output / "rsrs_report.json").write_text("{")
    from bempp_rsrs import load_factor_snapshot
    with patch("bempp_rsrs.load_factor_snapshot", side_effect=AssertionError):
        assert runner.run_bundle([case], reports_only=True)[0]["gmres"] == saved["gmres"]
    snapshot = output / "checkpoint" / "factor_snapshot.json"
    with pytest.raises(ValueError, match="dimension mismatch"):
        load_factor_snapshot(snapshot, dtype="float64", dimension=1)


def test_interrupted_gmres_reuses_each_finished_rhs(tmp_path):
    from scipy.sparse.linalg import aslinearoperator
    from rsrs_experiments import runner

    operator = aslinearoperator(np.diag([1., 2., 3., 4.]))
    solve = runner.gmres
    options = dict(mode="unpreconditioned", tolerance=1e-9, max_iterations=15,
                   restart=4, rhs_count=3, seed=13, rhs_source="random", log_every=0)
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise InterruptedError
        return solve(*args, **kwargs)
    checkpoints = runner._StageFiles(tmp_path, "case", True)
    with patch.object(runner, "gmres", interrupt), pytest.raises(InterruptedError):
        runner._gmres_report(operator, None, **options, stages=checkpoints)
    # Only RHS 0 is usable. Corrupt RHS 1 and leave RHS 2 unfinished.
    (tmp_path / "stages/gmres-unpreconditioned-1.npz").write_bytes(b"incomplete")
    with patch.object(runner, "gmres", wraps=solve) as resumed_solve:
        report, arrays = runner._gmres_report(operator, None, **options, stages=checkpoints)
    assert resumed_solve.call_count == 2
    assert len(report["solves"]["unpreconditioned"]) == 3
    np.testing.assert_allclose(operator @ arrays["unpreconditioned"], arrays["rhs"])


def test_one_column_target_limits_preserve_probes_and_adjoint(monkeypatch):
    from rsrs_experiments import runner
    monkeypatch.setenv("RSRS_DIAGNOSTIC_BATCH_SIZE", "1")
    a = np.array([[1+2j, 3], [4j, 5]])
    class VectorOnly:
        def matvec(self, x):
            assert x.ndim == 1
            return a @ x
        def transpose_matvec(self, x):
            assert x.ndim == 1
            return a.T @ x
    values = np.arange(14).reshape(2, 7) + 2j
    np.testing.assert_allclose(runner._progress_apply(VectorOnly(), values, label="test"), a @ values)
    np.testing.assert_allclose(runner._adjoint_apply(VectorOnly(), values), a.conj().T @ values)


@pytest.mark.parametrize('initial_format,resume_format', [
    ('json', 'json'), ('segments', 'segments'),
    ('json', 'segments'), ('segments', 'json')])
def test_resume_uses_smaller_workspace_at_native_level(tmp_path, capfd, initial_format, resume_format):
    """Restart using only the files published at the penultimate level."""
    import h5py
    import bempp_rsrs
    from rsrs_experiments import runner
    if 'segments' in (initial_format, resume_format) and 'segments' not in getattr(
            bempp_rsrs, 'factor_snapshot_formats', lambda: ['json'])():
        pytest.skip('native build does not support segmented factors')

    cache = tmp_path / "samples"
    output = tmp_path / "case"
    checkpoint = output / "checkpoint"
    old_work = tmp_path / "first-work"
    catalog = tmp_path / "catalog.sqlite"
    case = {
        "operator": {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": 24}},
        "sample_cache": str(cache), "output": str(output), "catalog": str(catalog),
        "rsrs": {"tol_id": 3, "oversampling": 4, "leaf_size": 6, "symmetry": "Symmetric"},
        "sampling": {"auto_extend": True, "target": 180, "batch_size": 30, "workers": 1, "storage": "hdf5",
                     "sample_use": "level_budget"},
        "execution": {"checkpoint_directory": str(checkpoint), "working_directory": str(old_work),
                      "sample_handoff": "hdf5", "workspace_memory_bytes": 4 << 20,
                      "workspace_block_columns": 32, "factor_snapshot_format": initial_format},
        "diagnostics": {"error_probes": 2, "gmres": {"mode": "none"}},
    }
    baseline = runner.run_case(case)
    manifest = json.loads((checkpoint / "checkpoint.json").read_text())
    levels = baseline.report["rsrs"]["levels"]
    assert len(levels) >= 2
    previous = levels[-2]["level"]
    path, = old_work.glob(f"checkpoint_level_{previous}_generation_*.h5")
    with h5py.File(path, "r") as handle:
        active = handle["global_columns"][:].tolist()
    manifest.update(completed_level=previous, next_level=len(levels)-1, active_columns=active,
                    workspace_generation=int(path.stem.rsplit("_", 1)[1]), workspace=str(path),
                    factor_snapshot=str(checkpoint / f"checkpoint.level{previous}.factor.json"))
    (checkpoint / "checkpoint.json").write_text(json.dumps(manifest))
    # Simulate an interruption before the final snapshot or reports existed.
    for artifact in [checkpoint / "factor_snapshot.json", checkpoint / "factor_snapshot.meta.json",
                     output / "rsrs_report.json", catalog]:
        artifact.unlink()
    case["resume"] = True
    case["execution"].update(workspace_memory_bytes=64 << 10, workspace_block_columns=8,
                             factor_snapshot_format=resume_format,
                             working_directory=str(tmp_path / "smaller-work"))
    result = runner.run_case(case)
    assert "resuming native RSRS from checkpoint" in capfd.readouterr().out
    assert len(result.report["rsrs"]["levels"]) == 1
    probe = np.linspace(-1, 1, result.factors.dimension)
    np.testing.assert_allclose(result.factors.matvec(probe), baseline.factors.matvec(probe),
                               rtol=1e-10, atol=1e-12)
    assert result.report["case_fingerprint"] == baseline.report["case_fingerprint"]
    case["rsrs"]["tol_id"] = 4
    with pytest.raises(ValueError, match="different case"):
        runner.run_case(case)


def test_complex_absolute_frobenius_normalization():
    from rsrs_experiments import runner
    class Identity:
        dtype = np.dtype("complex128")
        shape = (5, 5)
        matvec = matmat = inverse_matvec = inverse_matmat = staticmethod(np.asarray)
        def apply(self, values, **kwargs):
            return values
    probes, seed = 7, 9
    op = Identity()
    errors, details = runner._errors(op, op, seed=seed, probes=probes, spectral_options={"enabled": False})
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((5, probes))
    rng.standard_normal((5, probes))
    imaginary = rng.standard_normal((5, probes))
    expected = np.linalg.norm(real + 1j*imaginary) / np.sqrt(2*probes)
    np.testing.assert_allclose(errors["norm_a_fro_estimate"], expected)
    assert details["frobenius_probe_covariance_normalized"]


def test_sketch_only_workspace_reads_hdf5_without_regenerating_tests(tmp_path):
    import h5py
    from rsrs_experiments import cache

    manifest = dict(sample_count=4, dimension=3, dtype="complex128", has_z=True,
                    stored_families=["y_sketch", "z_sketch"], test_generator=dict(type="rsrs_counter_based", seed=9))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    expected = np.arange(12).reshape(4, 3) * (1 + 2j)
    with h5py.File(tmp_path / "samples.h5", "w") as store:
        for name in ("y", "z"):
            group = store.create_group("sketches/" + name)
            group["real"] = expected.real
            group["imag"] = expected.imag
    with patch.object(cache, "test_rows", side_effect=AssertionError):
        restored = cache.SampleCache(tmp_path).sketch_inputs(max_rows=2)
    for name in ("y_sketch", "z_sketch"):
        np.testing.assert_array_equal(restored[name], expected[:2])
