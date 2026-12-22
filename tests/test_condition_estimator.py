import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import aslinearoperator


def test_inverse_iteration_matches_complex_dense_condition_and_resumes(tmp_path):
    path = Path(__file__).parents[1] / "scripts" / "estimate_target_condition.py"
    spec = importlib.util.spec_from_file_location("condition_estimator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(4)
    u, _ = np.linalg.qr(rng.normal(size=(5,5)) + 1j*rng.normal(size=(5,5)))
    v, _ = np.linalg.qr(rng.normal(size=(5,5)) + 1j*rng.normal(size=(5,5)))
    matrix = u @ np.diag([10., 4., 2., 1., .05]) @ v.conj().T
    target = aslinearoperator(matrix)
    pc = aslinearoperator(np.linalg.inv(matrix))
    partial = module.estimate_condition(target, pc, tmp_path, max_iterations=1)
    assert partial["status"] == "iteration_limit_unconverged"
    report = module.estimate_condition(target, pc, tmp_path, max_iterations=40, outer_tolerance=1e-3)
    assert report["status"] == "converged_estimate"
    np.testing.assert_allclose(report["condition_2_estimate"], np.linalg.cond(matrix), rtol=1e-5)
    assert all(s["true_relative_residual"] < 2e-10 for s in report["solves"])


def test_optional_condition_statistics_resume_without_repeating_errors(tmp_path):
    from unittest.mock import patch
    from rsrs_experiments import runner
    from rsrs_experiments.conditioning import estimate_condition
    from types import SimpleNamespace
    matrix = np.diag([8., 2., .1])
    operator = SimpleNamespace(shape=matrix.shape, dtype=matrix.dtype,
                               matvec=lambda x: matrix @ x,
                               aslinearoperator=lambda: aslinearoperator(matrix))
    class Factors:
        def inverse_matvec(self, x):
            assert not np.iscomplexobj(x)
            return np.linalg.solve(matrix, x)
        def adjoint_matvec(self, x, inverse=False):
            assert inverse
            return np.linalg.solve(matrix.T, x)
    report = {
        "status": "complete", "completed_stages": ["factorization", "gmres", "errors"], "case_fingerprint": None,
        "execution": {"target_openmp_threads": None, "target_numba_threads": None,
                      "rsrs_apply_blas_threads": 1},
        "configuration": {"threads": {}}, "operator": {}, "sampling_operator": {},
        "assembly": {}, "dimension": 3, "dtype": "float64", "errors": {},
        "timings_seconds": {"factorization": 123., "gmres": 45.},
        "diagnostics_configuration": {"gmres": {}, "spectral": {}, "historical_errors": {},
                                      "error_probes": 2, "error_seed": 1701},
    }
    case = {"diagnostics": {"target_condition": {"enabled": True}}}
    with patch.object(runner, "_write_report_files"), patch.object(runner, "_errors", side_effect=AssertionError), \
         patch.object(runner, "_gmres_report", side_effect=AssertionError):
        result = runner._finish_factorized_case(Factors(), report, tmp_path, case, None, operator=operator)
    assert result.report["target_condition"]["status"] == "converged_estimate"
    np.testing.assert_allclose(result.report["errors"]["condition_target_estimate_2"], 80., rtol=1e-5)
    assert report["timings_seconds"]["factorization"] == 123.
    assert report["timings_seconds"]["gmres"] == 45.
    assert report["timing_report"]["target_condition"]["included_in_factorization"] is False
    with patch("rsrs_experiments.conditioning.estimate_condition", side_effect=AssertionError):
        runner._finish_factorized_case(Factors(), report, tmp_path, case, None, operator=operator)


def test_condition_configuration_rejects_invalid_values():
    import pytest
    from rsrs_experiments.conditioning import condition_configuration
    for settings in ({"max_iterations": 0}, {"inner_tolerance": 0}, {"enabled": "yes"}, {"typo": 1},
                     {"mode": "exact"}, {"mode": "rsrs", "enabled": True}):
        with pytest.raises(ValueError):
            condition_configuration(settings)
    assert not condition_configuration({"mode": "rsrs"})["enabled"]
    assert condition_configuration({"mode": "target"})["enabled"]
    assert condition_configuration({})["mode"] == "rsrs"


def test_condition_option_does_not_invalidate_saved_factors():
    from rsrs_experiments.runner import _without_workspace_settings
    baseline = {"operator": {"operator_type": "example"}, "diagnostics": {"error_probes": 30}}
    extended = {**baseline, "diagnostics": {"error_probes": 30, "target_condition": {"enabled": True}}}
    assert _without_workspace_settings(baseline) == _without_workspace_settings(extended)


def test_separate_condition_command_dispatches_without_modifying_case(tmp_path):
    from unittest.mock import patch
    from rsrs_experiments.cli import parser
    args = parser().parse_args(["estimate-condition", str(tmp_path), "--max-iterations", "12",
                               "--apply-threads", "6", "--target-threads", "12"])
    with patch("rsrs_experiments.conditioning.estimate_saved_case",
               return_value={"status": "converged_estimate"}) as estimate:
        assert args.handler(args) == 0
    options = estimate.call_args.kwargs
    assert options["max_iterations"] == 12
    assert options["apply_threads"] == 6
    assert options["target_threads"] == 12
    assert not list(tmp_path.iterdir())
