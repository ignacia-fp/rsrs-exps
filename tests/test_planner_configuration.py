"""Small contract tests for the Python/native planning boundary."""

from rsrs_experiments.configuration import DEFAULTS
from rsrs_experiments.runner import _native_rsrs_configuration


def test_default_planner_is_historical_bempp_backend():
    assert DEFAULTS["planner_backend"] == "bempp"


def test_planner_selection_survives_translation_without_entering_native_tree():
    raw = {
        "operator": 0,
        "operator_parameters": {"cells_per_axis": 4},
        "rsrs": {
            "max_tree_depth": 4,
            "leaf_size": 8,
            "tol_id": 1.0e-6,
            "planner_backend": "tetraleaf",
            "factorization_threads": 1,
            "apply_threads": 1,
        },
        "sampling": {"target": 0, "save_samples": False, "symmetry": 0},
        "diagnostics": {"gmres": {"mode": 0}},
    }
    # The low-level translation is intentionally tested through the public
    # runner helper: planner_backend remains metadata for Python preflight,
    # while the serde tree contains only native RSRS fields.
    native, _ = _native_rsrs_configuration(raw["rsrs"])
    assert native["planner_backend"] == "tetraleaf"
    assert "planner_backend" not in native["tree"]


def test_budget_modes_agree_in_native_session_and_python_preflight():
    import json
    import numpy as np
    import bempp_rsrs

    points = np.indices((10, 10, 10)).reshape(3, -1).T.copy() / 9.0
    for rank in (5, 1e-2):
        def request(padding):
            native, _ = _native_rsrs_configuration({
                "tol_id": rank, "leaf_size": 64, "oversampling": padding,
            })
            session = bempp_rsrs.RsrsSessionC64(points, json.dumps(native))
            rows = session.initial_sample_rows
            assert rows == bempp_rsrs.initial_sample_rows(points, native)
            return rows

        base = request(0)
        assert base > 0
        assert request({"legacy_percentage": 8}) == base + 8 * (base // 100)
        assert request(8) == base + (10 if isinstance(rank, int) else 8)
