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
