import copy

import pytest

from rsrs_experiments.ram_timing import build_ram_break_even, validate_ram_costs
from rsrs_experiments.timing import build_timing_report


def report():
    return {
        "diagnostics_configuration": {
            "gmres": {"rhs_count": 2},
            "timing": {"ram_costs": {
                "basis": "estimate", "source": "explicit RAM timing model",
                "disk_io_excluded": True,
                "factorization_setup_seconds": 100.0,
                "sampling_setup_seconds": 50.0,
            }},
        },
        "gmres": {"solves": {
            "unpreconditioned": [
                {"rhs": 0, "info": 0, "solve_seconds": 21.0, "seconds": 999.0},
                {"rhs": 1, "info": 0, "solve_seconds": 23.0, "seconds": 999.0},
            ],
            "preconditioned": [
                {"rhs": 0, "info": 0, "solve_seconds": 2.0, "seconds": 999.0},
                {"rhs": 1, "info": 0, "solve_seconds": 2.0, "seconds": 999.0},
            ],
        }},
    }


def test_two_ram_scenarios_use_matched_solver_times_and_exclude_common_assembly():
    data = report()
    data["assembly"] = {"target": {"counted_seconds": 10000.0}}
    result = build_timing_report(data)["ram_break_even"]
    assert result["per_rhs_saving_seconds"] == 20.0
    cold, warm = result["ram_sampling_and_factorization"], result["ram_samples_ready"]
    assert (cold["setup_seconds"], cold["break_even_rhs"]) == (150.0, 8)
    assert (warm["setup_seconds"], warm["break_even_rhs"]) == (100.0, 5)
    assert cold["basis"] == "estimate"


def test_partial_disk_counters_never_become_ram_measurements():
    data = report()
    data["diagnostics_configuration"]["timing"] = {}
    data["timings_seconds"] = {"factorization": 100.0}
    data["rsrs"] = {"workspace_read_seconds": 99.0}
    result = build_ram_break_even(data)
    for key in ("ram_sampling_and_factorization", "ram_samples_ready"):
        assert result[key]["status"] == "ram_timings_unavailable"
        assert result[key]["break_even_rhs"] is None


def test_unknown_sampling_time_does_not_turn_into_zero():
    data = report()
    costs = data["diagnostics_configuration"]["timing"]["ram_costs"]
    costs.pop("sampling_setup_seconds")
    costs["basis"] = "measured"
    result = build_ram_break_even(data)
    assert result["ram_sampling_and_factorization"]["break_even_rhs"] is None
    assert result["ram_samples_ready"]["break_even_rhs"] == 5
    assert result["ram_samples_ready"]["basis"] == "measured"


def test_shared_unpreconditioned_results_are_supported():
    data = report()
    baseline = data["gmres"]["solves"].pop("unpreconditioned")
    data["shared_unpreconditioned_gmres"] = {"solves": {"unpreconditioned": baseline}}
    assert build_ram_break_even(data)["ram_samples_ready"]["break_even_rhs"] == 5


@pytest.mark.parametrize("change,status", [
    ("failed", "solves_not_converged"),
    ("unmatched", "incomplete_or_unmatched_rhs"),
    ("no_saving", "no_per_rhs_saving"),
    ("missing_time", "solve_timings_unavailable"),
])
def test_invalid_solve_comparisons_have_no_break_even(change, status):
    data = report()
    row = data["gmres"]["solves"]["preconditioned"][0]
    if change == "failed":
        row["info"] = 500
    elif change == "unmatched":
        row["rhs"] = 1
    elif change == "no_saving":
        row["solve_seconds"] = 100.0
    else:
        row.pop("solve_seconds")
    result = build_ram_break_even(data)["ram_samples_ready"]
    assert result["status"] == status
    assert result["break_even_rhs"] is None


@pytest.mark.parametrize("field,value", [
    ("sampling_setup_seconds", -1.0),
    ("factorization_setup_seconds", float("nan")),
    ("factorization_setup_seconds", float("inf")),
    ("factorization_setup_seconds", True),
    ("basis", "measured_by_subtracting_incomplete_io"),
    ("source", ""),
    ("disk_io_excluded", False),
])
def test_invalid_ram_costs_are_rejected(field, value):
    costs = copy.deepcopy(report()["diagnostics_configuration"]["timing"]["ram_costs"])
    costs[field] = value
    with pytest.raises(ValueError, match="ram_costs"):
        validate_ram_costs(costs)
