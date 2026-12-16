import json

from rsrs_experiments.timing import build_timing_report, write_timing_outputs


def _report():
    return {
        "timings_seconds": {
            "factorization": 10.0,
            "factorization_only": 9.0,
            "gmres": 8.0,
            "error_computation": 2.0,
        },
        "assembly": {
            "target": {"counted_seconds": 3.0, "unique_seconds": 3.0},
            "sampling": {"counted_seconds": 4.0, "unique_seconds": 4.0},
        },
        "gmres": {
            "solves": {
                "unpreconditioned": [{"seconds": 20.0}, {"seconds": 22.0}],
                "preconditioned": [{"seconds": 4.0}, {"seconds": 5.0}],
            },
            "direct_rsrs_inverse": [{"seconds": 1.0}, {"seconds": 1.5}],
        },
        "rsrs": {"statistics": {"tot_id_time": 6.0}},
    }


def test_break_even_uses_setup_and_mean_rhs_costs():
    timing = build_timing_report(_report(), sampling_report={"total_seconds": 7.0})
    assert timing["totals"]["rsrs_only_seconds"] == 16.0
    assert timing["break_even_rhs"]["preconditioned_gmres"] == 1
    assert timing["break_even_rhs"]["direct_rsrs_inverse"] == 1


def test_break_even_uses_shared_unpreconditioned_records():
    report = _report()
    report["gmres"]["solves"].pop("unpreconditioned")
    report["shared_unpreconditioned_gmres"] = {
        "source": "shared/solutions.h5",
        "solves": {"unpreconditioned": [{"seconds": 20.0}, {"seconds": 22.0}]},
    }
    timing = build_timing_report(report)
    assert timing["per_rhs_seconds"]["unpreconditioned_gmres"] == 21.0
    assert timing["break_even_rhs"]["preconditioned_gmres"] == 1


def test_timing_outputs_write_optional_gmres_pie(tmp_path):
    timing = write_timing_outputs(
        tmp_path, _report(), sampling_report={"total_seconds": 7.0}, include_gmres_pie=True
    )
    assert (tmp_path / "timing_report.json").is_file()
    assert timing["pie_charts"]["status"] in {"complete", "matplotlib_not_installed"}
    assert json.loads((tmp_path / "timing_report.json").read_text())["break_even_rhs"]
