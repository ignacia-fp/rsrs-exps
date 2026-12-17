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


def test_checkpoint_memory_components_are_reported(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "level-1.h5").write_bytes(b"x" * 1024)
    report = _report()
    report["cache"] = str(tmp_path / "sample-cache")
    report["execution"] = {
        "checkpoint_artifacts": {"checkpoint_directory": str(checkpoint_dir)}
    }
    report["dimension"] = 100
    report["rsrs"] = {
        "statistics": {
            "levels": [
                {
                    "level": 0,
                    "boxes": 2,
                    "elapsed_seconds": 1.0,
                    "active_dofs_after": 80,
                    "retained_factor_bytes": 2000,
                    "sample_cache_budget_bytes": 3000,
                    "resident_memory_bytes": 10000,
                    "peak_resident_memory_bytes": 12000,
                }
            ],
            "cycles": [],
        }
    }
    timing = build_timing_report(report)
    point = timing["checkpoint_memory"][0]
    assert point["factor_memory_bytes"] == 2000
    assert point["sample_cache_memory_bytes"] == 3000
    assert point["checkpoint_disk_bytes"] == 1024
    assert point["total_disk_bytes"] == 1024
    assert timing["disk_artifacts"]["checkpoint_bytes"] == 1024
    assert len(timing["disk_artifacts"]["checkpoint_files"]) == 1
    plotted = write_timing_outputs(tmp_path / "plots", report)
    if plotted["pie_charts"]["status"] == "complete":
        assert (tmp_path / "plots" / "checkpoint_memory.png").is_file()
        assert (tmp_path / "plots" / "checkpoint_disk.png").is_file()


def test_sample_cache_memory_tracks_rows_and_remaining_dofs():
    report = _report()
    report["dimension"] = 100
    report["rsrs"] = {
        "dimension": 100,
        "used_sample_rows": 100,
        "sample_buffer_bytes": 10000,
        "statistics": {
            "levels": [
                {
                    "level": 1,
                    "boxes": 2,
                    "active_dofs_after": 50,
                    "maximum_sample_rows_used": 50,
                },
                {
                    "level": 0,
                    "boxes": 1,
                    "active_dofs_after": 10,
                    "maximum_sample_rows_used": 100,
                },
            ],
            "cycles": [],
        },
    }
    timing = build_timing_report(report)
    points = {point["level"]: point for point in timing["checkpoint_memory"]}
    assert points[1]["sample_cache_memory_bytes"] == 2500
    assert points[0]["sample_cache_memory_bytes"] == 1000
    # The full selected cache remains a separate, constant availability value.
    assert all(point["sample_cache_available_bytes"] == 10000 for point in points.values())
