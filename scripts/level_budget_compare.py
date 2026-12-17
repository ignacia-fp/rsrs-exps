from pathlib import Path
import json
import shutil
import os

from rsrs_experiments.cache import export_hdf5_cache
from rsrs_experiments.runner import run_rsrs
from rsrs_experiments.sampling import ParallelSamplingConfig, sample_operator
from rsrs_experiments.timing import write_timing_outputs


def main() -> None:
    root = Path(os.environ.get("LEVEL_BUDGET_ROOT", "/tmp/level-budget-case"))
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    cells = int(os.environ.get("LEVEL_BUDGET_CELLS", "70"))
    sample_count = int(os.environ.get("LEVEL_BUDGET_SAMPLES", "2960"))
    rank = int(os.environ.get("LEVEL_BUDGET_RANK", "40"))
    max_depth = int(os.environ.get("LEVEL_BUDGET_DEPTH", "6"))
    leaf_text = os.environ.get("LEVEL_BUDGET_LEAF", "50")
    leaf_size = None if leaf_text.lower() in {"none", "auto", "null"} else int(leaf_text)
    spec = {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": cells}}
    cache_dir = root / "samples"
    sampled = sample_operator(ParallelSamplingConfig(
        operator=spec, sample_count=sample_count, output=cache_dir, workers=1,
        batch_size=32, seed=27, validation="sampled"
    ))
    export_hdf5_cache(sampled.cache)
    options = {
        "oversampling": 40, "oversampling_diag_blocks": 40,
        "fixed_rank_sampling_mode": "PerLevel", "tol_id": rank,
        "rank_selection": "fixed",
        "symmetry": "Symmetric", "rank_picking": "Min", "load_samples": True,
        "save_samples": False, "tree": {"max_tree_depth": max_depth, "leaf_size": leaf_size},
        "threads": {"factorization_threads": 1, "apply_threads": 1},
    }
    for name, use in (("full", "full_cache"), ("level", "level_budget")):
        result = run_rsrs(
            cache_dir, options, output=root / name, operator_spec=spec,
            sampling_operator_spec=spec, execution_options={"sample_handoff": "hdf5"},
            error_probes=4, spectral_options={"enabled": False},
            historical_options={}, gmres_options={"mode": "none"},
            timing_options={}, sample_use=use,
        )
        report = result.report
        write_timing_outputs(root / name / "plots", report)
        names = {"factor_relative_left_2", "factor_relative_right_2",
                 "inverse_error_left_2", "inverse_error_right_2",
                 "inverse_residual_relative_fro", "adjoint_consistency_error"}
        errors = {key: value for key, value in report.get("errors", {}).items() if key in names}
        print(name, json.dumps({
            "sample_use": report.get("sample_use"),
            "level_sample_rows": report.get("level_sample_rows"),
            "factorization": report.get("timings_seconds", {}).get("factorization"),
            "errors": errors,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
