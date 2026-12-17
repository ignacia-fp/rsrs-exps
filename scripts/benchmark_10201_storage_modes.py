"""Compare 10,201-DOF RSRS storage and checkpoint policies.

The sample cache is created once outside this script. Every mode then reuses
the same validated cache and writes an independent report directory.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from rsrs_experiments.runner import run_rsrs
from rsrs_experiments.timing import write_timing_outputs


def main() -> None:
    root = Path(os.environ.get("BENCHMARK_ROOT", "results/benchmark-10201-storage"))
    cache = Path(os.environ.get("BENCHMARK_CACHE", "results/level-budget-10201-corrected/samples"))
    root.mkdir(parents=True, exist_ok=True)
    spec = {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": 100}}
    common = {
        "oversampling": 40,
        "oversampling_diag_blocks": 40,
        "fixed_rank_sampling_mode": "PerLevel",
        "tol_id": 40,
        "rank_selection": "fixed",
        "symmetry": "Symmetric",
        "rank_picking": "Min",
        "load_samples": True,
        "save_samples": False,
        "tree": {"max_tree_depth": 16, "leaf_size": None},
        "threads": {"factorization_threads": 1, "apply_threads": 1},
    }
    modes = {
        "hdf5_full": {"sample_handoff": "hdf5", "sample_use": "full_cache"},
        "hdf5_level": {"sample_handoff": "hdf5", "sample_use": "level_budget"},
        "hdf5_full_keep_all": {
            "sample_handoff": "hdf5", "sample_use": "full_cache",
            "checkpoint_retention": None,
        },
        "hdf5_full_keep_latest": {
            "sample_handoff": "hdf5", "sample_use": "full_cache",
            "checkpoint_retention": 1,
        },
        "hdf5_level_keep_latest": {
            "sample_handoff": "hdf5", "sample_use": "level_budget",
            "checkpoint_retention": 1,
        },
    }
    requested = os.environ.get("BENCHMARK_MODES")
    selected = None if not requested else {item.strip() for item in requested.split(",")}
    summary = []
    for name, mode in modes.items():
        if selected is not None and name not in selected:
            continue
        output = root / name
        shutil.rmtree(output, ignore_errors=True)
        execution = {
            "sample_handoff": mode["sample_handoff"],
            "workspace_memory_bytes": 4 * 1024**3,
            "workspace_block_columns": 256,
            "working_directory": str(output / "workspace"),
        }
        if "checkpoint_retention" in mode:
            execution.update({
                # Checkpoint directory contains the manifest, factor snapshot,
                # and per-level working snapshots.
                "checkpoint_directory": str(output / "checkpoints"),
                "checkpoint_retention": mode["checkpoint_retention"],
            })
        result = run_rsrs(
            cache,
            {**common, "sample_handoff": mode["sample_handoff"]},
            output=output,
            operator_spec=spec,
            sampling_operator_spec=spec,
            execution_options=execution,
            error_probes=4,
            spectral_options={"enabled": False},
            historical_options={},
            gmres_options={"mode": "none"},
            timing_options={},
            sample_use=mode["sample_use"],
        )
        timing = write_timing_outputs(output / "plots", result.report)
        summary.append({
            "mode": name,
            "factorization_seconds": timing["rsrs"]["factorization_seconds"],
            "numerical_factorization_seconds": timing["rsrs"]["numerical_factorization_seconds"],
            "disk_artifacts": timing["disk_artifacts"],
            "errors": result.report.get("errors", {}),
        })
        print(json.dumps(summary[-1], sort_keys=True))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
