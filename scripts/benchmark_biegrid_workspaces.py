"""Compare RSRS workspace configurations using one existing symmetric BIEGrid cache."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


MIB = 1 << 20
# Each pair contains execution overrides followed by native RSRS overrides.
WORKSPACES = {
    "arrays": ({"sample_handoff": "arrays"}, {}),
    "sketches": ({"sample_handoff": "sketches"}, {}),
    "hdf5-64MiB": ({"sample_handoff": "hdf5", "workspace_memory_bytes": 64*MIB}, {}),
    "hdf5-256MiB": ({"sample_handoff": "hdf5", "workspace_memory_bytes": 256*MIB}, {}),
    "hdf5-adaptive": ({"sample_handoff": "hdf5", "workspace_memory_bytes": 64*MIB},
                      {"adaptive_workspace": {"total_memory_bytes": 2048*MIB,
                       "safety_reserve_bytes": 256*MIB, "minimum_cache_bytes": 32*MIB,
                       "maximum_cache_bytes": 256*MIB}}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    cache = args.cache.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if min(args.rank, args.threads, args.repetitions) < 1:
        parser.error("rank, threads and repetitions must be positive")
    manifest = json.loads((cache / "manifest.json").read_text())
    operator = manifest["operator"]
    if operator["operator_type"] != "biegrid_real_symmetric" or not (cache / "samples.h5").is_file():
        parser.error("supply a real symmetric BIEGrid HDF5 cache")
    # Hash the immutable file outside the timed processes.
    digest = hashlib.sha256()
    with (cache / "samples.h5").open("rb") as source:
        for chunk in iter(lambda: source.read(4*MIB), b""):
            digest.update(chunk)
    cache_hash = digest.hexdigest()
    metrics = {name: [] for name in WORKSPACES}
    selected_rows = None
    reference = None
    for rep in range(args.repetitions):
        names = list(WORKSPACES)
        order = names[rep % len(names):] + names[:rep % len(names)]
        for name in order:
            path = root / f"{name}-{rep+1}"
            path.mkdir(exist_ok=True)
            execution, rsrs = WORKSPACES[name]
            case = {
                "operator": operator, "sample_cache": str(cache), "output": str(path),
                "sampling": {"sample_use": "level_budget"},
                "rsrs": {"tol_id": args.rank, "rank_selection": "fixed", "oversampling": 8,
                         "oversampling_diag_blocks": 8, "symmetry": "Symmetric", "leaf_size": 50,
                         "max_tree_depth": 6, "fixed_rank_sampling_mode": "PerLevel",
                         "factorization_threads": args.threads, "apply_threads": args.threads,
                         "maximum_batch_workspace_bytes": 96*MIB, **rsrs},
                "execution": {"workspace_block_columns": 128, **execution},
                "diagnostics": {"error_probes": 4, "spectral": {"enabled": False},
                                "gmres": {"mode": "none"}},
            }
            config = path / "benchmark-case.json"
            config.write_text(json.dumps(case, indent=2))
            print(f"[benchmark] repetition={rep+1}/{args.repetitions} workspace={name}", flush=True)
            with (path / "console.log").open("w") as log:
                subprocess.run(["/usr/bin/time", "-f", "%e %M", "-o", str(path / "process.time"),
                                sys.executable, "-m", "rsrs_experiments", "run-case", str(config)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            report = json.loads((path / "rsrs_report.json").read_text())
            rows = report["selected_sample_count"]
            selected_rows = rows if selected_rows is None else selected_rows
            if rows != selected_rows or report["status"] != "complete":
                raise RuntimeError(f"incomparable sample prefix or incomplete run in {path}")
            errors = [report["errors"][key] for key in ("probe_apply_relative_fro", "inverse_residual_relative_fro")]
            reference = errors if reference is None else reference
            agree = all(math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-10) for a,b in zip(errors,reference))
            elapsed, rss = (path / "process.time").read_text().split()
            metrics[name].append(dict(process_seconds=float(elapsed), factor_seconds=report["timings_seconds"]["factorization"],
                peak_rss_mib=int(rss)/1024, forward=errors[0],
                inverse=errors[1], matches_reference=agree))
            results = dict(cache_sha256=cache_hash, dimension=manifest["dimension"],
                           selected_rows=rows, results=metrics)
            temporary = root / "measurements.tmp"
            temporary.write_text(json.dumps(results, indent=2))
            temporary.replace(root / "measurements.json")
    lines = ["# BIEGrid workspace comparison", "",
             f"{manifest['dimension']:,} DOFs, {selected_rows} shared rows, fixed rank {args.rank}, "
             f"{args.threads} Rayon threads and one BLAS thread. Medians of {args.repetitions} fresh processes.",
             "Sampling is excluded. Peak RSS covers the entire case. The error columns use identical probes.",
             "", "| Workspace | Factor time (s) | Whole case (s) | Peak RSS (MiB) | Forward error | Inverse residual | Matches arrays |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for name, records in metrics.items():
        values = [statistics.median(r[key] for r in records) for key in
                  ("factor_seconds","process_seconds","peak_rss_mib","forward","inverse")]
        lines.append("| " + name + " | " + " | ".join(f"{v:.5g}" for v in values) + " | "
                     + ("yes" if all(r["matches_reference"] for r in records) else "no") + " |")
    (root / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
