"""Follow a fresh-cache GMRES bundle and report standalone preconditioner break-even."""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path


def write_report(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def compare(case_report, inherited):
    measured = case_report["gmres"]["solve_comparison"]
    count = measured["rhs_count"]
    totals = measured["solve_seconds_total"]
    assembly = case_report["assembly"]["sampling"]
    reused_assembly = assembly["unique_seconds"] - assembly["counted_seconds"]
    setup = measured["incremental_setup_seconds"] + inherited + reused_assembly
    result = {
        "rhs_count": count, "solve_seconds_total": totals, "converged": measured["converged"],
        "case_setup_seconds": measured["incremental_setup_seconds"],
        "inherited_cache_build_seconds": inherited, "reused_sampling_operator_assembly_seconds": reused_assembly,
        "standalone_setup_seconds": setup, "break_even_rhs": None,
    }
    if any(totals[k] is None or measured["converged"][k] != count for k in totals):
        result["status"] = "incomplete or unconverged paired solves"
        return result
    saving = (totals["unpreconditioned"] - totals["preconditioned"]) / count
    result.update(mean_saving_seconds_per_rhs=saving,
                  baseline_total_seconds=totals["unpreconditioned"],
                  standalone_rsrs_total_seconds=setup + totals["preconditioned"],
                  net_seconds_saved_at_tested_rhs=count*saving-setup)
    if saving <= 0:
        result["status"] = "no finite break-even at measured solve rates"
    else:
        result.update(status="complete", break_even_rhs=math.ceil(setup/saving))
    return result


def follow(bundle, console, destination):
    cases = json.loads(bundle.read_text())
    outputs = [Path(case["output"]) for case in cases]
    cache = Path(cases[0]["sample_cache"])
    if any(Path(case["sample_cache"]) != cache for case in cases):
        raise ValueError("This comparison requires a common initially empty cache")
    data = (json.loads(destination.read_text()) if destination.exists() else {
        "basis": "Each case pays to construct the shared sketch prefix supplied to it from scratch. "
                 "Independent adaptive schedules can request different prefixes.",
        "cache_builds": [], "cases": {},
    })
    historical_outputs = {Path(build["case"]) for build in data["cache_builds"]}
    write_report(destination, data)
    recovered_rows = 0
    recovered_seconds = 0.0
    completed_markers = 0
    case_id = None
    inherited = 0.0
    with console.open() as stream:
        while True:
            line = stream.readline()
            if not line:
                if len(data["cases"]) == len(cases):
                    return
                time.sleep(1)
                continue
            if line.startswith("[experiment] case definition="):
                data.pop("run_status", None)
                write_report(destination, data)
                case_id = Path(line.split("definition=", 1)[1].rsplit(" fingerprint=", 1)[0]).parent
                inherited = sum(x["seconds"] for x in data["cache_builds"][:completed_markers]) + recovered_seconds
                if case_id not in outputs and case_id not in historical_outputs:
                    raise ValueError(f"Unexpected case in console: {case_id}")
            if line.startswith("[recovery] prior sampling "):
                event = json.loads(line.split("prior sampling ", 1)[1])
                recovered_rows = event["generated_rows"]
                recovered_seconds = event["elapsed_seconds"]
            if "canonical sketch-only HDF5 cache=" in line or "refreshed canonical HDF5 cache=" in line:
                # Each successful write prints one completion marker. The sampled
                # report timestamps the end of sample_operator, before HDF5 export.
                existing = data["cache_builds"]
                completed_markers += 1
                if completed_markers <= len(existing):
                    recovered_rows, recovered_seconds = 0, 0.0
                    continue
                sample = json.loads((cache/"sampling_report.json").read_text())
                profile = sample["sampling_profile"]
                rows = sample["effective_sample_count"]
                previous = existing[-1]["total_rows"] if existing else 0
                if rows - previous != profile["generated_rows"] + recovered_rows or rows <= previous:
                    raise RuntimeError("Could not reconstruct the original cache-build measurements")
                start = (datetime.fromisoformat(sample["created_utc"]).timestamp()
                         - profile["total_seconds"])
                if not existing:
                    start = (case_id/"case_definition.json").stat().st_mtime
                end = (cache/"samples.h5").stat().st_mtime
                if end < start:
                    raise RuntimeError("Invalid cache-build timestamps")
                existing.append(dict(case=str(case_id), total_rows=rows, seconds=end-start+recovered_seconds))
                recovered_rows, recovered_seconds = 0, 0.0
                write_report(destination, data)
            if case_id in outputs and line.startswith("[experiment] progressive report saved stage=gmres"):
                report = json.loads((case_id/"rsrs_report.json").read_text())
                data["cases"][case_id.name] = compare(report, inherited)
                write_report(destination, data)
            if line.startswith("Traceback (most recent call last):"):
                data["run_status"] = "runner reported a traceback; see console"
                write_report(destination, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "console", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    follow(args.bundle, args.console, args.destination)
