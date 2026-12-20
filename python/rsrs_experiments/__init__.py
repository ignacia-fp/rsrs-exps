"""Reusable Python workflows for sample-fed RSRS experiments.

Heavy driver modules are imported on demand so sampling-only runs do not load
the factorisation, plotting, and bundle machinery into the FMM process.
"""

from importlib import import_module

from .cache import SampleCache
from .sampling import ParallelSamplingConfig, ParallelSamplingResult, sample_operator

__all__ = [
    "ParallelSamplingConfig",
    "ParallelSamplingResult",
    "RsrsRunResult",
    "OperatorCache",
    "SampleCache",
    "run_calibration",
    "LevelWork",
    "plan_thread_schedule",
    "CATALOGS",
    "compile_case",
    "render_script",
    "run_case",
    "run_bundle",
    "run_rsrs",
    "sample_operator",
    "build_timing_report",
    "write_timing_outputs",
]

_LAZY = {
    "RsrsRunResult": ("runner", "RsrsRunResult"),
    "OperatorCache": ("runner", "OperatorCache"),
    "run_rsrs": ("runner", "run_rsrs"),
    "run_case": ("runner", "run_case"),
    "run_bundle": ("runner", "run_bundle"),
    "run_calibration": ("calibration", "run_calibration"),
    "LevelWork": ("thread_scheduling", "LevelWork"),
    "plan_thread_schedule": ("thread_scheduling", "plan_thread_schedule"),
    "CATALOGS": ("configuration", "CATALOGS"),
    "compile_case": ("configuration", "compile_case"),
    "render_script": ("configuration", "render_script"),
    "build_timing_report": ("timing", "build_timing_report"),
    "write_timing_outputs": ("timing", "write_timing_outputs"),
}


def __getattr__(name):
    try:
        module_name, attribute = _LAZY[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value
