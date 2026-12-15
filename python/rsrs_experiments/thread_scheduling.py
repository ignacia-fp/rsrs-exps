"""Calibration-driven Rayon/BLAS scheduling plans.

This module is deliberately independent of the native factorizer.  It makes
the policy and its predictions testable before the Rust level loop consumes
the schedule.  ``fixed`` reproduces the current behavior; ``adaptive``
chooses a Rayon/BLAS pair per level under a core budget.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class LevelWork:
    level: int
    boxes: int
    panel_size: int
    kernel: str = "qr"


@dataclass(frozen=True)
class LevelThreadChoice:
    level: int
    boxes: int
    panel_size: int
    kernel: str
    rayon_threads: int
    blas_threads: int
    predicted_seconds: float
    policy: str
    verification_mode: str


def _candidate_blas_threads(profile: Mapping, fallback: int) -> list[int]:
    values = {
        max(1, int(fallback)),
        *(
            int(row["blas_threads"])
            for row in profile.get("measurements", [])
            if int(row.get("blas_threads", 0)) > 0
        ),
    }
    return sorted(values)


def _kernel_time(profile: Mapping, kernel: str, size: int, blas_threads: int) -> float:
    rows = [
        row
        for row in profile.get("measurements", [])
        if row["kernel"] == kernel and int(row["blas_threads"]) == blas_threads
    ]
    if not rows:
        return float("inf")
    nearest_size = min(
        (int(row["size"]) for row in rows), key=lambda value: abs(value - size)
    )
    return min(
        float(row["seconds"])
        for row in rows
        if int(row["size"]) == nearest_size
    )


def plan_thread_schedule(
    levels: Iterable[LevelWork],
    *,
    policy: str = "fixed",
    available_cores: int,
    fixed_rayon_threads: int,
    fixed_blas_threads: int,
    profile_path: Path | None = None,
    allow_unverified_backend: bool = False,
) -> list[LevelThreadChoice]:
    """Return a deterministic per-level thread plan.

    ``fixed`` is the legacy policy.  ``adaptive`` minimizes a calibrated
    estimate of the level time while enforcing ``rayon * blas <= cores`` and
    ``rayon <= boxes``.  The scheduler never applies thread settings itself.
    """
    policy = policy.lower()
    if policy not in {"fixed", "adaptive"}:
        raise ValueError("policy must be 'fixed' or 'adaptive'")
    cores = max(1, int(available_cores))
    profile = json.loads(Path(profile_path).expanduser().read_text()) if profile_path else {}
    verified = bool(profile.get("thread_control_supported", False))
    if policy == "adaptive" and not verified and not allow_unverified_backend:
        policy = "fixed"
    blas_candidates = _candidate_blas_threads(profile, fixed_blas_threads)
    choices = []
    for work in levels:
        boxes = max(1, int(work.boxes))
        if policy == "fixed":
            rayon = max(1, min(int(fixed_rayon_threads), cores))
            blas = max(1, int(fixed_blas_threads))
            predicted = _kernel_time(profile, work.kernel, work.panel_size, blas)
            if math.isfinite(predicted):
                predicted *= math.ceil(boxes / rayon)
            else:
                predicted = 0.0
            choices.append(
                LevelThreadChoice(
                    work.level, boxes, work.panel_size, work.kernel, rayon, blas,
                    predicted, "fixed", "verified" if verified else "unknown",
                )
            )
            continue
        candidates = []
        for blas in blas_candidates:
            rayon_limit = min(boxes, cores // max(1, blas))
            for rayon in range(1, rayon_limit + 1):
                seconds = _kernel_time(profile, work.kernel, work.panel_size, blas)
                if math.isfinite(seconds):
                    candidates.append((math.ceil(boxes / rayon) * seconds, rayon, blas))
        if not candidates:
            raise ValueError(
                f"profile has no timing for kernel={work.kernel!r}, size={work.panel_size}"
            )
        predicted, rayon, blas = min(candidates, key=lambda item: (item[0], -item[1], item[2]))
        choices.append(
            LevelThreadChoice(
                work.level, boxes, work.panel_size, work.kernel, rayon, blas,
                predicted, "adaptive", "verified" if verified else "empirical",
            )
        )
    return choices


def schedule_to_json(choices: Iterable[LevelThreadChoice]) -> list[dict]:
    return [asdict(choice) for choice in choices]
