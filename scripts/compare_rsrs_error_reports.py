#!/usr/bin/env python3
"""Compare numerical RSRS diagnostics from two completed runs.

The script deliberately compares only numeric entries in ``errors_report.json``;
timing and catalogue metadata are handled by the other report tools.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _errors(path: Path) -> dict[str, float]:
    value = json.loads(path.read_text())
    if isinstance(value.get("errors"), dict):
        value = value["errors"]
    return {
        str(key): float(item)
        for key, item in value.items()
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="reference errors_report.json")
    parser.add_argument("candidate", type=Path, help="candidate errors_report.json")
    args = parser.parse_args()
    reference = _errors(args.reference)
    candidate = _errors(args.candidate)
    keys = sorted(set(reference) | set(candidate))
    print("metric,reference,candidate,absolute_difference,relative_difference")
    for key in keys:
        left = reference.get(key)
        right = candidate.get(key)
        if left is None or right is None:
            print(f"{key},{left},{right},,")
            continue
        difference = abs(right - left)
        scale = max(abs(left), abs(right), 1.0e-300)
        print(f"{key},{left:.16e},{right:.16e},{difference:.16e},{difference/scale:.16e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
