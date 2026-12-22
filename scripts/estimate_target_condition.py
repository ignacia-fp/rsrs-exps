#!/usr/bin/env python3
"""Compatibility entry point; prefer rsrs-experiment estimate-condition."""
import sys
from rsrs_experiments.conditioning import estimate_condition
from rsrs_experiments.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "estimate-condition")
    raise SystemExit(main())
