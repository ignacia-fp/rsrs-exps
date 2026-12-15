#!/usr/bin/env python3
"""Extract DP0 collocation points from the cached sphere mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import bempp_cl.api
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    if args.output.exists():
        points = np.load(args.output, mmap_mode="r")
        print(f"[sphere-points] reusing {args.output}: shape={points.shape}")
        return

    print(f"[sphere-points] importing {args.mesh}")
    grid = bempp_cl.api.import_grid(str(args.mesh))
    vertices = np.asarray(grid.vertices).T
    elements = np.asarray(grid.elements).T
    points = vertices[elements].mean(axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, points)
    print(
        f"[sphere-points] wrote {args.output}: shape={points.shape} "
        f"dtype={points.dtype}"
    )


if __name__ == "__main__":
    main()
