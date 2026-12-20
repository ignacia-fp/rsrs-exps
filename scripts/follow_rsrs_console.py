"""Follow an existing RSRS console and label sampling with the current plan state."""
import argparse
from pathlib import Path
import re
import time


def follow(log, levels, points):
    level = levels[0]
    active = points
    print(f"[rsrs][plan] levels={levels} active_dofs={points}", flush=True)
    with log.open() as stream:
        while True:
            line = stream.readline()
            if not line:
                time.sleep(1)
                continue
            if line.startswith("[experiment] case definition="):
                level, active = levels[0], points
            if line.startswith("[experiment] starting RSRS factorization"):
                # A run may replay levels after growing its sample cache.
                level, active = levels[0], points
            transition = re.search(r"\[rsrs\]\[level\] level=(\d+).*dofs=\d+->(\d+)", line)
            if transition:
                previous, active = map(int, transition.groups())
                pos = levels.index(previous)
                level = levels[pos+1] if pos+1 < len(levels) else "root"
            entry = re.match(r"Current Level: (\d+)", line)
            if entry:
                level = int(entry[1])
            if " level=" not in line and line.startswith(("[sampling]", "[sampling-worker]", "[validation]", "[validation-worker]")):
                phase, _, message = line.partition(" ")
                line = f"{phase} level={level} active_dofs={active} {message}"
            print(line, end="", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    parser.add_argument("--points", type=int, required=True)
    args = parser.parse_args()
    follow(args.log, args.levels, args.points)
