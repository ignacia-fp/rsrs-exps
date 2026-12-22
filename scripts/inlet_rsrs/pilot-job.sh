#!/bin/bash
#MSUB -r inlet-rsrs-pilot
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 64
#MSUB -M 3500
#MSUB -T 86400
#MSUB -m work
set -eo pipefail
export RSRS_CPU_BUDGET=64
source /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/inlet-rsrs-k27692-tol1e2/environment.sh
cd "$RSRS_PILOT_ROOT"
exec >>pilot.log 2>&1
date -Is
test -f "$RSRS_REFRESH_ROOT/installation-complete"
test -f validation-complete
export RSRS_PILOT_WORKSPACE_BYTES=51539607552
MANIFEST=/ccc/work/cont003/gen18004/fierroma/pollution-platform/tools/inlet-projected-p4-25-50-tetraleaf/meshes/30/manifest.json
ccc_mprun -n 1 python -u pilot.py prepare --manifest "$MANIFEST"
ccc_mprun -n 1 python -u pilot.py factor
ccc_mprun -n 1 python -u pilot.py solve --apply-threads 16
ccc_mprun -n 1 python -u pilot.py norm --apply-threads 16 --max-applications 10
touch pilot-complete
