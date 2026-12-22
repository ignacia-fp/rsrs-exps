#!/bin/bash
#MSUB -r inlet-rsrs-validate
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 16
#MSUB -M 3500
#MSUB -T 7200
#MSUB -m work
set -eo pipefail
export RSRS_CPU_BUDGET=16
source /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/inlet-rsrs-k27692-tol1e2/environment.sh
cd "$RSRS_PILOT_ROOT"
exec >>validate.log 2>&1
date -Is
test -f "$RSRS_REFRESH_ROOT/installation-complete"
export RSRS_PILOT_WORKSPACE_BYTES=1073741824
mkdir -p validation/reference
cp -a reference/. validation/reference/
cp inlet_rsrs_operator.py validation/inlet_rsrs_operator.py
ccc_mprun -n 1 python -u pilot.py prepare --root "$RSRS_PILOT_ROOT/validation" --manifest "$RSRS_PILOT_ROOT/small-mesh/manifest.json" --k 9.9 --mesh-target 2 --minimum-ppwl 0 --expected-dimension 3520
ccc_mprun -n 1 python -u pilot.py factor --root "$RSRS_PILOT_ROOT/validation"
ccc_mprun -n 1 python -u pilot.py solve --root "$RSRS_PILOT_ROOT/validation" --validation-only --apply-threads 4
touch validation-complete
