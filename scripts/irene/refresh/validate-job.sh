#!/bin/bash
#MSUB -r rsrs-refresh-check
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 4
#MSUB -M 3500
#MSUB -T 900
#MSUB -m work
set -eo pipefail
cd /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/rsrs-refresh-20261222
exec >>validation.log 2>&1
export RSRS_CPU_BUDGET=4
source ./activate.sh
ccc_mprun -n1 python -u verify-stack.py
sha256sum lib/*.so python/bempp_rsrs/_bempp_rsrs.abi3.so >library.sha256
touch installation-complete
