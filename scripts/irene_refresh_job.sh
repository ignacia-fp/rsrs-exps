#!/usr/bin/env bash
# Run this body through ccc_msub with an explicit allocation and dependency.
set -euo pipefail
stage=${1:?stage: sweep, cleanup, f16, or calibration}
export RSRS_PREVIOUS_ROOT=${RSRS_PREVIOUS_ROOT:-/ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221}
export RSRS_REFRESH_ROOT=${RSRS_REFRESH_ROOT:-$RSRS_PREVIOUS_ROOT/experiments/rsrs-refresh-20261222}
export RSRS_REFRESH_BUILD_ROOT=${RSRS_REFRESH_BUILD_ROOT:-/ccc/scratch/cont003/gen18004/fierroma/rsrs-refresh-20261222}
cd "$RSRS_REFRESH_ROOT"
mkdir -p "$stage"
exec >>"$stage/live.log" 2>&1
date -Is
if [[ "$stage" == cleanup ]]; then
    set +u
    source "$RSRS_PREVIOUS_ROOT/activate.sh"
    set -u
    # Dependency termination alone does not establish successful completion.
    python - "$RSRS_PREVIOUS_ROOT" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])/'experiments/f16wt-tolerances-depth7'
for case in json.loads((root/'bundle.json').read_text())['cases']:
    report=json.loads((pathlib.Path(case['output'])/'rsrs_report.json').read_text())
    if report['status']!='complete':raise RuntimeError('F16wt producer is incomplete; defer cleanup')
PY
    mkdir -p archives
    # Preserve offline dependency sources as one work-filesystem entry.
    if [[ -d "$RSRS_PREVIOUS_ROOT/vendor" && ! -L "$RSRS_PREVIOUS_ROOT/vendor" && ! -f archives/legacy-vendor.tar.gz ]]; then
        tar -czf "$RSRS_REFRESH_BUILD_ROOT/legacy-vendor.tar.gz.tmp" -C "$RSRS_PREVIOUS_ROOT" vendor
        mv "$RSRS_REFRESH_BUILD_ROOT/legacy-vendor.tar.gz.tmp" archives/legacy-vendor.tar.gz
    fi
    lfs quota -g gen18004 /ccc/work/cont003 >cleanup/quota-before.txt
    ccc_mprun -n 1 python -u scripts/irene_refresh_cleanup.py "$RSRS_PREVIOUS_ROOT" "$RSRS_REFRESH_BUILD_ROOT/legacy-preserved" --apply
    lfs quota -g gen18004 /ccc/work/cont003 >cleanup/quota-after.txt
else
    test -f installation-complete || { echo '[guard] validated installation is missing'; exit 1; }
    export RSRS_CPU_BUDGET=64
    # The platform activation scripts are not compatible with nounset.
    set +u
    source "$RSRS_REFRESH_ROOT/activate.sh"
    set -u
    case "$stage" in
        sweep) python -u scripts/run_irene_refresh_sweep.py ;;
        f16)
            test -f sweep/complete && test -f cleanup/complete
            python -u scripts/run_irene_refresh_f16.py ;;
        calibration)
            test -f f16/complete
            python -u scripts/calibrate_irene_refresh_fmm.py ;;
        *) echo "Unknown stage $stage"; exit 2 ;;
    esac
fi
touch "$stage/complete"
date -Is
