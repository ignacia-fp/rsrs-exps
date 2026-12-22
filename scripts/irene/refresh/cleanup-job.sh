#!/bin/bash
#MSUB -r rsrs-refresh-cleanup
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 2
#MSUB -M 3500
#MSUB -T 7200
#MSUB -m work
exec /bin/bash /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/rsrs-refresh-20261222/scripts/irene_refresh_job.sh cleanup
