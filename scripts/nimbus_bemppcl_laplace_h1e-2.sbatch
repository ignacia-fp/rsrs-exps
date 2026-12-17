#!/bin/bash
# Bempp-cl/KiFMM Laplace sphere, h=0.01 (299,510 DP0 DOFs).
# Historical RSRS comparison: fixed rank 40, 4,080 samples.
#SBATCH --job-name=rsrs-bemppcl-laplace
#SBATCH --partition=paygo-fsv2-16
#SBATCH --qos=paygo-fsv2-16
#SBATCH --account=vb-ma5hpc-002
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=12:00:00
#SBATCH --output=/shared/home/mibfp20/rsrs-exps/results/nimbus_bemppcl_laplace_%j.log
#SBATCH --error=/shared/home/mibfp20/rsrs-exps/results/nimbus_bemppcl_laplace_%j.err

set -euo pipefail
cd /shared/home/mibfp20/rsrs-exps
source .venv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=8
export BEMPP_KIFMM_LIBRARY=/shared/home/mibfp20/rsrs-exps/external/kifmm-for-rsrs/kifmm/python/kifmm_py/_kifmm_rs/lib_kifmm_rs.so
export LD_LIBRARY_PATH=/shared/home/mibfp20/opt/mesa-glu/usr/lib64:/shared/home/mibfp20/opt/openblas/lib:${LD_LIBRARY_PATH:-}

echo "[job] host=$(hostname) start=$(date -Is)"
echo "[job] case=configs/nimbus_bemppcl_laplace_h1e-2.json"
/usr/bin/time -v rsrs-experiment run-case configs/nimbus_bemppcl_laplace_h1e-2.json
echo "[job] end=$(date -Is)"
