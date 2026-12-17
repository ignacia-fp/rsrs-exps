#!/usr/bin/env bash
#SBATCH --job-name=rsrs-paper-kifmm
#SBATCH --partition=paygo-hc-44
#SBATCH --qos=paygo-hc-44
#SBATCH --account=vb-ma5hpc-002
#SBATCH --cpus-per-task=44
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --output=results/nimbus_paper_kifmm_%j.log
#SBATCH --error=results/nimbus_paper_kifmm_%j.err

set -euo pipefail
cd "${RSRS_EXPS_ROOT:-$HOME/rsrs-exps}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-44}"
POINTS="$HOME/rsrs-exps/results/sphere_surface_h5e-3_1186826_barycentres.npy"
OUT="$HOME/rsrs-exps/results/paper_kifmm_sphere_comparison"
mkdir -p "$OUT"
/usr/bin/time -v python scripts/run_kifmm_sphere_paper_comparison.py \
  --points "$POINTS" --output "$OUT" --samples 2960 --workers 4 \
  2>&1 | tee "$OUT/run_${SLURM_JOB_ID:-local}.log"
