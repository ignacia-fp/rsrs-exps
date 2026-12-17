#!/usr/bin/env bash
#SBATCH --job-name=rsrs-biegrid-methods
#SBATCH --partition=paygo-fsv2-16
#SBATCH --qos=paygo-fsv2-16
#SBATCH --account=vb-ma5hpc-002
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=results/nimbus_biegrid_methods_%j.log
#SBATCH --error=results/nimbus_biegrid_methods_%j.err

set -euo pipefail
cd "${RSRS_EXPS_ROOT:-$HOME/rsrs-exps}"
source .venv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p results/biegrid_method_comparison_nimbus
/usr/bin/time -v python scripts/run_biegrid_method_comparison.py \
  --cells 100 --rank 40 --samples 2960 --max-tree-depth 6 --leaf-size 50 \
  --threads "${SLURM_CPUS_PER_TASK:-16}" \
  --output results/biegrid_method_comparison_nimbus \
  2>&1 | tee "results/biegrid_method_comparison_nimbus/run_${SLURM_JOB_ID:-local}.log"
