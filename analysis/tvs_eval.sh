#!/bin/bash
#SBATCH -J TVSEVAL
#SBATCH --array=1-108%40
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH -o logs/TVSEVAL_%A_%a.out
#SBATCH -e logs/TVSEVAL_%A_%a.err
# Every step model on Mobilise-D TVS free living + lab (analysis/tvs_eval.py), one participant per array task, CPU only.
# Submit from the repo root:  mkdir -p logs && sbatch analysis/tvs_eval.sh
# Smoke test:                 sbatch --array=1 analysis/tvs_eval.sh
# When every task is done:    python analysis/tvs_eval.py --summarise
set -euo pipefail
source scripts/slurm/env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python analysis/tvs_eval.py --tvs "${TVS:-data/tvs}" --out "${OUT:-analysis/cache/tvs_eval}" ${MODELS:+--models $MODELS}
