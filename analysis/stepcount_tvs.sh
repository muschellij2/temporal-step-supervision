#!/bin/bash
#SBATCH -J SCTVS
#SBATCH --array=1-108%40
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH -o logs/SCTVS_%A_%a.out
#SBATCH -e logs/SCTVS_%A_%a.err
# OxWearables stepcount (SSL + RF) on TVS, one participant per task (analysis/stepcount_tvs.py); pooled by
# python analysis/tvs_eval.py --summarise.   Submit from the repo root: sbatch analysis/stepcount_tvs.sh
# Rescore after a code or reference change (the cache is keyed on the participant alone, so a plain re-submit
# silently skips every task and still reports COMPLETED):
#   FORCE=1 sbatch --export=ALL,FORCE analysis/stepcount_tvs.sh
# Sensitivity analysis (ii), MicroWB counted as reference -- MUST have its own OUT:
#   OUT=analysis/cache/tvs_eval_micro REF_LEVELS=cwp_micro sbatch --export=ALL,OUT,REF_LEVELS analysis/stepcount_tvs.sh
set -euo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
PY=${PY:-$HOME/.conda/envs/stepcount/bin/python}
"$PY" analysis/stepcount_tvs.py --tvs "${TVS:-data/tvs}" --out "${OUT:-analysis/cache/tvs_eval}" ${REF_LEVELS:+--ref_levels $REF_LEVELS} ${FORCE:+--force}
