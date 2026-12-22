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
# Rescore after a weights or raster change (the cache is keyed on the participant, not on the weights):
#   FORCE=1 sbatch --export=ALL,FORCE analysis/tvs_eval.sh
# Sensitivity analysis (ii), MicroWB counted as reference -- MUST have its own OUT:
#   OUT=analysis/cache/tvs_eval_micro REF_LEVELS=cwp_micro sbatch --export=ALL,OUT,REF_LEVELS analysis/tvs_eval.sh
# Tier E (orient_fl), which is scored per participant on the fold / clinical cohort held out of its training, and
# must go in its own per-participant files so it does not overwrite this run (summarise pools every *_units.csv.gz):
#   MODELS="orient_fl_cv_xyz orient_fl_cv_xyz_place16 orient_fl_cv_xyz_vm_mirror \
#           orient_fl_loco_xyz orient_fl_loco_xyz_place16 orient_fl_loco_xyz_vm_mirror" \
#   TAG=_orientfl sbatch --export=ALL,MODELS,TAG analysis/tvs_eval.sh
set -euo pipefail
source scripts/slurm/env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python analysis/tvs_eval.py --tvs "${TVS:-data/tvs}" --out "${OUT:-analysis/cache/tvs_eval}" ${MODELS:+--models $MODELS} ${TAG:+--tag $TAG} ${REF_LEVELS:+--ref_levels $REF_LEVELS} ${FORCE:+--force}
