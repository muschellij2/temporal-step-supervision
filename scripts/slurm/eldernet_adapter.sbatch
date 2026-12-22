#!/bin/bash
# Re-score ElderNet's cached TVS window output in the schema tvs_eval.py / stepcount_tvs.py share, so ElderNet lands in
# the same pooled tables (analysis/eldernet_adapter.py; see its docstring for the rate estimator and for why the
# gaitquality end-to-end view is deliberately not rebuilt here).
#
# Reads  analysis/cache/eldernet_tvs/per_participant/<cohort>_<id>_{fl,lab}_windows.csv.gz  (from analysis/eldernet_tvs.sh)
# Writes analysis/cache/tvs_eval/per_participant/<cohort>_<id>_eldernet_{units,bouts}.csv.gz
#
# CPU only and cheap: all 108 participants run in about three minutes, so this is a single task, not an array.
# Submit from the repo root:
#   sbatch scripts/slurm/eldernet_adapter.sbatch
# Then re-pool:
#   sbatch --dependency=afterok:<jobid> --wrap "source scripts/slurm/env.sh && python analysis/tvs_eval.py --summarise"
#SBATCH --job-name=tss_eld_adapt
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
source ~/.bash_profile
set -euo pipefail
source "scripts/slurm/env.sh"

[ -d analysis/cache/eldernet_tvs/per_participant ] || {
  echo "ERROR: analysis/cache/eldernet_tvs/per_participant missing - run analysis/eldernet_tvs.sh first" >&2; exit 1; }

python analysis/eldernet_adapter.py --all --force
echo "== wrote $(ls analysis/cache/tvs_eval/per_participant/*_eldernet_units.csv.gz | wc -l) participants"
