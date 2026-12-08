#!/bin/bash
# Compare the original authors' released per-fold CV models (runs/temporal-step-supervision-main-weights.zip) with our
# final models on the external sets. Inference only, no training. One array task per job (3 tasks, all at once):
#   0 parity   tests/check_released_parity.py: released folds re-score their own held-out Clemson/OxWalk subjects
#   1 marea    analysis/marea_eval.py --only marea                 -> analysis/cache/marea_counts_released.csv (+ probs)
#   2 tvs      analysis/orient_tvs.py                              -> analysis/cache/orient_tvs_{recordings,participants}_released.csv
# Models: released_clemson / released_oxwalk (fold ensembles; every fold also gets its own rows) + our clemson combined all3 oxwalk.
#
# Before submitting:
#   scp runs/temporal-step-supervision-main-weights.zip  jhpce:<repo>/runs/       # runs/ and *.pt are gitignored
#   python scripts/prepare_released_weights.py                                   # -> runs/released/{clemson,oxwalk}/fold_XX
# Submit (from the repo root):
#   bash scripts/slurm/submit_gpu.sh scripts/slurm/released_eval.sbatch
#   LIMIT=2 bash scripts/slurm/submit_gpu.sh scripts/slurm/released_eval.sbatch --array=2 --time=00:30:00     # smoke test (TVS, 2 participants)
# Smoke-test outputs carry the _smoke tag and are safe to delete:  rm analysis/cache/*_smoke*
# Task 0 fails if any held-out prediction differs from the authors' by > 0.5 % (it passed locally on all OxWalk folds).
#SBATCH --job-name=tss_released
#SBATCH --array=0-2
#SBATCH --partition=bstgpu,bstgpu2,bstgpu3,gpu          # <-- only GPU workloads belong here
#SBATCH --gres=gpu:tesh100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
source ~/.bash_profile
set -euo pipefail
source "scripts/slurm/env.sh"
nvidia-smi -L || true

MODELS="released_clemson released_oxwalk clemson combined all3 oxwalk"
TAG="${LIMIT:+_smoke}"
for f in runs/released/clemson/fold_15/model.pt runs/released/oxwalk/fold_10/bin_ranges.csv; do
  [ -f "$f" ] || { echo "ERROR: $f missing - run python scripts/prepare_released_weights.py first" >&2; exit 1; }
done

case "$SLURM_ARRAY_TASK_ID" in
  0)
    python tests/check_released_parity.py --device cuda:0 ;;
  1)
    [ -z "${LIMIT:-}" ] || echo "note: marea_eval has no --limit; scoring all 68 MAREA recordings"
    python analysis/marea_eval.py --only marea --force --models $MODELS --tag "_released${TAG}" ;;
  2)
    python analysis/orient_tvs.py --device cuda:0 --models $MODELS --tag "_released${TAG}" ${LIMIT:+--limit $LIMIT} ;;
  *)
    echo "unknown task $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
