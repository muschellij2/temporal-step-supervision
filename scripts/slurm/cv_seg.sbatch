#!/bin/bash
# Running segmentation: label width x sampling rate, 5-fold participant-level CV over Clemson + OxWalk + MAREA
# (same folds, seed and recipe as cv_marea.sbatch). Array task = cell * 5 + fold:
#   cell 0  fs 15, w 5   the existing runs/cv_marea models, RE-SCORED only (writes the held-out probabilities)
#   cell 1  fs 15, w 3   with_marea + no_marea   (0.20 s labels; does no_marea still lock to walking tempo?)
#   cell 2  fs 30, w 5   with_marea              (0.17 s labels)
#   cell 3  fs 30, w 9   with_marea              (0.30 s labels: the 15 Hz w 5 label duration at twice the output resolution)
# Then:  python analysis/marea_segmentation.py --zero_shot marea_probs marea_probs_released
# Submit:  bash scripts/slurm/submit_gpu.sh scripts/slurm/cv_seg.sbatch          (smoke: EPOCHS=1 ... --array=5)
#SBATCH --job-name=tss_cv_seg
#SBATCH --array=0-19
#SBATCH --partition=bstgpu,bstgpu2,bstgpu3,gpu          # <-- only GPU workloads belong here
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
source ~/.bash_profile
set -euo pipefail
source "scripts/slurm/env.sh"
nvidia-smi -L || true
cell=$(( SLURM_ARRAY_TASK_ID / 5 )); fold=$(( SLURM_ARRAY_TASK_ID % 5 ))
common=(--device cuda:0 --folds 5 --only_fold "$fold" --num_workers "${SLURM_CPUS_PER_TASK:-4}" --epochs "${EPOCHS:-120}")
case $cell in
  0) python scripts/cv_with_marea.py "${common[@]}" --tag cv_marea --rescore ;;
  1) python scripts/cv_with_marea.py "${common[@]}" --fs 15 --label_width 3 --tag cv_seg_fs15_w3 --arms with_marea no_marea ;;
  2) python scripts/cv_with_marea.py "${common[@]}" --fs 30 --label_width 5 --tag cv_seg_fs30_w5 --arms with_marea ;;
  3) python scripts/cv_with_marea.py "${common[@]}" --fs 30 --label_width 9 --tag cv_seg_fs30_w9 --arms with_marea ;;
  *) echo "bad task $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
