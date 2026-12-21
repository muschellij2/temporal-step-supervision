#!/bin/bash
# Orientation arms trained WITH Mobilise-D TVS free living (cohort tvs_fl) and TVS lab, on top of Clemson + OxWalk + MAREA.
# Array task 0-4: 5-fold participant-level CV (a TVS participant's lab and free-living records share a fold);
#            5-10: leave one clinical cohort out (CHF, COPD, HA, MS, PD, PFF).
# Build the free-living record cache once first (CPU, ~10-20 min), then the GPU array:
#   jid=$(sbatch --parsable -p shared -c 2 --mem=48G -t 2:00:00 -o logs/tvsfl_cache_%j.out \
#         --wrap 'source scripts/slurm/env.sh; python -c "import sys; sys.path.insert(0,\"scripts\"); import tvs_records as t; print(len(t.load_tvs_fl_records()))"')
#   bash scripts/slurm/submit_gpu.sh scripts/slurm/orient_fl.sbatch --dependency=afterok:$jid
# Summarise: python analysis/orient_fl_summary.py
#SBATCH --job-name=tss_orient_fl
#SBATCH --array=0-10
#SBATCH --partition=bstgpu,bstgpu2,bstgpu3,gpu          # <-- only GPU workloads belong here
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
source ~/.bash_profile
set -euo pipefail
source "scripts/slurm/env.sh"
nvidia-smi -L || true
SPLITS=(fold0 fold1 fold2 fold3 fold4 clin_CHF clin_COPD clin_HA clin_MS clin_PD clin_PFF)
split=${SPLITS[$SLURM_ARRAY_TASK_ID]}
proto=$([[ $split == clin_* ]] && echo loco_clin || echo cv)
python scripts/orient_cv.py --device cuda:0 --protocol "$proto" --only_split "$split" \
    --arms ${ARMS:-xyz xyz_place16 xyz_vm_mirror} --cohorts clemson oxwalk marea tvs tvs_fl \
    --tag orient_fl --rot_eval 0 --num_workers "${SLURM_CPUS_PER_TASK:-4}" --epochs "${EPOCHS:-120}"
