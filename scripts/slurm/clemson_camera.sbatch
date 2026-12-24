#!/bin/bash
# Per-frame camera motion for the Clemson pedometer videos (array over tasks.txt).
# Submit:  sbatch --array=1-90%30 scripts/slurm/clemson_camera.sbatch
#SBATCH --job-name=tss_clem_cam
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

HAR_REPO="${HAR_REPO:-/dcs05/ciprian/smart/har_realworld_annotation}"
TASKS="${TASKS:-analysis/cache/clemson_video/tasks.txt}"
POSEDIR="${POSEDIR:-analysis/cache/clemson_video/pose}"
OUTDIR="${OUTDIR:-analysis/cache/clemson_video/camera}"

source "${HAR_REPO}/scripts/jhpce/env.sh"

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${TASKS}")
read -r pid act video <<< "$line"
out="${OUTDIR}/${pid}/${act}.npz"
pose="${POSEDIR}/${pid}/${act}.npz"

echo "task ${SLURM_ARRAY_TASK_ID}: ${pid} ${act}"
if [[ ! -s "$pose" ]]; then echo "  no pose at $pose, skipping"; exit 0; fi
if [[ -s "$out" && -z "${FORCE:-}" ]]; then echo "  exists, skipping"; exit 0; fi

python -I "${HAR_REPO}/python/camera_motion.py" "$video" \
    --pose "$pose" --scale "${SCALE:-0.5}" -o "$out"
