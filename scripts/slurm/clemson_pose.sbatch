#!/bin/bash
# Pose estimation on the Clemson pedometer videos (https://cecas.clemson.edu/tracking/Pedometer/Videos.zip).
# One array task = one participant x activity (90 videos: 30 participants x Regular/SemiRegular/Irregular).
#
# The pose code is reused from the sibling project har_realworld_annotation; only the data and the
# downstream event/validation steps are Clemson-specific. Set HAR_REPO if it lives elsewhere.
#
# The released videos are 640x480 PORTRAIT at 29.97 fps showing feet and lower legs only -- no torso.
# So, unlike the RealWorld videos (1920x1080, whole body), we run the detector at full resolution
# (--scale 1.0): the frame is already small and the person crop would otherwise be upsampled.
#
# Build the task list first:  python scripts/clemson_video_tasks.py
# Submit:                     sbatch --array=1-90%30 scripts/slurm/clemson_pose.sbatch
# Smoke test:                 sbatch --array=1 scripts/slurm/clemson_pose.sbatch
#SBATCH --job-name=tss_clem_pose
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

HAR_REPO="${HAR_REPO:-/dcs05/ciprian/smart/har_realworld_annotation}"
TASKS="${TASKS:-analysis/cache/clemson_video/tasks.txt}"
OUTDIR="${OUTDIR:-analysis/cache/clemson_video/pose}"

# conda env + cached rtmlib weights come from the sibling project's env script
source "${HAR_REPO}/scripts/jhpce/env.sh"

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${TASKS}")
read -r pid act video <<< "$line"
echo "[$(date)] task ${SLURM_ARRAY_TASK_ID}: ${pid} ${act} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK}"
echo "  video: ${video}"

mkdir -p "${OUTDIR}/${pid}"
out="${OUTDIR}/${pid}/${act}.npz"
if [[ -s "$out" && -z "${FORCE:-}" ]]; then
  echo "  exists, skipping (FORCE=1 to redo): $out"
  exit 0
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python -I "${HAR_REPO}/python/extract_pose.py" "$video" -o "$out" \
    --scale "${SCALE:-1.0}" --mode "${MODE:-balanced}" \
    --det-frequency "${DET_FREQ:-5}" --threads "${SLURM_CPUS_PER_TASK}"

echo "[$(date)] done -> $out"
