#!/bin/bash
# Real per-frame presentation timestamps for the Clemson pedometer videos (array over tasks.txt).
# Gates every TIMING claim from the video pipeline; counts do not need it.
# Submit:  sbatch --array=1-90%30 scripts/slurm/clemson_pts.sbatch
#SBATCH --job-name=tss_clem_pts
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

HAR_REPO="${HAR_REPO:-/dcs05/ciprian/smart/har_realworld_annotation}"
TASKS="${TASKS:-analysis/cache/clemson_video/tasks.txt}"
POSEDIR="${POSEDIR:-analysis/cache/clemson_video/pose}"
OUTDIR="${OUTDIR:-analysis/cache/clemson_video/pts}"

source "${HAR_REPO}/scripts/jhpce/env.sh"

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${TASKS}")
read -r pid act video <<< "$line"
out="${OUTDIR}/${pid}/${act}.npz"
pose="${POSEDIR}/${pid}/${act}.npz"

echo "task ${SLURM_ARRAY_TASK_ID}: ${pid} ${act}"
if [[ ! -s "$pose" ]]; then echo "  no pose at $pose, skipping"; exit 0; fi
if [[ -s "$out" && -z "${FORCE:-}" ]]; then echo "  exists, skipping"; exit 0; fi

python -I "${HAR_REPO}/python/extract_pts.py" "$video" --pose "$pose" -o "$out"
