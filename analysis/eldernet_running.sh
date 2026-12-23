#!/bin/bash
#SBATCH -J ELDRUN
#SBATCH -p shared
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH -o logs/ELDRUN_%j.out
#SBATCH -e logs/ELDRUN_%j.err
# The ElderNet half of the running check in docs/free_living_benchmark.md section 11. Three runs, serially,
# all small (MAREA is 332 min of signal / 19301 windows, StrikeWatch 25 min):
#   1. StrikeWatch         analysis/eldernet_strikewatch.py       -> cache/eldernet_strikewatch
#   2. MAREA unclipped     analysis/eldernet_detection_extra.py   -> cache/eldernet_marea_force
#   3. MAREA clipped +-2 g        "            "    --clip 2.0    -> cache/eldernet_marea_clip2g
# 2 and 3 are the ElderNet arm of the clipping ablation that resolved the StrikeWatch confound for stepcount;
# 2 re-runs the unclipped condition in the same environment so the two arms are comparable line for line.
# All three force the step and cadence heads on every window (--force-heads); `dense` still marks the
# bout-interior windows, so filtering on it reproduces analysis/cache/eldernet_extra exactly.
# Submit from the repo root:
#   mkdir -p logs
#   export PY=... PIPE=... WEIGHTS=...        # see memory/eldernet-cluster-paths.md
#   sbatch --export=ALL,PY,PIPE,WEIGHTS analysis/eldernet_running.sh
# profiles are not written for set -u, so source before the strict mode
[ -f ~/.bash_profile ] && source ~/.bash_profile
set -euo pipefail
if [ -z "${PY:-}" ] || [ -z "${PIPE:-}" ] || [ -z "${WEIGHTS:-}" ]; then
  command -v Rscript >/dev/null || { echo "Rscript not on PATH after ~/.bash_profile: load conda_R there, or set PY, PIPE, WEIGHTS"; exit 1; }
  r=$(Rscript -e 'suppressMessages(gaitquality::py_require_gaitquality());
                  cat(reticulate::py_config()$python, system.file("python", package = "gaitquality"),
                      gaitquality::gq_weights_dir(), sep = "\n")' | tail -3)
  PY=${PY:-$(sed -n 1p <<<"$r")}
  PIPE=${PIPE:-$(sed -n 2p <<<"$r")}
  WEIGHTS=${WEIGHTS:-$(sed -n 3p <<<"$r")}
fi
echo "python: $PY"; echo "pipeline: $PIPE"; echo "weights: $WEIGHTS"
[ "$(ls "$WEIGHTS"/*.pt 2>/dev/null | wc -l)" -ge 6 ] || {
  echo "fewer than 6 .pt files in $WEIGHTS: run gaitquality::gq_download_weights() in R, or set WEIGHTS"; exit 1; }
[ -e data/marea.csv.gz ] || { echo "data/marea.csv.gz missing (symlink it to the shared copy)"; exit 1; }
[ -d data/strikewatch/repo/data/csv ] || { echo "data/strikewatch/repo/data/csv missing"; exit 1; }
T=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T

echo "=== 1/3 StrikeWatch ==="
"$PY" analysis/eldernet_strikewatch.py --pipeline "$PIPE" --weights "$WEIGHTS" --threads "$T" \
    --out analysis/cache/eldernet_strikewatch

echo "=== 2/3 MAREA, unclipped ==="
"$PY" analysis/eldernet_detection_extra.py --pipeline "$PIPE" --weights "$WEIGHTS" --threads "$T" \
    --only MAREA --force-heads --out analysis/cache/eldernet_marea_force

echo "=== 3/3 MAREA, clipped to +-2 g ==="
"$PY" analysis/eldernet_detection_extra.py --pipeline "$PIPE" --weights "$WEIGHTS" --threads "$T" \
    --clip 2.0 --force-heads --out analysis/cache/eldernet_marea_clip2g
echo "done"
