#!/bin/bash
#SBATCH -J ELDEVAL
#SBATCH --array=1-108%50
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o logs/ELDEVAL_%A_%a.out
#SBATCH -e logs/ELDEVAL_%A_%a.err
# ElderNet in tvs_eval's schema (analysis/eldernet_tvs_eval.py), one participant per array task, written into
# analysis/cache/tvs_eval/per_participant beside the other models. Submit from the repo root with R available:
#   mkdir -p logs && sbatch analysis/eldernet_tvs_eval.sh
# The job sources ~/.bash_profile, which loads the conda_R that has gaitquality installed.
# then, when this and analysis/tvs_eval.sh / stepcount_tvs.sh are done:
#   python analysis/tvs_eval.py --summarise
# Uses the same Python, pipeline and weights as gaitquality() in R, found through R; override any of them with
# PY=<python>, PIPE=<gaitquality inst/python dir>, WEIGHTS=<dir with the 6 .pt files>.
# the conda_R that has gaitquality (a batch job does not run the login profile itself); profiles are not
# written for set -u, so source it before the strict mode
[ -f ~/.bash_profile ] && source ~/.bash_profile
set -euo pipefail
TVS=${TVS:-data/tvs}
OUT=${OUT:-analysis/cache/tvs_eval}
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
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
"$PY" analysis/eldernet_tvs_eval.py --tvs "$TVS" --out "$OUT" --pipeline "$PIPE" --weights "$WEIGHTS"
