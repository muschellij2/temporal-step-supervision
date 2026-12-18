#!/bin/bash
#SBATCH -J TVSRED
#SBATCH --array=1-108%20
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/TVSRED_%A_%a.out
#SBATCH -e logs/TVSRED_%A_%a.err
# Reduce the unzipped Mobilise-D TVS data, one participant per array task (see reduce_mobilised_tvs.py).
# Submit from the repo root:  mkdir -p logs && sbatch scripts/reduce_mobilised_tvs.sh   (activates conda env tss)
# Check the array size first: python scripts/reduce_mobilised_tvs.py --raw $RAW --out $OUT --list
# Runs in the conda env tss (override with ENV=<name>), or with PY=<python> to skip conda.
set -euo pipefail
RAW=${RAW:-/dcs05/ciprian/smart/accel_data/raw/tvs}
OUT=${OUT:-/dcs05/ciprian/smart/temporal-step-supervision/data/tvs}
if [ -z "${PY:-}" ]; then
  command -v conda >/dev/null || { echo "conda not on PATH: load it before sbatch, or set PY"; exit 1; }
  set +u                      # conda's activate scripts reference unset variables
  eval "$(conda shell.bash hook)"
  conda activate "${ENV:-tss}"
  set -u
  PY=python
fi
"$PY" -c "import numpy, pandas, scipy" || { echo "$PY lacks numpy/pandas/scipy"; exit 1; }
echo "python: $(command -v "$PY")"
"$PY" scripts/reduce_mobilised_tvs.py --raw "$RAW" --out "$OUT"
