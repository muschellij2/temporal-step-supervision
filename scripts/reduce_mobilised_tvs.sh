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
# Submit from the repo root:  mkdir -p logs && sbatch scripts/reduce_mobilised_tvs.sh
# Check the array size first: python scripts/reduce_mobilised_tvs.py --raw $RAW --out $OUT --list
# Set PY to a python with numpy, pandas and scipy (default: python3 on PATH).
set -euo pipefail
RAW=${RAW:-/dcs05/ciprian/smart/accel_data/raw/tvs}
OUT=${OUT:-/dcs05/ciprian/smart/temporal-step-supervision/data/tvs}
PY=${PY:-python3}
"$PY" scripts/reduce_mobilised_tvs.py --raw "$RAW" --out "$OUT"
