#!/bin/bash
#SBATCH -J INDIPCOV
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH -o logs/INDIPCOV_%j.out
#SBATCH -e logs/INDIPCOV_%j.err
# Does the INDIP reference cover the whole free-living recording? (analysis/indip_coverage.py)
# One job, all participants.  Submit from the repo root:  sbatch analysis/indip_coverage.sh
set -euo pipefail
source scripts/slurm/env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
python analysis/indip_coverage.py --tvs "${TVS:-data/tvs}"
