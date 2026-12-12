#!/bin/bash
#SBATCH --job-name=neurobolt-data-check
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export NEUROBOLT_DATA PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/NeuroBOLT:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/pilot/neurobolt:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .work/env/neurobolt-replication/bin/python -u pilot/neurobolt/verify_scaling.py
