#!/bin/bash
#SBATCH --job-name=unebolt-verify
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export LABRAM_ROOT LABRAM_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/UnEBOLT:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/neurobolt:$PWD/pilot/unebolt:$PWD/.work/env/unebolt-yaml:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .work/env/neurobolt-replication/bin/python -u pilot/unebolt/verify_data.py
