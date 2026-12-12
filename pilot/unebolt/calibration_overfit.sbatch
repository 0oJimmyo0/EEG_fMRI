#!/bin/bash
#SBATCH --job-name=unebolt-calibration-overfit
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export LABRAM_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/UnEBOLT:$PWD/pilot:$PWD/pilot/neurobolt:$PWD/pilot/unebolt:$PWD/.work/env/unebolt-yaml:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
exec .work/env/neurobolt-replication/bin/python -u pilot/unebolt/calibration_overfit.py
