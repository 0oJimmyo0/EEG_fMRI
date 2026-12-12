#!/bin/bash
#SBATCH --job-name=cbramod-integration
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/runs/icme-pilot-v1/local.sh
export CBRAMOD_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/pilot/cbramod:$PWD/.work/working/CBraMod:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .work/env/neurobolt-replication/bin/python -u pilot/cbramod/integration.py
