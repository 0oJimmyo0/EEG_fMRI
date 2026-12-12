#!/bin/bash
#SBATCH --job-name=neurobolt-evaluate
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export NEUROBOLT_DATA LABRAM_ROOT LABRAM_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/NeuroBOLT:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/pilot/neurobolt:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
exec .work/env/neurobolt-replication/bin/python -u pilot/neurobolt/evaluate_scaling.py "${1:?mode}"
