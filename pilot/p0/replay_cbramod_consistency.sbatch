#!/bin/bash
#SBATCH --job-name=icme-p0-cbra-replay
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --output=.work/runs/primary-cohort-p0/correction-v2/cbramod-replay-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
source .work/runs/icme-pilot-v1/local.sh
export CBRAMOD_ROOT="$PWD/.work/working/CBraMod"
export NEUROBOLT_DATA CBRAMOD_ROOT CBRAMOD_CHECKPOINT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/pilot/p0:$PWD/pilot/cbramod:$PWD/pilot/icme:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot:$CBRAMOD_ROOT:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .work/env/neurobolt-replication/bin/python -u pilot/p0/replay_cbramod_consistency.py
