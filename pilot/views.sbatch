#!/bin/bash
#SBATCH --job-name=eegfmri-views
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the EEG-fMRI checkout}"
source "${EEGFMRI_PROFILE:-.work/env/local.sh}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
exec "$EEGFMRI_PYTHON" -u pilot/views.py "$@"
