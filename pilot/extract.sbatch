#!/bin/bash
#SBATCH --job-name=eegfmri-extract
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the EEG-fMRI checkout}"
source "${EEGFMRI_PROFILE:-.work/env/local.sh}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/.work/cache" MNE_DONTWRITE_HOME=true
export TMPDIR="$PWD/.work/tmp"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
exec 9>".work/cache/extraction.lock"
flock -n 9
exec "$EEGFMRI_PYTHON" -u pilot/extract.py \
    --data "$NEUROBOLT_DATA" --release .work/data/neurobolt-release.json \
    --labram "$LABRAM_ROOT" --checkpoint "$LABRAM_CHECKPOINT" "$@"
