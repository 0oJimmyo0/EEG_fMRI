#!/bin/bash
#SBATCH --job-name=eegfmri-gate1
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the EEG-fMRI checkout}"
source "${EEGFMRI_PROFILE:-.work/env/local.sh}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.work/cache" MNE_DONTWRITE_HOME=true
export TMPDIR="$PWD/.work/tmp"
exec "$EEGFMRI_PYTHON" -u pilot/evaluate.py "$@"
