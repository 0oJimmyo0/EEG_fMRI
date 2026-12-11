#!/bin/bash
#SBATCH --job-name=eegfmri-stage-c
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export EEGFMRI_PYTHON LABRAM_ROOT LABRAM_CHECKPOINT NEUROBOLT_DATA
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/pilot:$PWD/pilot/stage_c"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp" MNE_DONTWRITE_HOME=true
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
task="${1:?}"
shift
case "$task" in audit|check_release|c0|test|features|lemon|augment|objective|learn|paired|summary) ;; *) exit 2 ;; esac
exec "$EEGFMRI_PYTHON" -u "pilot/stage_c/$task.py" "$@"
