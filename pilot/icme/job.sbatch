#!/bin/bash
#SBATCH --job-name=eegfmri-icme-pilot
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:55:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
if [[ -f .work/runs/icme-pilot-v1/local.sh ]]; then
    source .work/runs/icme-pilot-v1/local.sh
fi
export EEGFMRI_PYTHON LABRAM_ROOT LABRAM_CHECKPOINT NEUROBOLT_DATA
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$PWD/.work/runs/icme-pilot-v1/cache"
export TMPDIR="$PWD/.work/runs/icme-pilot-v1/tmp" MNE_DONTWRITE_HOME=true
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
task="${1:?}"
shift
case "$task" in replay|extract_frozen|grouped|supervised|aggregate|test_icme|robust) ;; *) exit 2 ;; esac
exec "$EEGFMRI_PYTHON" -u "pilot/icme/$task.py" "$@"
