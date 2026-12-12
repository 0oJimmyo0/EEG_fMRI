#!/bin/bash
#SBATCH --job-name=cbramod-supervised
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
source .work/runs/icme-pilot-v1/local.sh
export NEUROBOLT_DATA LABRAM_ROOT LABRAM_CHECKPOINT CBRAMOD_CHECKPOINT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/pilot/cbramod:$PWD/.work/working/CBraMod:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/pilot/neurobolt:$PWD/pilot/unebolt:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
case "$1" in
  refit) exec .work/env/neurobolt-replication/bin/python -u pilot/cbramod/refit.py "$2" ;;
  predict) exec .work/env/neurobolt-replication/bin/python -u pilot/cbramod/predict_supervised.py "$2" ;;
  score) exec .work/env/neurobolt-replication/bin/python -u pilot/cbramod/score_supervised.py "$2" ;;
  *) exit 2 ;;
esac
