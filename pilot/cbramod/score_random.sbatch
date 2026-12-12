#!/bin/bash
#SBATCH --job-name=cbramod-ridge-score
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/pilot/cbramod:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
.work/env/neurobolt-replication/bin/python -u pilot/cbramod/predict_random.py
exec .work/env/neurobolt-replication/bin/python -u pilot/cbramod/score_random.py
