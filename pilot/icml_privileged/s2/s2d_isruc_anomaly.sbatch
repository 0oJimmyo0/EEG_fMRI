#!/bin/bash
#SBATCH --job-name=s2d-isruc-anomaly
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:50:00
#SBATCH --output=%x-%j.log

set -euo pipefail
umask 077
PROJECT=${S2D_PROJECT:?set S2D_PROJECT to the private S2D worktree}
ROOT=${S2D_PRIVATE_ROOT:?set S2D_PRIVATE_ROOT to the private artifact root}
SPLIT=${ISRUC_SPLIT_MANIFEST:?set ISRUC_SPLIT_MANIFEST to the frozen split manifest}
DATA_ROOT=${ISRUC_DATA_ROOT:?set ISRUC_DATA_ROOT to the authorized cache root}
HASH_MANIFEST=${S2C_ISRUC_HASH_MANIFEST:?set S2C_ISRUC_HASH_MANIFEST to the private S2C manifest}
cd "$PROJECT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
PYTHON=${EEGFMRI_PYTHON:?set EEGFMRI_PYTHON to the verified project interpreter}

"$PYTHON" pilot/icml_privileged/s2/s2d_isruc_anomaly.py \
  --split "$SPLIT" \
  --hash-manifest "$HASH_MANIFEST" \
  --data-root "$DATA_ROOT" \
  --private-output "$ROOT/runs/s2d/isruc/train-anomaly.private.json"
