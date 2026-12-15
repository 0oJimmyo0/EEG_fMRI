#!/bin/bash
#SBATCH --job-name=s2d-isruc-classical
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.log

set -euo pipefail
umask 077
PROJECT=${S2D_PROJECT:?set S2D_PROJECT to the private S2D worktree}
ROOT=${S2D_PRIVATE_ROOT:?set S2D_PRIVATE_ROOT to the private artifact root}
SPLIT=${ISRUC_SPLIT_MANIFEST:?set ISRUC_SPLIT_MANIFEST to the frozen split manifest}
DATA_ROOT=${ISRUC_DATA_ROOT:?set ISRUC_DATA_ROOT to the authorized cache root}
cd "$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON=${EEGFMRI_PYTHON:?set EEGFMRI_PYTHON to the verified project interpreter}

"$PYTHON" pilot/icml_privileged/s2/s2d_run_isruc_classical.py \
  --project "$PROJECT" --python "$PYTHON" \
  --split "$SPLIT" \
  --hash-manifest "$ROOT/runs/s2c/isruc/train-val-array-hashes.private.json" \
  --anomaly-report "$ROOT/runs/s2d/isruc/train-anomaly.private.json" \
  --config "$PROJECT/pilot/icml_privileged/s2/S2D_CONFIG_V1.json" \
  --classification-config "$PROJECT/pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json" \
  --data-root "$DATA_ROOT" \
  --output "$ROOT/runs/s2d/isruc/conventional-audited-v2" \
  --receipt "$ROOT/runs/s2d/audit/isruc-classical-audited-v2.private.json" \
  --test-log "$ROOT/runs/s2d/logs/isruc-preflight-classical-audited-v2.private.log" \
  --launcher "$PROJECT/pilot/icml_privileged/s2/s2d_isruc_classical.sbatch" \
  --s2c-budget-root "$ROOT/runs/s2c" --s2d-budget-root "$ROOT/runs/s2d"
