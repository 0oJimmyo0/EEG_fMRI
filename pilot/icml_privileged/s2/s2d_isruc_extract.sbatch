#!/bin/bash
#SBATCH --job-name=s2d-isruc-features
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:2
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.log

set -euo pipefail
umask 077
PROJECT=${S2D_PROJECT:?set S2D_PROJECT to the private S2D worktree}
ROOT=${S2D_PRIVATE_ROOT:?set S2D_PRIVATE_ROOT to the private artifact root}
SPLIT=${ISRUC_SPLIT_MANIFEST:?set ISRUC_SPLIT_MANIFEST to the frozen split manifest}
DATA_ROOT=${ISRUC_DATA_ROOT:?set ISRUC_DATA_ROOT to the authorized cache root}
HASH_MANIFEST=${S2C_ISRUC_HASH_MANIFEST:?set S2C_ISRUC_HASH_MANIFEST to the private S2C manifest}
cd "$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON=${EEGFMRI_PYTHON:?set EEGFMRI_PYTHON to the verified project interpreter}

"$PYTHON" pilot/icml_privileged/s2/s2d_run_isruc.py \
  --project "$PROJECT" --python "$PYTHON" \
  --repo "$ROOT/upstream/CBraMod" \
  --checkpoint "$ROOT/weights/cbramod/pretrained_weights.pth" \
  --data-root "$DATA_ROOT" \
  --split "$SPLIT" \
  --hash-manifest "$HASH_MANIFEST" \
  --config "$PROJECT/pilot/icml_privileged/s2/S2D_CONFIG_V1.json" \
  --anomaly-report "$ROOT/runs/s2d/isruc/train-anomaly.private.json" \
  --output-root "$ROOT/runs/s2d/isruc/cbramod/corrected-v3" \
  --result "$ROOT/runs/s2d/isruc/cbramod/corrected-v3.result.private.json" \
  --receipt "$ROOT/runs/s2d/audit/isruc-feature-extraction-corrected-v3.private.json" \
  --test-log "$ROOT/runs/s2d/logs/isruc-preflight-extraction-corrected-v3.private.log" \
  --launcher "$PROJECT/pilot/icml_privileged/s2/s2d_isruc_extract.sbatch" \
  --s2c-budget-root "$ROOT/runs/s2c" --s2d-budget-root "$ROOT/runs/s2d" \
  --scope train-validation --batch-size 16 --max-batches 8
