#!/bin/bash
#SBATCH --job-name=s2d-isruc-fit
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.log

set -euo pipefail
umask 077
PROJECT=${S2D_PROJECT:?set S2D_PROJECT to the private S2D worktree}
ROOT=${S2D_PRIVATE_ROOT:?set S2D_PRIVATE_ROOT to the private artifact root}
SPLIT=${ISRUC_SPLIT_MANIFEST:?set ISRUC_SPLIT_MANIFEST to the frozen split manifest}
cd "$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON=${EEGFMRI_PYTHON:?set EEGFMRI_PYTHON to the verified project interpreter}

"$PYTHON" pilot/icml_privileged/s2/s2d_run_isruc_fit.py \
  --project "$PROJECT" --python "$PYTHON" \
  --model-manifest "$ROOT/runs/s2d/isruc/cbramod/corrected-v3.result.private.json" \
  --model-receipt "$ROOT/runs/s2d/audit/isruc-feature-extraction-corrected-v3.private.json" \
  --classical-manifest "$ROOT/runs/s2d/isruc/conventional-audited-v2/conventional-features.private.json" \
  --split "$SPLIT" \
  --config "$PROJECT/pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json" \
  --output-root "$ROOT/runs/s2d/isruc/results-audited-v5" \
  --receipt "$ROOT/runs/s2d/audit/isruc-fit-audited-v5.private.json" \
  --test-log "$ROOT/runs/s2d/logs/isruc-fit-preflight-audited-v5.private.log" \
  --launcher "$PROJECT/pilot/icml_privileged/s2/s2d_isruc_fit.sbatch"
