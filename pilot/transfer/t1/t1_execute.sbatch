#!/bin/bash
# T1-E only. Submission requires a GO readiness receipt and private authorization.
#SBATCH --job-name=t1-e-transfer
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=../runs/t1-transfer/t1e-%j.out
#SBATCH --error=../runs/t1-transfer/t1e-%j.err

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the isolated T1 worktree}"
export EEGFMRI_PYTHON="$(cd ../env/neurobolt-replication/bin && pwd)/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export T1_HIMALAYA_SOURCE="$(cd ../upstream/himalaya && pwd)"

extra_args=(--max-workers "${SLURM_CPUS_PER_TASK:-1}")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  extra_args+=(--folds "${SLURM_ARRAY_TASK_ID}")
fi
case "${T1_RESUME:-0}" in
  0) ;;
  1) extra_args+=(--resume) ;;
  *) echo "T1_RESUME must be 0 or 1" >&2; exit 2 ;;
esac

"$EEGFMRI_PYTHON" pilot/transfer/t1/execute_real.py \
  --authorization "$(cd ../.. && pwd)/.work/authorizations/t1-e.json" \
  --readiness pilot/transfer/TRANSFER_T1_READINESS_RECEIPT.json \
  --config pilot/transfer/TRANSFER_T1_CONFIG.json \
  --root "$(cd ../.. && pwd)" \
  --worktree "$(pwd)" \
  --output "$(cd ../.. && pwd)/.work/runs/t1-transfer/t1e-output" \
  "${extra_args[@]}"
