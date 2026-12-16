#!/bin/bash
#SBATCH --job-name=d1-U1
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
ROOT="$(cd "${SLURM_SUBMIT_DIR:?}" && pwd)"
if [ ! -d "$ROOT/.work/t0-transfer" ]; then
  ROOT="$(cd "$ROOT/../.." && pwd)"
fi
WT="$ROOT/.work/t0-transfer"
cd "$ROOT"
source "$ROOT/.work/env/local.sh"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/d1-matplotlib
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
exec "$ROOT/.work/env/neurobolt-replication/bin/python" -u "$WT/pilot/transfer/d1/run_u1.py" \
  --stage all --seeds 12345,23456 --device cuda --verify-hashes
