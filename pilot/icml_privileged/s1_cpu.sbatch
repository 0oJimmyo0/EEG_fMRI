#!/bin/bash
#SBATCH --job-name=icml-s1-rq1
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:35:00
#SBATCH --output=.work/logs/icml-s1-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
set -a
source .work/env/local.sh
set +a

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export PYTHONPATH="$PWD/.work/icml-s0r:$PWD/.work/icml-s0r/pilot/icml_privileged:$PWD/pilot/p0:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/pilot"
export XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp" MNE_DONTWRITE_HOME=true

mkdir -p .work/logs .work/audit .work/tmp .work/cache
PYTHON="$PWD/.work/env/neurobolt-replication/bin/python"

"$PYTHON" -m py_compile \
  .work/icml-s0r/pilot/icml_privileged/covariance.py \
  .work/icml-s0r/pilot/icml_privileged/s1_data.py \
  .work/icml-s0r/pilot/icml_privileged/extract_covariance.py \
  .work/icml-s0r/pilot/icml_privileged/run_s1.py \
  .work/icml-s0r/pilot/icml_privileged/verify_s1.py \
  .work/icml-s0r/pilot/icml_privileged/make_s1_receipt.py

TEST_LOG=.work/audit/s1-rq1-v1-tests.log
"$PYTHON" -m unittest \
  pilot.icml_privileged.test_covariance \
  pilot.icml_privileged.test_s1_data \
  pilot.icml_privileged.test_s1_preprocessing \
  pilot.icml_privileged.test_s1_receipt \
  pilot.icml_privileged.test_s1_eval \
  -v > "$TEST_LOG" 2>&1
cat "$TEST_LOG"

"$PYTHON" .work/icml-s0r/pilot/icml_privileged/make_s1_receipt.py --test-log "$TEST_LOG"
"$PYTHON" .work/icml-s0r/pilot/icml_privileged/extract_covariance.py smoke
"$PYTHON" .work/icml-s0r/pilot/icml_privileged/extract_covariance.py full
"$PYTHON" .work/icml-s0r/pilot/icml_privileged/run_s1.py
"$PYTHON" .work/icml-s0r/pilot/icml_privileged/verify_s1.py
