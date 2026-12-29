#!/bin/bash
#SBATCH --job-name=p5b0q-gpu-extract
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --output=.work/runs/p5b0-confirmatory/p5b0q/gpu_extract-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MNE_DONTWRITE_HOME=true
export TMPDIR="$PWD/.work/runs/p5b0-confirmatory/p5b0q/tmp"
mkdir -p "$TMPDIR"
chmod 700 "$TMPDIR"
if [[ -x .work/env/neurobolt-replication/bin/python ]]; then
    P5B0Q_PYTHON=".work/env/neurobolt-replication/bin/python"
else
    echo "verified interpreter missing from submission root" >&2
    exit 2
fi
if [[ -f pilot/transfer/p5/p5b0q_qualification.py ]]; then
    P5B0Q_TASK="pilot/transfer/p5/p5b0q_qualification.py"
elif [[ -f .work/t0-transfer/pilot/transfer/p5/p5b0q_qualification.py ]]; then
    P5B0Q_TASK=".work/t0-transfer/pilot/transfer/p5/p5b0q_qualification.py"
else
    echo "P5-B0-Q qualification module missing from submission root" >&2
    exit 2
fi
exec "$P5B0Q_PYTHON" -B -u "$P5B0Q_TASK" gpu_extract
