#!/bin/bash
#SBATCH --job-name=a4_1d_s
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
SEED="${1:?missing seed}"
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
PY="$ACMMM_DATA/envs/a3-11b0-py310/bin/python"
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
$PY -u acmmm/paper_a/a4_1d_train_and_eval.py --seed "$SEED"
$PY -u acmmm/paper_a/a4_1d_verify_shard.py --seed "$SEED" --cleanup-intermediates
