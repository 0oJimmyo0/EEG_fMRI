#!/bin/bash
#SBATCH --job-name=pbs2d0r3v_gpu
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --array=0-1
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2d0r3v/logs/gpu_%A_%a.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2d0r3v/logs/gpu_%A_%a.err

set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

python3 /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbs2d0r3v/pbs2d0r3v_run.py \
  --shard "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 2
