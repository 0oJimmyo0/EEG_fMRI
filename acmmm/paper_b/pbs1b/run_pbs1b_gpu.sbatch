#!/bin/bash
#SBATCH --job-name=pbs1b_gpu
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1b/logs/gpu_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1b/logs/gpu_%j.err

set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

DIR=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbs1b

echo "=== PB-S1B Task 1: S1A Verification Repair ==="
python3 "${DIR}/pbs1b_s1a_audit.py"

echo "=== PB-S1B Tasks 2-4: Interventions, Transitions, Mixtures & EMA ==="
python3 "${DIR}/pbs1b_eval.py"
