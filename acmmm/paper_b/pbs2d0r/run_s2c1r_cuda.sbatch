#!/bin/bash
#SBATCH --job-name=s2c1r_cuda
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2d0r/logs/s2c1r_cuda_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2d0r/logs/s2c1r_cuda_%j.err

set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

python3 /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbs2d0r/s2c1r_cuda_parity_check.py
