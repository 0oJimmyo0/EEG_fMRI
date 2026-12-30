#!/bin/bash
#SBATCH --job-name=b3cr1_gpu
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr1/gpu_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr1/gpu_%j.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
python3 -u acmmm/paper_b/pbb3cr1/pbb3cr1_gpu_task3.py
