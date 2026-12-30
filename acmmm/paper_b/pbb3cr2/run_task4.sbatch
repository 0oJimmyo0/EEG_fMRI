#!/bin/bash
#SBATCH --job-name=b3cr2_t4
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/t4_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/t4_%j.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
python3 -u acmmm/paper_b/pbb3cr2/pbb3cr2_task4_gpu.py
