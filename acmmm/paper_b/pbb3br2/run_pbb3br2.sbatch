#!/bin/bash
#SBATCH --job-name=pbb3br2
#SBATCH --partition=batch_gpu
#SBATCH --account=neurogroup_acc
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/slurm_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/slurm_%j.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
python3 -u acmmm/paper_b/pbb3br2/pbb3br2_run.py
