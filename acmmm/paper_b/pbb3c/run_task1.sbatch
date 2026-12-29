#!/bin/bash
#SBATCH --job-name=b3c_t1
#SBATCH --partition=production
#SBATCH --account=neurogroup
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3c/task1_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3c/task1_%j.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
python3 -u acmmm/paper_b/pbb3c/pbb3c_task1_r2_fix.py
