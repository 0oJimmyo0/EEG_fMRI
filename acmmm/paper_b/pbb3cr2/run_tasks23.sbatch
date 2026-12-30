#!/bin/bash
#SBATCH --job-name=b3cr2_t23
#SBATCH --partition=production
#SBATCH --account=neurogroup
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/t23_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/t23_%j.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
python3 -u acmmm/paper_b/pbb3cr2/pbb3cr2_tasks23_cpu.py
