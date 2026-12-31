#!/bin/bash
#SBATCH --job-name=pbs1b_verify
#SBATCH --partition=production
#SBATCH --account=neurogroup_acc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1b/logs/verify_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1b/logs/verify_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1

python3 /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbs1b/pbs1b_standalone_verify.py
