#!/bin/bash
#SBATCH --job-name=a5_0b
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a5_0b/slurm_a5_0b_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a5_0b/slurm_a5_0b_%j.err
set -euo pipefail
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
PY="$ACMMM_DATA/envs/a3-11b0-py310/bin/python"
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
$PY -u acmmm/paper_a/a5_0b_audit.py
$PY -u acmmm/paper_a/a5_0b_verify.py
