#!/bin/bash
#SBATCH --job-name=a5_2c_r
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a5_2c_r/slurm_a5_2c_r_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a5_2c_r/slurm_a5_2c_r_%j.err

set -euo pipefail
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
WT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
"$ACMMM_DATA/envs/a3-11b0-py310/bin/python" -u "$WT/acmmm/paper_a/a5_2c_r_audit.py"
"$ACMMM_DATA/envs/a3-11b0-py310/bin/python" -u "$WT/acmmm/paper_a/a5_2c_r_verify.py"
