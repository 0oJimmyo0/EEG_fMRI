#!/bin/bash
#SBATCH --job-name=a7_1a
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a7_1a/slurm_a7_1a_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a7_1a/slurm_a7_1a_%j.err

set -euo pipefail
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
WT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
"$ACMMM_DATA/envs/a3-11b0-py310/bin/python" -u "$WT/acmmm/paper_a/a7_1a_build.py"
"$ACMMM_DATA/envs/a3-11b0-py310/bin/python" -u "$WT/acmmm/paper_a/a7_1a_validate.py"
"$ACMMM_DATA/envs/a3-11b0-py310/bin/python" -u "$WT/acmmm/paper_a/a7_1a_verify.py"
