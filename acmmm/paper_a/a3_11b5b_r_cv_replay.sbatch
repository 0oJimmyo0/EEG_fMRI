#!/bin/bash
#SBATCH --job-name=a3_11b5b_r_cv
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b5b_r/slurm_cv_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b5b_r/slurm_cv_%j.err

set -euo pipefail
PY=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/a3-11b0-py310/bin/python
WT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data

cd "$WT"
"$PY" -u acmmm/paper_a/a3_11b5b_r_cv_replay.py
