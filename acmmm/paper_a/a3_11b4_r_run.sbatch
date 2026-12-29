#!/bin/bash
#SBATCH --job-name=a3_11b4_r
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4_r/slurm_b4r_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4_r/slurm_b4r_%j.err

set -euo pipefail
VENV=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/a3-11b0-py310
WORKTREE=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit

cd "$WORKTREE"
mkdir -p /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4_r
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_r_run.py --device cuda
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_r_run.py --device cuda --replay
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_r_verify.py
