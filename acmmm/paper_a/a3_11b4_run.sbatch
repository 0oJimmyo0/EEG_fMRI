#!/bin/bash
#SBATCH --job-name=a3_11b4_scl
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4/slurm_b4_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4/slurm_b4_%j.err

set -euo pipefail
VENV=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/a3-11b0-py310
WORKTREE=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit

cd "$WORKTREE"
mkdir -p /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b4
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_extract.py --device cuda
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_extract.py --device cuda --replay
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_train.py --device cuda
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_train.py --device cuda --replay
"$VENV/bin/python" -u acmmm/paper_a/a3_11b4_verify.py
