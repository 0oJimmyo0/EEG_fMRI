#!/bin/bash
#SBATCH --job-name=a3_11b0_ext
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b0/slurm_extract_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_11b0/slurm_extract_%j.err

set -euo pipefail
VENV=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/a3-11b0-py310
WORKTREE=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit

cd "$WORKTREE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$VENV/bin/python" -u acmmm/paper_a/a3_11b0_extract.py --device cuda
"$VENV/bin/python" -u acmmm/paper_a/a3_11b0_extract.py --device cuda --replay --out-suffix _replay
"$VENV/bin/python" -u acmmm/paper_a/a3_11b0_verify.py
