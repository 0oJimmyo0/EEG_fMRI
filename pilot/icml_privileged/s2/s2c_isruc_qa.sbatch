#!/bin/bash
#SBATCH --job-name=s2c-isruc-qa
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/s2c/logs/isruc-cache-qa-%j.log

set -euo pipefail
umask 077
PROJECT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/icml-s0r
cd "$PROJECT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PROJECT"
export PYTHONDONTWRITEBYTECODE=1

PYTHON=/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/lib/python-exec/python3.11/python
"$PYTHON" pilot/icml_privileged/s2/audit_isruc_cache.py \
  --split /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/EEGxPlore/experiments/icassp2027/manifests/isruc/split_manifest.json \
  --data-root /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/data/ISRUC \
  --private-output /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/s2c/isruc/train-val-array-hashes.private.json \
  --public-output /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/s2c/isruc/cache-qa-summary.private.json \
  --workers 8
