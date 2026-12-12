#!/bin/bash
#SBATCH --job-name=unebolt-select
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec .work/env/neurobolt-replication/bin/python -u pilot/unebolt/select_epoch.py "${1:-native}"
