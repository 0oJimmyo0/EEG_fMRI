#!/bin/bash
#SBATCH --job-name=neurobolt-select
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/env/neurobolt-extras"
mode="${1:?mode}"
.work/env/neurobolt-replication/bin/python pilot/neurobolt/select_scaling.py "$mode"
.work/env/neurobolt-replication/bin/python pilot/neurobolt/plot_scaling.py "$mode"
