#!/bin/bash
#SBATCH --job-name=pbb5a_ver
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a/pbb5a_ver_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a/pbb5a_ver_%j.err

set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

DIR="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb5a"
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a"

python3 "$DIR/pbb5a_standalone_verify.py" \
  --artifact-dir "$PRIV" \
  --receipt-out "$DIR/CMJ_PBB5A_FINAL_VERIFICATION_RECEIPT.json"

python3 "$DIR/pbb5a_run_corruptions.py"
