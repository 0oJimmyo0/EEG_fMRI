#!/bin/bash
#SBATCH --job-name=pbb4a_ver
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/pbb4a_ver_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/pbb4a_ver_%j.err

set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

DIR="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb4a"
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a"

python3 "$DIR/pbb4a_standalone_verify.py" \
  --artifact-dir "$PRIV" \
  --receipt-out "$DIR/CMJ_PBB4A_FINAL_VERIFICATION_RECEIPT.json"

python3 "$DIR/pbb4a_run_corruptions.py"
