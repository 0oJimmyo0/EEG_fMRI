#!/bin/bash
#SBATCH --job-name=pbs1a_ver
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1a/logs/ver_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1a/logs/ver_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1

DIR="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbs1a"

python3 "$DIR/pbs1a_aggregate.py"
python3 "$DIR/pbs1a_standalone_verify.py" \
  --results-dir "$DIR" \
  --receipt-out "$DIR/CMJ_PBS1A_FINAL_VERIFICATION_RECEIPT.json"
