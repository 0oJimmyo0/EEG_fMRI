#!/bin/bash
#SBATCH --job-name=a8_1a_all
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a8_1a/slurm_a8_1a_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a8_1a/slurm_a8_1a_%j.err

set -euo pipefail
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
WT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
cd "$WT"

echo "=== A8-1A A7-2 RECONCILIATION ==="
python3 -u "$WT/acmmm/paper_a/a8_1a_a7_2_reconcile.py"

echo "=== A8-1A ADAPTER UNIT TESTS ==="
python3 -u -m unittest acmmm/paper_a/test_a8_1a_vlm_adapter.py -v

echo "=== A8-1A INDEPENDENT VERIFY ==="
python3 -u "$WT/acmmm/paper_a/a8_1a_verify.py"
