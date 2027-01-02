#!/bin/bash
#SBATCH --job-name=a7_2_all
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a7_2/slurm_a7_2_%j.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a7_2/slurm_a7_2_%j.err

set -euo pipefail
export ACMMM_DATA=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data
WT=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit
PY=python3

echo "=== A7-2 ANALYZE ==="
"$PY" -u "$WT/acmmm/paper_a/a7_2_analyze.py"

echo "=== A7-2 ANNOTATION PACKAGE ==="
"$PY" -u "$WT/acmmm/paper_a/a7_2_annotation_pkg.py"

echo "=== A7-2 CLI UNIT TESTS ==="
cd "$WT"
"$PY" -u -m unittest acmmm/paper_a/test_a7_benchmark_cli.py -v

echo "=== A7-2 CLI EXACT A7-1B PARITY ==="
"$PY" -u "$WT/acmmm/paper_a/a7_benchmark_cli.py" score \
  --manifest "$ACMMM_DATA/paper_a-a7_1a/a7_1a_manifests_and_schedules_private.json" \
  --predictions "$ACMMM_DATA/paper_a-a7_2/a7_1b_predictions_index_private.json" \
  --family FAMILY_A_B60P4 --update 80 --cohort INIT_FAIL --wording orig_full \
  --output "$WT/acmmm/paper_a/receipts/A7_2_CLI_PARITY_FA_U80.json"

echo "=== A7-2 INDEPENDENT VERIFY ==="
"$PY" -u "$WT/acmmm/paper_a/a7_2_verify.py"
