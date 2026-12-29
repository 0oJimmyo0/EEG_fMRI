#!/bin/bash
#SBATCH --job-name=r2_verify
#SBATCH --partition=production
#SBATCH --account=neurogroup
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-5
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/r2_verify_%a.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/r2_verify_%a.err

MODES=(none timestamps targets weights metrics ema)
M="${MODES[$SLURM_ARRAY_TASK_ID]}"
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
echo "START mode=$M"
if [ "$M" = "none" ]; then
  python3 -u acmmm/paper_b/pbb3br2/pbb3br2_standalone_verify.py --corrupt none
  RC=$?
  echo "END mode=none exit=$RC"
  exit $RC
else
  set +e
  python3 -u acmmm/paper_b/pbb3br2/pbb3br2_standalone_verify.py --corrupt "$M"
  RC=$?
  set -e
  echo "END mode=$M exit=$RC"
  if [ "$RC" -eq 0 ]; then
    echo "ERROR: corruption mode=$M unexpectedly passed!" >&2
    exit 2
  fi
  echo "OK: corruption mode=$M rejected with exit=$RC"
fi
