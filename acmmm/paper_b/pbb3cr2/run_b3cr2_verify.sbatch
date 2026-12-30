#!/bin/bash
#SBATCH --job-name=b3cr2_ver
#SBATCH --partition=production
#SBATCH --account=neurogroup
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-8
#SBATCH --output=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/ver_%a.out
#SBATCH --error=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2/ver_%a.err

set -euo pipefail
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion
MODES=(clean fold_membership norm_provenance timestamps targets dup_pairing overlap_pairing weights metrics)
M="${MODES[$SLURM_ARRAY_TASK_ID]}"
if [ "$M" = "clean" ]; then
  PRIV=/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2
  DST="$PRIV/corrupt_tmp/clean_stage"
  rm -rf "$DST" && mkdir -p "$DST/manifests" "$DST/checkpoints"
  cp acmmm/paper_b/pbb3cr2/CMJ_PBB3CR2_TASKS23_RESULTS.json acmmm/paper_b/pbb3cr2/CMJ_PBB3CR2_TASK4_RESULTS.json "$DST/"
  cp "$PRIV/manifests/task4_fold_manifest.json" "$PRIV/manifests/tasks23_data_and_pairings.npz" "$PRIV/manifests/task4_s42_preds.npz" "$DST/manifests/"
  cp "$PRIV/checkpoints/C_direct_paired_disp_correct_full_seed42.pt" "$PRIV/checkpoints/E_vis_phys_future_distill_correct_full_seed42.pt" "$PRIV/checkpoints/E_vis_phys_future_distill_random_wrong_full_seed42.pt" "$PRIV/checkpoints/E_vis_phys_future_distill_pose_wrong_full_seed42.pt" "$DST/checkpoints/"
  python3 -u acmmm/paper_b/pbb3cr2/pbb3cr2_standalone_verify.py --artifact-dir "$DST" --write-receipt acmmm/paper_b/pbb3cr2/CMJ_PBB3CR2_FINAL_VERIFICATION_RECEIPT.json
  rm -rf "$DST"
else
  python3 -u acmmm/paper_b/pbb3cr2/pbb3cr2_run_corruptions.py --mode "$M"
fi
