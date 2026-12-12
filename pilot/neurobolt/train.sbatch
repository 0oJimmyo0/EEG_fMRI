#!/bin/bash
#SBATCH --job-name=neurobolt-fold
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export LABRAM_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/NeuroBOLT:$PWD/pilot:$PWD/pilot/neurobolt:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
run=.work/runs/neurobolt-replication
mode="${1:?target mode}"
fold="${2:?fold index or refit}"
case "$mode" in native) target=();; release) test -f "$run/native-complete.json"; target=(--release_direct);; *) exit 2;; esac
case "$fold" in 0|1|2|3) sheet="$run/fold-$fold.xlsx"; refit=();; refit) sheet="$run/refit.xlsx"; refit=(--refit_epoch "$(cat "$run/$mode-selected-epoch.txt")");; *) exit 2;; esac
test -f "$run/scan-verification.json"
test -f "$run/preflight-passed"
output="$run/$mode-$fold"
test ! -e "$output"
mkdir "$output"
# Slurm exports SLURM_PROCID; the original code otherwise initializes distributed mode.
exec env -u SLURM_PROCID .work/env/neurobolt-replication/bin/python -u .work/working/NeuroBOLT/main.py \
  --guard_manifest "$run/calibration-manifest.json" --train_test_mode full_test --dataset VU \
  --dataset_root "$run/calibration-view" --split_index_sheet "$sheet" --labels_roi Thalamus \
  --finetune "$LABRAM_CHECKPOINT" --epochs 30 --batch_size 64 --opt adamw --opt_betas 0.9 0.99 \
  --lr 0.0003 --min_lr 0.000001 --warmup_epochs 5 --weight_decay 0.05 --layer_decay 0.65 \
  --drop_path 0.1 --output_dir "$output/" --log_dir "$output/log" --num_workers 4 --save_ckpt \
  "${target[@]}" "${refit[@]}"
