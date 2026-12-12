#!/bin/bash
#SBATCH --job-name=unebolt-refit
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export LABRAM_CHECKPOINT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.work/working/UnEBOLT:$PWD/pilot:$PWD/pilot/neurobolt:$PWD/pilot/unebolt:$PWD/.work/env/unebolt-yaml:$PWD/.work/env/neurobolt-extras"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
root=.work/runs/unebolt-pilot
mode="${1:-native}"
case "$mode" in native) ;; release) [ -f "$root/native-complete.json" ] ;; *) exit 2 ;; esac
epoch="$(cat "$root/$mode-selected-epoch.txt")"
out="$root/$mode-refit"
[ ! -e "$out" ] || { echo 'Output exists; refusing to overwrite'; exit 1; }
exec .work/env/neurobolt-replication/bin/python -u .work/working/UnEBOLT/main.py \
 --guard_manifest "$root/manifest.json" --split_file "$root/refit.yaml" \
 --dataset_root "$root/calibration-view" --pretrained_weights "$LABRAM_CHECKPOINT" \
 --output_dir "$out/" --log_dir "$out/tensorboard" --target_mode "$mode" --refit_epoch "$epoch" \
 --batch_size 64 --epochs 20 --opt adamw --lr 0.0003 --min_lr 0.000001 \
 --warmup_epochs 5 --weight_decay 0.05 --layer_decay 0.65 \
 --loss_mse_weight 0.8 --loss_temporal_weight 0.1 --loss_roi_weight 0.1 \
 --nb_roi 64 --difumo_dim 64 --labels_roi full64 --seed 12345 --num_workers 4 --no_auto_resume
