#!/bin/bash
#SBATCH --job-name=labram-cache-parity
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=.work/audit/labram-parity-cuda-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the audited EEG-fMRI worktree}"
source "${EEGFMRI_PROFILE:?Pass the private environment profile path}"
source "${EEGFMRI_RUN_PROFILE:?Pass the private run profile path}"
: "${EEGFMRI_PRIVATE_ROOT:?Pass the private data/artifact root}"

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MNE_DONTWRITE_HOME=true
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" .work/audit
chmod 700 "$XDG_CACHE_HOME" "$TMPDIR" .work/audit

output="${EEGFMRI_PARITY_OUTPUT:-$PWD/.work/audit/labram-parity-cuda-f0-1-native-extractor.json}"
case "$output" in "$PWD/.work/audit/"*) ;; *) echo "Diagnostic output must stay under private .work/audit" >&2; exit 2 ;; esac
test ! -e "$output" || { echo "Refusing to overwrite an existing diagnostic artifact" >&2; exit 2; }
exec "$EEGFMRI_PYTHON" -u pilot/audit/labram_parity.py \
    --data-root "$NEUROBOLT_DATA" \
    --checkpoint "$LABRAM_CHECKPOINT" \
    --official-root "$PWD/.work/upstream/LaBraM" \
    --historical-root "$LABRAM_ROOT" \
    --calibration-manifest "$EEGFMRI_PRIVATE_ROOT/runs/neurobolt-replication/calibration-manifest.json" \
    --split "$EEGFMRI_PRIVATE_ROOT/runs/neurobolt-round2/split.json" \
    --context-dir "$EEGFMRI_PRIVATE_ROOT/runs/neurobolt-round2/context" \
    --release-manifest "$EEGFMRI_PRIVATE_ROOT/data/neurobolt-release.json" \
    --output "$output" --cuda-autocast-fp16 --window-count 16 --project-context-extractor
