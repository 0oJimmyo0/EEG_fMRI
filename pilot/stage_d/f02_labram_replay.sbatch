Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
#!/bin/bash
#SBATCH --job-name=f02-labram-replay
#SBATCH --account=neurogroup_acc
#SBATCH --partition=batch_gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=.work/logs/f02-labram-%j.log

set -euo pipefail
umask 077
DATA_ROOT="${SLURM_SUBMIT_DIR:?Submit from the authorized EEG-fMRI data root}"
SOURCE_ROOT="${EEGFMRI_SOURCE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$DATA_ROOT"
source .work/env/local.sh
export LABRAM_ROOT="$DATA_ROOT/LaBraM"
export LABRAM_CHECKPOINT="$LABRAM_ROOT/checkpoints/labram-base.pth"
export NEUROBOLT_DATA
export EEGFMRI_DATA_ROOT="$DATA_ROOT"
export EEGFMRI_SOURCE_ROOT="$SOURCE_ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MNE_DONTWRITE_HOME=true
export PYTHONPATH="$SOURCE_ROOT/pilot/stage_c:$SOURCE_ROOT/pilot/stage_d:$SOURCE_ROOT:$SOURCE_ROOT/pilot"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$DATA_ROOT/.work/cache" TMPDIR="$DATA_ROOT/.work/tmp"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$DATA_ROOT/.work/logs"
chmod 700 "$XDG_CACHE_HOME" "$TMPDIR" "$DATA_ROOT/.work/logs"

phase="${1:?Use smoke or all}"
case "$phase" in smoke|all) ;; *) echo "Unauthorized F0.2 phase" >&2; exit 2 ;; esac
exec "$EEGFMRI_PYTHON" -u "$SOURCE_ROOT/pilot/stage_d/f02_labram_replay.py" \
    --phase "$phase" --run-id official-replay-v1
