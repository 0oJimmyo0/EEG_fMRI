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
#SBATCH --job-name=eegfmri-stage-d
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source .work/env/local.sh
export EEGFMRI_PYTHON LABRAM_ROOT LABRAM_CHECKPOINT NEUROBOLT_DATA
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp" MNE_DONTWRITE_HOME=true
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
task="${1:?}"
shift
case "$task" in tokens|pool|spectral|residual|test_stage_d|report) ;; *) exit 2 ;; esac
exec "$EEGFMRI_PYTHON" -u "pilot/stage_d/$task.py" "$@"
