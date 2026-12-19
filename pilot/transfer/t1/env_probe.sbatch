#!/bin/bash
#SBATCH --job-name=t1r-env-probe
#SBATCH --account=neurogroup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=../runs/t1-transfer/env-probe-%j.out
#SBATCH --error=../runs/t1-transfer/env-probe-%j.err

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the isolated T1 worktree}"
export EEGFMRI_PYTHON="$(cd ../env/neurobolt-replication/bin && pwd)/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export T1_HIMALAYA_SOURCE="$(realpath ../upstream/himalaya)"

"$EEGFMRI_PYTHON" - <<'PY'
import importlib, os, platform, sys
from pathlib import Path

prefix = Path(sys.prefix).resolve()
configured_python = Path(os.environ["EEGFMRI_PYTHON"]).absolute()
print("probe=ACCRE_batch_shell", flush=True)
print("python_version=" + platform.python_version(), flush=True)
print("python_inside_project_environment=" + str(configured_python.is_relative_to(prefix)
                                                  and prefix.name == "neurobolt-replication"), flush=True)
print("python_user_site_enabled=" + str(__import__("site").ENABLE_USER_SITE), flush=True)
print("cuda_visible_empty=" + str(os.environ.get("CUDA_VISIBLE_DEVICES") == ""), flush=True)
for name, expected in (("numpy", "2.4.2"), ("scipy", "1.17.0"), ("sklearn", "1.8.0"),
                       ("threadpoolctl", "3.6.0")):
    module = importlib.import_module(name)
    origin = Path(module.__file__).resolve()
    print(f"{name}_version={module.__version__};inside_env={origin.is_relative_to(prefix)};origin={origin}", flush=True)
    if module.__version__ != expected:
        raise RuntimeError(f"unexpected {name} version")
from threadpoolctl import threadpool_info
print("threadpool_backends=" + __import__("json").dumps(threadpool_info(), sort_keys=True), flush=True)
source = Path(os.environ["T1_HIMALAYA_SOURCE"]).resolve()
import subprocess
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
if revision != "8d7a5218081c611ca56687f5d9e466845005744e" or dirty:
    raise RuntimeError("Himalaya checkout is not pinned and clean")
sys.path.insert(0, str(source))
import himalaya
print("himalaya_version=" + himalaya.__version__, flush=True)
print("himalaya_origin_inside_pinned_source=" + str(Path(himalaya.__file__).resolve().is_relative_to(source)), flush=True)
print("module_initialization_probe_completed=true", flush=True)
PY
