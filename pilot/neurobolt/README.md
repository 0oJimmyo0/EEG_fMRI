# NeuroBOLT bridge execution

The preserved upstream checkout is `.work/upstream/NeuroBOLT`, revision `b51b966516a9b0c0a87e6ee6a7b997101a443394`. The separate `.work/working/NeuroBOLT` copy has [upstream.patch](upstream.patch) applied. Apply the patch to a fresh copy with `git -C .work/working/NeuroBOLT apply ../../../pilot/neurobolt/upstream.patch`; do not apply it twice. The patch requires this directory and `pilot` on `PYTHONPATH`. Upstream GPL-3.0 licensing remains applicable.

The executable environment is `.work/env/neurobolt-replication`, with additional local dependencies in `.work/env/neurobolt-extras`; [environment-freeze.txt](environment-freeze.txt) records the realized cluster package versions. This is a snapshot, not a platform-independent lockfile: Compute Canada builds and the Python interpreter must be supplied by the cluster. The upstream authors specified older Python, PyTorch and MNE versions. Do not point the environment at a shared LaBraM `site-packages` or install into that shared environment. The local `.work/env/local.sh` supplies read-only source-data and generic-checkpoint paths.

From the project root, after provisioning the private environment and local path variables:

```bash
source .work/env/local.sh
export NEUROBOLT_DATA LABRAM_CHECKPOINT LABRAM_ROOT PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/.work/working/NeuroBOLT:$PWD/pilot:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot/icme:$PWD/pilot/neurobolt:$PWD/.work/env/neurobolt-extras"
.work/env/neurobolt-replication/bin/python -m unittest discover -s pilot/neurobolt -v
.work/env/neurobolt-replication/bin/python pilot/neurobolt/prepare.py
sbatch -p batch -o .work/runs/neurobolt-replication/logs/verify-%j.log pilot/neurobolt/verify.sbatch
sbatch -A neurogroup_acc -p batch_gpu -o .work/runs/neurobolt-replication/logs/preflight-%j.log pilot/neurobolt/preflight.sbatch
sbatch -A neurogroup_acc -p batch_gpu -o .work/runs/neurobolt-replication/logs/train-native-0-%j.log pilot/neurobolt/train.sbatch native 0
```

Wait for each safety gate before proceeding. `train.sbatch` has the complete explicit paper-recipe arguments and takes `native` or `release` plus fold `0`–`3` or `refit`. After all four 30-epoch folds, `select.sbatch` selects the epoch by mean calibration participant MSE; the separate refit runs the unchanged 30-epoch schedule through that epoch. `evaluate.sbatch` scores the refit and matched controls. Release-direct training is blocked until the native arm produces its completed aggregate. Each GPU job requests one A6000. The submitted job time limits, including all preflight and failed allocations, enforce the two-hour aggregate cap for this batch; reassess accounting before any retry.

The guarded loader refuses test scan rows and cached tensor pickles and validates the first historical calibration draw before loading files. The development evaluation is a separate script and runs only after calibration selection and refitting. The raw data, scan manifests, per-scan data, checkpoints and logs stay under ignored `.work`; do not include them in commits.
