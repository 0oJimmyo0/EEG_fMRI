# P0 run record

P0 is complete. This file records the public workflow; raw release data, private scan allowlists, local caches, logs, and predictions stay under `.work/` and are intentionally not committed.

## Ordered execution

1. `config.json` fixes the 12-training / 5-development participant roles, release-direct target, upstream EEG windows, model registry, grouped folds, alpha grid, metrics, and A6000 cap.
2. `prepare.py` checks publisher SHA-256 values and writes a private allowlist/cache/code manifest before signal decoding. `dataset_qa.py` inspects all authorized scans. The resulting public report is `../DATASET_QA_REPORT.md`.
3. `test_guard.py`, `test_dataset_qa.py`, and `test_metrics.py` test authorization and numerical behavior. `replay_history.py` independently replays the prior four-participant predictions.
4. `verify_reuse.py` checks the spectral, LaBraM, and historical CBraMod caches. `extract_cbramod_missing.sbatch` extracts only the 11 missing **training** scans for the two CBraMod encoders on one A6000. The private code seal is checked before any scan load; `verify_cbramod_missing.py` validates the resulting feature hashes, source hashes, frames, trigger indices and dimensions.
5. `test_readout.py` and `test_independent_metrics.py` cover the readout math and independent scorer. `run_baselines.py` verifies its private code seal, performs the four grouped folds on CPU, freezes each alpha from calibration-only participant-macro MSE, refits on all 12 training participants, and only then loads development targets for scoring.
6. `verify_results.py` independently recomputes all complete-scan metrics from the private saved predictions and writes pseudonymous participant-level aggregates to `results/primary-cohort.json`.

## Reproduction commands

Run from the repository root on the authorized ACCRE host, with the private NeuroBOLT data path and pinned environment already configured:

```bash
source .work/env/local.sh
source .work/runs/icme-pilot-v1/local.sh
export CBRAMOD_ROOT="$PWD/.work/working/CBraMod"
export PYTHONPATH="$PWD/pilot/p0:$PWD/pilot/cbramod:$PWD/pilot/icme:$PWD/pilot/stage_c:$PWD/pilot/stage_d:$PWD/pilot:$CBRAMOD_ROOT:$PWD/.work/env/neurobolt-extras"
.work/env/neurobolt-replication/bin/python -m unittest discover -s pilot/p0 -p 'test_*.py'
.work/env/neurobolt-replication/bin/python pilot/p0/replay_history.py
.work/env/neurobolt-replication/bin/python pilot/p0/verify_reuse.py
sbatch -A neurogroup_acc -p batch_gpu pilot/p0/extract_cbramod_missing.sbatch
.work/env/neurobolt-replication/bin/python pilot/p0/verify_cbramod_missing.py
CUDA_VISIBLE_DEVICES='' .work/env/neurobolt-replication/bin/python pilot/p0/run_baselines.py
.work/env/neurobolt-replication/bin/python pilot/p0/verify_results.py
```

`prepare.py` is a one-time manifest creator and refuses to overwrite an existing P0 namespace. It is deliberately not run by the baseline script. A fresh reproduction must use a new private namespace and regenerate seals after verifying its source data and code.

## Artifacts

- `../DATASET_QA_REPORT.md`: scan and preprocessing QA.
- `../PRIMARY_COHORT_BASELINE_REPORT.md`: protocol, results, deviations and decision recommendation.
- `results/config.json` is represented by the versioned `config.json`; aggregate scores and grouped validation curves are in `results/primary-cohort.json`; historical replay is in `results/historical-replay.json`.
- `REPAIR_LEDGER.md` records observed failures, causes, patches and tests.
- Private manifests, code seals, participant IDs, logs, feature arrays and predictions remain under `.work/runs/primary-cohort-p0/`.
