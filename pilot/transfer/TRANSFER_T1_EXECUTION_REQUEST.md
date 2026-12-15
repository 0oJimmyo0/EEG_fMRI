# T1 — Real-data execution request (pending; not submitted)

## Decision requested

Review the frozen protocol and decide whether to authorize a separate real-data T1 run. This document is a request only. **No real-data authorization or job submission is implied.** Current recommendation: **NO-GO today** because the synthetic-only runner does not yet have a verified, sealed training-cache loader or real-prediction archive/replay path, and the ACCRE Lmod startup warning remains unresolved.

The scientific scope is limited to post-acquisition transformations of stored release-direct NeuroBOLT BOLD targets; there is no architectural change or novelty claim. The experiment must use only the 12 training participants / 15 scans and preserve the five exposed development participants as nonselection data and five locked participants as inaccessible.

## Proposed resource envelope (estimate/request, not measured)

| Resource | Proposed cap | Basis and uncertainty |
|---|---:|---|
| GPU | 0 hours | Existing verified features are reused; no checkpoint load or feature extraction |
| CPU allocation | 4 cores, at most 8 aggregate CPU-hours | T0 estimated 2–8 CPU-hours. T1 includes more model/operator/readout candidates; the real-dimension grid has not been benchmarked. Stop at the cap. |
| Wall time | One job up to 2 hours, or sequential resume-safe fold jobs totaling no more than 8 allocated CPU-hours | Four cores × two hours = 8 CPU-hours. No automatic extension. |
| Memory | Request 32 GiB | Conservative request based on multi-block ridge/fold arrays; not measured on real data |
| Additional storage | Hard cap 2 GiB | Existing feature caches are read-only. Reserve space for private fold predictions, verification output, logs and manifests; stream/compress fold outputs and fail before exceeding the cap. T0's 0.1–0.6 GiB estimate predates the full pathway matrix and is not adopted as the cap. |
| Output namespace | `.work/runs/t1-transfer/` | Private local artifacts only; no participant-level arrays, predictions, cache paths or private logs in GitHub |

These caps remain estimates pending a small, authorized real-cache throughput profile. If a profile predicts the grid cannot complete within limits, stop and return for review; do not shrink the sealed grid or alter the protocol silently.

## Planned computational workload

The real candidate configuration is F1–F8 across four Q conditions, four outer participant folds, nine inner participant-held-out splits per fold, and 11 normalized alpha values. Himalaya block-combination arms additionally use 64 deterministic gamma candidates. Approximate inner candidate scoring counts are:

- Five single-block families × 4 Q × 9 inner splits × 11 alpha × 4 outer folds = 7,920 ordinary Ridge candidate fits.
- Three banded families × 4 Q × 9 inner splits × 11 alpha × 4 outer folds = 4,752 official Himalaya candidate-solver calls, each evaluating 64 gamma candidates.
- Additional training-mean, native-fit-then-filter, fixed-native-hyperparameter, OOF prediction, and timing-control predictions.

This count is not a runtime measurement. The synthetic full-matrix suite used tiny feature dimensions and only two alphas plus three/four gamma candidates; its 177.5-second elapsed runtime cannot be extrapolated to the real grid.

## Preconditions before any submission

1. Add and independently audit a read-only loader that checks the training-only scan allowlist before opening any file; it must reject dev/test roles before data decoding.
2. Create a fresh private cache manifest with file SHA-256, participant-role token, scan identity, feature family/model identity, frame order, ROI order, 567×64 target shape, and preprocessing/source revision. Verify all 15 scans and all F1–F8 components against the existing registry. Do not regenerate features.
3. Seal the exact private participant-to-fold manifest from the P0 role manifest before reads. Do not expose participant IDs in committed files.
4. Implement streaming/compressed OOF prediction artifacts, output-cap enforcement, resume-safe fold state and a separate independent verifier. A fold may be marked complete only after metric replay; preserve failed artifacts and never overwrite.
5. Resolve or formally disposition the observed ACCRE `StdEnvACCRE/2023.lua` `check_vm` module initialization warning; confirm package and module origins in the actual batch shell.
6. Produce a fresh audit receipt binding code, configuration, dependencies, Himalaya source revision, dataset/cache manifests, exact command and output namespace.
7. Re-run the affected full synthetic suite after each implementation change and complete the real-data preflight on allowed training-role metadata only.

## Command and scheduler proposal

The current CLI intentionally accepts `--mode synthetic` only. It rejects `--mode real`, and **there is no runnable real-data command today**. Do not submit the illustrative envelope below until all seven preconditions pass and a separate authorization is recorded.

Based on the existing CPU-only `pilot/evaluate.sbatch` account/partition pattern, the proposed Slurm envelope is:

```bash
sbatch --account=neurogroup --partition=batch \
  --cpus-per-task=4 --mem=32G --time=02:00:00 \
  pilot/transfer/t1/real_data.sbatch
```

`pilot/transfer/t1/real_data.sbatch` does not exist yet. This is a resource-envelope example, not an executable submission command. A future reviewed script must source the project-local environment and private run configuration, set `CUDA_VISIBLE_DEVICES=''`, bind the fresh audit receipt, and launch the audited loader/runner with the sealed config and `.work/runs/t1-transfer/` output path. The only currently executable command is the synthetic verification command in `TRANSFER_T1_VERIFICATION_REPORT.md`.

## Stop rules and requested human decisions

- No expansion to development or locked-test participants.
- No checkpoint load, GPU allocation, feature regeneration, alternate filter/alpha/gamma grid, new target normalization, or architecture change.
- Stop on missing/mismatched cache provenance, unauthorized path access, ROI/frame mismatch, nonfinite result, invalid normalization scale, output-cap breach, or incomplete independent replay.
- Stop and report if the compute or storage cap is predicted to be exceeded.
- The practical screening cutoffs remain effect-size screens, not significance criteria. A negative result is retained as-is.

Requested decision after review: whether to authorize the bounded real-data preparation/preflight and subsequent execution once the listed software and provenance gates are closed. Until then, T1 remains **preparation complete / execution blocked**.
