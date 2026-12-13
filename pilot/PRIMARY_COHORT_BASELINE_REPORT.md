# ICME P0 — primary-cohort frozen baseline evaluation

Status: **historical P0 v1 results; correction required**. [Independent source review](P0_CODE_REVIEW.md) identified a model-specific cache dispatch bug: the random CBraMod row mixes pretrained and random features and is invalid. All original numbers below are preserved for audit, not a finalized comparison. The patched loader and new tests require execution on ACCRE; corrected results are not yet available. The original metric arithmetic was independently verified for the saved predictions, not their feature identity. Dataset QA remains provisionally accepted. This is a full-cohort frozen-feature baseline comparison, not a paper-native model reproduction. The five test participants remain locked.

## Scope and protocol

P0 used the checksum-verified NeuroBOLT release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`: 12 training participants across 15 scans (8,505 paired windows; 297.68 recording minutes) and five development participants across six scans (3,402 windows). The 21-scan source, quality, preprocessing, ROI, event alignment, and cache audit is documented in [DATASET_QA_REPORT.md](DATASET_QA_REPORT.md). The participant and scan allowlist fails closed; locked test scans are not loaded by the P0 scripts.

The target was the release-direct stored 64-ROI DiFuMo array. Each baseline used the same 567 complete 16-second EEG windows per scan, the same 200 Hz, 26-channel upstream preprocessing and the same target rows. The shared target was not filtered or normalized again. Neural model inputs were divided by 100 µV once during feature extraction. No development target was read until the grouped validation choices were frozen.

| Baseline | EEG features | Fit |
|---|---|---|
| Training mean | None | Per-ROI mean over all 12 training participants |
| Band-power ridge | Five log-power bands × 26 channels × four ordered 4-second bins (520 dimensions) | Standardized feature ridge |
| Frozen LaBraM ridge | Official pretrained LaBraM tokens, channel mean, four ordered bins (800 dimensions) | Standardized feature ridge |
| Frozen pretrained CBraMod ridge | Official pretrained CBraMod tokens, channel mean, four ordered bins (800 dimensions) | Standardized feature ridge |
| Frozen random CBraMod ridge | Official CBraMod architecture, seed 12345 random initialization, same pooling (800 dimensions) | Standardized feature ridge |

The four fixed seed-42 grouped folds each held out three training participants; every one of the 12 participants served in validation once. For each ridge model, a shared alpha was selected by the mean participant-macro complete-scan validation MSE across all four folds, from the predeclared normalized grid `1e-7` through `1e3`. Each model was then refit on all 12 participants. The selected alpha was 10 for all four ridge baselines. The training-mean baseline had no tuning. Full fold curves and exact fold membership remain in the private run manifest; public aggregate curves are in [primary-cohort.json](p0/results/primary-cohort.json).

## Development results

All metrics are macro-averaged over complete scans or participants. Pearson is the mean of the 64 ROI-wise temporal correlations, computed per scan before aggregation. `R² eval` uses each evaluated scan's own temporal mean; `R² train` uses the pooled 12-participant training mean. Functional connectivity (FC) metrics compare the upper triangles of full-scan 64×64 correlation matrices.

| Model | Pearson r participant / scan | R² eval participant | R² train participant | RMSE participant | MSE participant | FC edge r participant | FC edge MSE participant |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 0.0000 / 0.0000 | -0.0002 | 0.0000 | 0.9969 | 0.9940 | 0.0000 | 0.3217 |
| Band power + ridge | 0.2816 / 0.2889 | 0.0680 | 0.0681 | 0.9619 | 0.9264 | 0.3633 | 0.1661 |
| Frozen LaBraM + ridge | 0.2763 / 0.2906 | 0.0703 | 0.0704 | 0.9610 | 0.9241 | **0.4210** | **0.1328** |
| Frozen pretrained CBraMod + ridge | **0.2991 / 0.3069** | **0.0884** | **0.0885** | **0.9515** | **0.9063** | 0.3754 | 0.1569 |
| Frozen random CBraMod + ridge | -0.0300 / -0.0356 | -0.0002 | -0.0001 | 0.9970 | 0.9940 | 0.4435 | 0.1015 |

Participant-macro prediction variance and bias (`prediction − target`) were: training mean `3.35e-6`, `-0.0083`; band power `0.0560`, `-0.0888`; LaBraM `0.0326`, `+0.0267`; pretrained CBraMod `0.0532`, `-0.0282`; random CBraMod `1.12e-5`, `-0.0097`. Scan-macro values and the full metric set, including every participant's anonymized result, are in [primary-cohort.json](p0/results/primary-cohort.json).

Pretrained CBraMod had the highest development temporal r and best MSE among these frozen readouts. Its participant-level r exceeded band power on three of five development participants; it did not clear the spec's later practical screening threshold of at least four of five participants. LaBraM had the highest FC edge correlation and lowest FC edge MSE. The random-initialized CBraMod readout remained almost constant and did not provide useful temporal predictions under the full 12-participant fit.

## Calibration validation

The mean participant-macro validation MSE at each globally selected alpha was 0.9214 for band power, 0.9412 for LaBraM, 0.9332 for pretrained CBraMod, and 0.9818 for random CBraMod; the grouped training-mean validation MSE averaged 1.0030. Fold-to-fold variation is retained in the aggregate JSON. No development score selected a model, alpha, or checkpoint.

## Integrity and independent verification

- The pre-fit [dataset QA report](DATASET_QA_REPORT.md) confirms release source hashes, 12/5 role disjointness, 567-row EEG/BOLD alignment, channel and ROI ordering, the upstream NeuroBOLT preprocessing replay, annotations and cache lineage. It reports the brief high-amplitude training excursion without excluding it.
- Historical four-participant saved predictions were replayed independently before this evaluation. Participant-macro Pearson differed from the recorded values by at most `3.1e-5`: band power 0.253685 vs 0.2537; LaBraM 0.235111 vs 0.2351; pretrained CBraMod 0.269223 vs 0.2692; random CBraMod 0.237202 vs 0.2372; UnEBOLT 0.270830 vs 0.2708. These are historical four-participant results, not estimates from the P0 cohort.
- Synthetic tests cover role and fold guards, unauthorized/duplicate scan rejection, tensor axes, metric references, constant series, and the ridge solution against scikit-learn. All 17 P0 tests pass in the project environment.
- A separate scorer using SciPy Pearson, scikit-learn R²/MSE, and an independent covariance-based FC calculation recomputed final metrics from the saved complete-scan predictions. The maximum absolute difference from the primary scorer was `1.67e-16`.
- One initial A6000 feature job stopped before writing arrays due to passing a regression wrapper instead of raw CBraMod tokens. A synthetic regression test and minimal correction were applied; the successful retry extracted only the 11 missing authorized training scans for both CBraMod variants. Two CPU failures were likewise stopped and repaired before any development-target scoring. Details are in [the repair ledger](p0/REPAIR_LEDGER.md); failed outputs are preserved privately.

## Sources, compute, and artifacts

- NeuroBOLT official code: `b51b966516a9b0c0a87e6ee6a7b997101a443394`.
- LaBraM source: `72023b7cad5e864442441855e3e3a1195d7e532c`; checkpoint SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`.
- CBraMod official code: `b9e961003214326972c567eff390e75b0287e32a`; checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; random seed `12345`.
- Runtime environment: Python 3.11.5, PyTorch 2.12.1, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0, MNE 1.12.1, pandas 2.3.3, timm 0.4.12. CPU baseline fitting took 11.5 seconds. The two A6000 allocations totaled 44 seconds (0.0122 GPU-hours), below the 0.5 GPU-hour cap; no training or scoring used a GPU.
- Public-safe versioned configuration, scripts, tests, aggregate metrics and repair ledger are under `pilot/p0/`. Private scan identifiers, predictions, source checksums, logs and feature caches remain under `.work/runs/primary-cohort-p0/`.

## Interpretation and next decision

The historical four-participant results replayed within tolerance, and the 12-participant evaluation now shows a modest participant-macro temporal advantage for frozen pretrained CBraMod over band-power ridge (+0.0174 r). The gain is not uniform across the five development participants, while LaBraM better reconstructs FC structure. Random-CBraMod performance is much weaker under the full-cohort grouped protocol than in the historical four-participant draw; the results are not directly comparable because the training cohort and calibration-only selection protocol differ. The full-cohort finding does not establish that paired data alone explain the original NeuroBOLT discrepancy.

**Recommendation:** review this P0 evidence before authorizing P1. If proceeding, run the specified official UnEBOLT full-12 baseline first, with the same release-direct target and guarded cohort; retain frozen CBraMod and band power as reference controls. Do not start supervised CBraMod, SCPS, NATVIEW processing, or locked-test evaluation as part of this P0 batch.
