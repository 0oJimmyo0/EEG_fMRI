# NeuroBOLT 12-participant scaling diagnostic

**Status: completed authorized diagnostic; exact paper replication remains blocked.** Five development participants remained evaluation-only and five test participants/eight scans remained locked.

The published inter-subject Thalamus result is scan-macro Pearson r = 0.453 ± 0.106 and MSE = 0.208 on a different split. The earlier four-participant bridge has participant-macro r = 0.277, author scan-macro r = 0.299, and scan-macro MSE = 0.246. These published and bridge figures are not directly equivalent.

The approved diagnostic uses 12 calibration participants, 15 scans and 297.68 aligned recording minutes; the unchanged development cohort has five participants, six scans and 119.07 minutes. The original model, native EEG and Thalamus transformations, optimizer, 30-epoch schedule and engine are retained. Four seed-42 participant-grouped folds each hold out three participants; calibration-only MSE selects the epoch, and all 12 participants are refitted for 7 epochs using the original 30-epoch schedule. The model seed is 12345; folds have 97, 97, 97 and 106 optimizer steps per epoch (11,910 across the four full folds), and refitting has 132 per epoch (924 total). Run-specific native BOLD normalization uses evaluation-run target statistics and is retrospective.

[Aggregate calibration training and validation curves](neurobolt/scaling-12-curves.png). [Source revision, paper recipe and deviations](BASELINE_NEUROBOLT_REPORT.md); [scaling plan](NEUROBOLT_SCALING_PLAN.md); [storage and environments](STORAGE_AND_ENVIRONMENTS.md). Commands and job settings are in `pilot/neurobolt/*scaling*`; private manifests, per-scan results and checkpoints remain under `.work`.

| Model and calibration selection | Participant r | Evaluation R² | Calibration-mean R² | Participant MSE | RMSE | Prediction variance | Bias | Author scan r | Author scan MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuroBOLT, MSE | 0.334 | 0.106 | 0.106 | 0.233 | 0.482 | 0.047 | -0.008 | 0.358 | 0.226 |
| Band power + ridge, MSE | 0.297 | 0.088 | 0.088 | 0.238 | 0.488 | 0.016 | 0.016 | 0.325 | 0.232 |
| Band power + ridge, Pearson | 0.309 | 0.092 | 0.093 | 0.237 | 0.486 | 0.032 | 0.025 | 0.334 | 0.231 |
| Frozen LaBraM + ridge, MSE | 0.279 | 0.076 | 0.076 | 0.241 | 0.491 | 0.010 | -0.006 | 0.312 | 0.235 |
| Frozen LaBraM + ridge, Pearson | 0.279 | 0.076 | 0.076 | 0.241 | 0.491 | 0.010 | -0.006 | 0.312 | 0.235 |

Participant-macro target variance is 0.261. The increase in NeuroBOLT participant r from 0.277 to 0.334 is consistent with a contribution from calibration data scarcity, but this single matched-cohort comparison cannot isolate causality. The 12-person author scan-macro correlation remains below the published 0.453 on a different split.


The first seven metric columns average scan metrics within participant, then across participants; author columns average complete scans. R² uses either each evaluation scan mean or the pooled calibration mean. RMSE is averaged after taking each scan root. Ridge features use the existing provenance-checked upstream EEG caches, and regularization selection is calibration-only. MSE-selected ridge gives matched-objective sensitivity; Pearson-selected ridge preserves the previous selection objective. CBraMod is omitted because the existing cache provides release and common EEG modes, not the native upstream mode; no new extraction was introduced.

| Calibration participants | Band power r, MSE / Pearson selected | Frozen LaBraM r, MSE / Pearson selected |
| ---: | ---: | ---: |
| 4 | 0.289 / 0.281 | 0.272 / 0.272 |
| 12 | 0.297 / 0.309 | 0.279 / 0.279 |

Paired NeuroBOLT participant correlation changes (12 minus 4), anonymized and calculated on the same development scans:

| Development participant | Δ Pearson r |
| --- | ---: |
| 1 | +0.067 |
| 2 | +0.100 |
| 3 | +0.068 |
| 4 | +0.040 |
| 5 | +0.009 |

Mean paired participant difference: +0.057. One seed, one initial four-person subset and one development cohort cannot establish a learning curve or significance; the comparison changes both the calibration sample size and grouped validation fold composition.

The four folds used `sbatch -A neurogroup_acc -p batch_gpu --time=<limit> pilot/neurobolt/train_scaling.sbatch native <fold>` with limits 45, 35, 35 and 38 minutes for folds 0–3. The selected refit used the same command with `--time=00:38:00` and `native refit`; scoring used `sbatch -A neurogroup_acc -p batch_gpu --time=00:10:00 pilot/neurobolt/evaluate_scaling.sbatch native`. Dependency and private-log arguments were also supplied. Measured allocations were 26:17, 25:23, 25:53, 26:34, 7:57 and 0:50 respectively; no other GPU jobs were used for this diagnostic.

A6000 allocation: 1.882 aggregate GPU-hours (6774 seconds), including all listed attempts; cap 3 hours. Four folds completed the full schedule; refit truncation was fixed by calibration-only selection. Source scan verification covered 21 permitted scans and 11,907 frames; maximum EEG preprocessing difference was 0.0006001 µV. Boundary annotations remain an interpretation limitation. No locked scans were read.

## Decision

An eight-participant point is not necessary to compare the two completed budgets, but it could help characterize the trend after review and separate authorization. One intermediate subset would still leave seed and subset variation unresolved. No such run was launched.
