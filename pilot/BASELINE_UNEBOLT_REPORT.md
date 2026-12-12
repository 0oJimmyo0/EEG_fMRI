# UnEBOLT pilot

Status: **partial**. Both four-participant target-protocol bridges and their matched comparisons are complete. Exact paper-split reproduction remains blocked by the locked partition; there is no claimed faithful paper-split result. The locked test cohort has not been opened.

## Published configuration and result

The official [UnEBOLT repository](https://github.com/neurdylab/UnEBOLT), revision `09a382897b85820854ddd4e47a1f851fa43d32d9` (GPL-3.0), accompanies the [MIDL 2026 paper](https://proceedings.mlr.press/v315/li26g.html). Its cross-subject 64-ROI table reports scan-averaged Tcorr 0.418 ± 0.036, Pixcorr 0.549 ± 0.120, ConnMSE 0.092 ± 0.066, and F1 at 25% / 50% of 0.545 ± 0.074 / 0.690 ± 0.047. Its training set has 18 scans, with six test scans; the locked partition prevents exact split reproduction here.

The verified paper/released recipe uses 20 epochs, batch 64, AdamW at 0.0003 and weight decay 0.05, minimum LR 0.000001, five warmup epochs and layer decay 0.65. The released composite loss weights are 0.8 MSE, 0.1 batch-axis temporal correlation and 0.1 within-sample ROI correlation; it is not an explicit FC loss. The released native target implementation low-pass filters at 0.15 Hz then subtracts each run's ROI mean and divides by its 95th percentile absolute amplitude, despite its z-score docstring. Native normalization uses each evaluated run's own statistics and is retrospective.

## Executed setup and safeguards

The authorized draw contains four participants and four scans, 2,268 usable aligned windows (79.38 minutes at one frame per 2.1 seconds). The unchanged development cohort contains five participants and six scans, with 3,402 windows. Source hashes, EEG channel and ROI order, frame selection and full 64-ROI targets passed verification for all ten scans. Previous verified boundary annotations and EEG comparisons are reused for the identical checksummed sources; the original epoching implementation is equivalent. The five test participants and eight scans remain locked.

The original EEG path resamples to 200 Hz, applies a 0.5 Hz high-pass, forms 16-second baseline-corrected windows in microvolts, and divides model inputs by 100. The official architecture, optimizer, scheduler and training engine are reused. The auditable changes in [upstream.patch](unebolt/upstream.patch) disable download and test access, validate the four-person allowlist before each scan read, bypass unversioned window caches, process validation as complete scans, and allow calibration-only refit. A small loss guard prevents nonfinite gradients for constant predictions or targets; synthetic ordinary-case output equals pristine upstream exactly. Eight synthetic tests pass, including denial before file reads and batch-independent full-scan metrics.

The pretrained generic LaBraM initialization has SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`; 219 required backbone tensors loaded and the original model has 8,076,217 trainable parameters. A6000 preflight produced finite gradients, updated the backbone, and reduced tiny synthetic-subset loss from 0.2832 to 0.000369. A full 64-example forward/backward passed with peak allocated GPU memory 14.53 GB. A subsequent check using eight windows from one authorized calibration scan reduced the same loss from 0.3344 to 0.00339 over 80 steps, with finite gradients; it took 48 A6000 seconds and was run after the initial synthetic preflight. These checks are not development results.

The project-local reused environment avoids a redundant full install; exact package inventories are in [base](unebolt/requirements.freeze.txt) and [extras](unebolt/requirements.extras.freeze.txt). It uses Python 3.11, PyTorch 2.12.1/CUDA 13.2, timm 0.4.12 and PyYAML 6.0.2. The authors specify Python 3.9, PyTorch 2.0.1 and timm 0.6.12; the latter fails to import on Python 3.11 due to a dataclass incompatibility, so this remains an environment discrepancy. The verified LaBraM checkpoint is reused; no author-trained UnEBOLT checkpoint with unknown participant provenance is evaluated. Storage snapshot was 24.0 TiB used of 25.5 TiB group quota; remaining capacity is shared, not reserved. No duplicate full EEG-window caches or per-epoch model checkpoints are created.

## Reproducibility and planned evaluation

Private manifests, logs, participant-level outputs and checkpoints remain under `.work`. Recreate a clean checkout at the pinned revision, apply `pilot/unebolt/upstream.patch`, configure project-local paths, and run the scripts under [pilot/unebolt](unebolt/). The first native fold launch uses `sbatch -A neurogroup_acc -p batch_gpu --time=00:25:00 --output=.work/runs/unebolt-pilot/native-fold-0-%j.log pilot/unebolt/train.sbatch 0`; folds 1–3 differ only in fold number. Scripts specify the architecture and training parameters. The release-direct fold launch uses the same command with `pilot/unebolt/train.sbatch 0 release` after native scoring; refits use `pilot/unebolt/refit.sbatch native` or `release`, and scoring uses `pilot/unebolt/evaluate_native.sbatch native` or `release`. The run uses four leave-one-participant-out folds; the mean complete-scan composite validation loss fixes the refit epoch before development scoring. The frozen refit retains the original 20-epoch scheduler and stops at that epoch. The four-fold mean selected epoch 6 (one-based) for both the composite loss and MSE. Each complete fold took 5:27–5:36 of allocated A6000 time; the six-epoch refit took 2:13. The upstream checkpoint helper concatenated the run name onto the output-directory string because the initial launcher omitted a trailing slash; the private checkpoint is preserved at that path, and the launcher and scorer now handle the separator correctly. Exact paper-native reproduction, this different split, and the matched controls must remain separate.

The release-direct arm was run after the native comparison, with a separate target path and no shared target-window cache. The prior CBraMod cache uses different EEG filtering. The restricted extractor generated upstream-filter features for only the ten authorized scans in 28 seconds on one A6000, using official CBraMod revision `49c390945fba84348fd5688890a97d49970890cd` and checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. Two setup retries failed before processing any scans and count against the budget. The aggregate limit is two A6000 GPU-hours including preflight and retries.

## Native calibration curves

Four-fold participant-macro means; loss is the released composite criterion evaluated over the complete held-out scan. Epochs are one-based.

| Epoch | Train loss | Validation loss | Validation MSE |
|---:|---:|---:|---:|
| 1 | 0.4312 | 0.4149 | 0.2694 |
| 2 | 0.4123 | 0.4106 | 0.2658 |
| 3 | 0.4096 | 0.4020 | 0.2615 |
| 4 | 0.3895 | 0.3890 | 0.2641 |
| 5 | 0.3592 | 0.3743 | 0.2559 |
| 6 | 0.3536 | 0.3738 | 0.2547 |
| 7 | 0.3345 | 0.3813 | 0.2671 |
| 8 | 0.3257 | 0.3886 | 0.2752 |
| 9 | 0.3269 | 0.3768 | 0.2612 |
| 10 | 0.3135 | 0.3791 | 0.2654 |
| 11 | 0.3059 | 0.3966 | 0.2886 |
| 12 | 0.2987 | 0.3957 | 0.2864 |
| 13 | 0.2914 | 0.4026 | 0.2958 |
| 14 | 0.2880 | 0.4096 | 0.3049 |
| 15 | 0.2868 | 0.3915 | 0.2823 |
| 16 | 0.2820 | 0.4180 | 0.3153 |
| 17 | 0.2770 | 0.4201 | 0.3178 |
| 18 | 0.2756 | 0.4266 | 0.3260 |
| 19 | 0.2771 | 0.4241 | 0.3230 |
| 20 | 0.2753 | 0.4247 | 0.3236 |

## Native-target results on the authorized split

These are **paper-recipe results on our different split**, not faithful reproduction of the published test result. Four calibration participants select the epoch and ridge penalties; the five development participants are evaluated once after selection. The main table averages the 64 ROI metrics within each scan, scans within each participant, and then participants. Ridge rows select their penalty by participant-grouped calibration MSE; all three chose alpha 10 on the existing normalized grid. Prediction variance is the mean, across ROIs, of variance over time. R² uses either the evaluation-run mean (`R² eval`) or the calibration-set mean (`R² train`) as its reference.

| Model | Pearson r | R² eval | R² train | MSE | RMSE | Prediction variance | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official UnEBOLT | 0.2348 | 0.0300 | 0.0302 | 0.2497 | 0.4996 | 0.0059 | -0.0179 |
| Band power + ridge | 0.2651 | 0.0536 | 0.0538 | 0.2435 | 0.4933 | 0.0237 | -0.0275 |
| Frozen LaBraM + ridge | 0.2472 | 0.0573 | 0.0575 | 0.2426 | 0.4923 | 0.0127 | 0.0198 |
| Frozen CBraMod + ridge | 0.2786 | 0.0768 | 0.0770 | 0.2377 | 0.4872 | 0.0182 | 0.0028 |

The band-power readout has 520 inputs and 33,344 fitted coefficients including intercepts; each frozen 800-dimensional backbone readout has 51,264 fitted coefficients including intercepts. The matched target temporal variance is 0.2573. Mean absolute ROI bias is 0.0558, 0.0611, 0.0429 and 0.0392 respectively. Participant-average UnEBOLT correlations range from 0.0455 to 0.3131. Sorted participant-level differences in correlation, UnEBOLT minus each MSE-selected control, are band power `[-0.118, -0.047, -0.012, -0.001, 0.027]`, LaBraM `[-0.075, -0.008, -0.003, 0.011, 0.013]`, and CBraMod `[-0.103, -0.065, -0.057, -0.017, 0.023]`.

The authors' connectivity metrics are computed from the complete predicted and true ROI time series for each scan; the table below averages scans, rather than participants. Tcorr is scan-average temporal Pearson correlation across ROIs, Pixcorr is FC-edge correlation, and ConnMSE is FC-edge MSE.

| Model | Tcorr | Pixcorr | ConnMSE | F1@25% | F1@50% |
|---|---:|---:|---:|---:|---:|
| Official UnEBOLT | 0.2374 | 0.3366 | 0.2127 | 0.4147 | 0.6035 |
| Band power + ridge | 0.2703 | 0.3508 | 0.1281 | 0.4633 | 0.6238 |
| Frozen LaBraM + ridge | 0.2602 | 0.4175 | 0.0941 | 0.5182 | 0.6548 |
| Frozen CBraMod + ridge | 0.2833 | 0.4111 | 0.1198 | 0.5076 | 0.6443 |

Calibration-correlation-selected ridge sensitivity gives participant-average r 0.2379, 0.2527 and 0.2722 for band power, frozen LaBraM and frozen CBraMod respectively. Thalamus-only participant-average correlations are 0.1353, 0.2895, 0.2717 and 0.3155 in the same order as the main table; this scalar secondary analysis must not be compared to the 64-ROI averages. Full private aggregate and participant records remain in `.work`.

## Release-direct calibration curves

Four-fold participant-macro means; epoch 8 is selected by calibration composite loss. The target scale differs from the native arm, so loss magnitudes are not directly comparable.

| Epoch | Train loss | Validation loss | Validation MSE |
|---:|---:|---:|---:|
| 1 | 1.0236 | 1.0116 | 1.0153 |
| 2 | 1.0107 | 1.0057 | 1.0095 |
| 3 | 1.0081 | 0.9986 | 1.0052 |
| 4 | 0.9881 | 0.9927 | 1.0131 |
| 5 | 0.9473 | 0.9332 | 0.9543 |
| 6 | 0.9315 | 0.9674 | 0.9964 |
| 7 | 0.8799 | 1.0228 | 1.0695 |
| 8 | 0.8610 | 0.9177 | 0.9389 |
| 9 | 0.8538 | 0.9776 | 1.0131 |
| 10 | 0.8367 | 0.9858 | 1.0249 |
| 11 | 0.8161 | 0.9992 | 1.0421 |
| 12 | 0.8052 | 1.0068 | 1.0505 |
| 13 | 0.7876 | 1.0283 | 1.0780 |
| 14 | 0.7846 | 1.0538 | 1.1097 |
| 15 | 0.7822 | 0.9948 | 1.0360 |
| 16 | 0.7680 | 1.0695 | 1.1293 |
| 17 | 0.7599 | 1.0473 | 1.1013 |
| 18 | 0.7581 | 1.0660 | 1.1247 |
| 19 | 0.7598 | 1.0645 | 1.1229 |
| 20 | 0.7542 | 1.0641 | 1.1224 |

## Release-direct results on the same split

This matched-protocol arm uses the release-direct 64-ROI target values without native filtering or run-wise q95 normalization. All EEG samples, model, original 20-epoch schedule and grouped validation protocol are held fixed. The refit epoch is 8, selected from calibration-only composite loss; the refit took 3:16 A6000 time. These results have a different target scale from the native arm and are not paper-native replication.

| Model | Pearson r | R² eval | R² train | MSE | RMSE | Prediction variance | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official UnEBOLT | 0.2708 | 0.0557 | 0.0558 | 0.9391 | 0.9685 | 0.1492 | -0.0159 |
| Band power + ridge | 0.2537 | 0.0453 | 0.0455 | 0.9486 | 0.9736 | 0.0917 | -0.0558 |
| Frozen LaBraM + ridge | 0.2351 | 0.0524 | 0.0526 | 0.9418 | 0.9701 | 0.0486 | 0.0380 |
| Frozen CBraMod + ridge | 0.2692 | 0.0721 | 0.0723 | 0.9225 | 0.9599 | 0.0695 | 0.0044 |

The temporal target variance is 0.9938. Mean absolute ROI bias is 0.0683, 0.1213, 0.0835 and 0.0753 respectively. Calibration-MSE-selected ridge penalties are alpha 10 for each control. Correlation-selected ridge sensitivity gives participant-average r 0.2276, 0.2415 and 0.2625 for band power, LaBraM and CBraMod. UnEBOLT participant-average correlation ranges from 0.0333 to 0.3643. Sorted participant differences, UnEBOLT minus MSE-selected control, are band power `[-0.051, -0.020, 0.004, 0.037, 0.116]`, LaBraM `[0.001, 0.011, 0.012, 0.074, 0.080]` and CBraMod `[-0.036, -0.001, 0.004, 0.014, 0.028]`.

| Model | Tcorr, scan mean | Pixcorr | ConnMSE | F1@25% | F1@50% |
|---|---:|---:|---:|---:|---:|
| Official UnEBOLT | 0.2801 | 0.2829 | 0.2037 | 0.4015 | 0.5809 |
| Band power + ridge | 0.2596 | 0.3609 | 0.1332 | 0.4696 | 0.6295 |
| Frozen LaBraM + ridge | 0.2482 | 0.4279 | 0.0973 | 0.5222 | 0.6579 |
| Frozen CBraMod + ridge | 0.2741 | 0.4214 | 0.1237 | 0.5136 | 0.6513 |

Thalamus-only participant-average correlations are 0.3162, 0.2727, 0.2541 and 0.3028 respectively. These are secondary single-ROI results and must not be mixed with 64-ROI averages. Relative ranking differs between target protocols, but this is a single calibration draw and reused development cohort; it is not evidence of a causal preprocessing effect or a basis for development-set hyperparameter selection.

## Compute and interpretation

Slurm accounting totals **3,271 seconds (0.909 aggregate A6000 GPU-hours)** across both target arms, both scores, frozen-CBraMod extraction, the synthetic and calibration-data preflights, and two failed setup retries. The native four folds used 22:09, the release-direct folds 22:42; native and release refits used 2:13 and 3:16 respectively. Native and release scoring jobs used 38 and 44 seconds. Runs used one A6000 each, at most two concurrently. Logs, predictions, scan-specific values and retained refit checkpoints remain under `.work`. Their SHA-256 values are `a77ed495c41adca5377f9db43e19a46a8b15a55586771bff337327042680cb57` (native epoch 6) and `dcd54b6e6bbe6e599f31a9e191af3989174c2e9e210951646707cfcf225c8dc6` (release-direct epoch 8).

The matched native pilot does not recover the published cross-subject result. On this split, native UnEBOLT has lower participant-average correlation than each MSE-selected matched control; on release-direct targets it has higher correlation than band power and LaBraM and approximately matches CBraMod, which has lower MSE. These observations are limited to one four-participant draw and a reused five-participant development cohort. The target transforms and selection protocol differ from the published split, native targets use retrospective run statistics, and the Python/PyTorch/timm versions differ from the authors' environment. No test cohort was opened and no independent confirmation was performed.
