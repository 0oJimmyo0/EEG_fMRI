# CMJ-0C3-P Historical Audit — Provenance, Ridge λ Boundary, MLP Epoch-Zero Semantics and Localization Failure Decomposition

**Stage:** CMJ-0C3-P — Structured Cross-Modal Reliability Qualification (preparation only)
**Status:** `PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL` — no CMJ-0C3-E execution is authorized by this record.
**Machine-readable evidence:** `CMJ_0C3_HISTORICAL_AUDIT.json`

## 0. Scope and preservation statement

This audit inspects the accepted CMJ-0C1/CMJ-0C2 artifacts and existing saved metadata/weights **read-only**. It performed **no predictor refitting, no validation rescoring, no real-data feature extraction, no new forward passes and no dataset access** during CMJ-0C3-P. Historical results and receipts were preserved byte-identically. CMJ-0C2 gate outcomes are retained as **P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**. Per researcher direction, cross-modal reconstruction is retained and independent residual ranking is retired as the primary reliability mechanism.

## 1. Repository and artifact provenance verification

- Repository: `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`.
- Expected and verified start HEAD: `ede556d37c26b83cfc89884277a623df35fad506`; `git ls-remote origin refs/heads/codex/acmmm-robust-fusion` returned the same SHA. Worktree contained no tracked modifications before CMJ-0C3-P artifacts were added.
- CMJ-0C2 closeout classification in committed report: `CMJ-0C2 COMPLETE — FEASIBILITY DIAGNOSTICS VERIFIED`; frozen protocol SHA-256 `221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8`; independent replay **26/26 VERIFIED**, failure_count 0; resource receipt final.
- Verified public artifact hashes are recorded in `CMJ_0C3_HISTORICAL_AUDIT.json` under `historical_hashes`, including:

| Artifact | SHA-256 |
|---|---|
| `cmj0c2/CMJ_0C2_PROTOCOL_FROZEN.json` | `221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8` |
| `cmj0c2/CMJ_0C2_FINAL_REPORT.md` | `bf092f205c5d4b26d00858c4b1a1cc84e297aeeb7d0cd4d4c9fa10f548b341be` |
| `cmj0c2/CMJ_0C2_VALIDATION_RESULTS.json` | `66fc294e7d4d2bf4033715563bab55da7def886e6e05509f5102d0d564c4bc35` |
| `cmj0c2/CMJ_0C2_VALIDATION_RESULTS_TABLE.csv` | `1d3ab58e53ccb43c7f2299cfa3e2214cb2a2255e6a9db323a0e900ae4c88ee08` |
| `cmj0c2/CMJ_0C2_INDEPENDENT_REPLAY_RECEIPT.json` | `36fc6905669ea4bb9790b8d1941472440c05dfce04de7f8cba8ab2c3bd49171b` |
| `cmj0c2/CMJ_0C2_RESOURCE_CONSUMPTION_RECEIPT.json` | `cb17800bd127c00d866c8c03679d9b19e876198c223bdb437a6d41501158e10f` |
| `cmj0c2/CMJ_0C2_MODEL_FREEZE_RECEIPT.json` | `5a05489eb2e56307a8518d0c66c529f5f8cb9021e558829db8959153d372a158` |
| `cmj0c2/CMJ_0C2_SCORE_FREEZE_RECEIPT.json` | `7e74f84802733e26d918cf8e9778bc55143e49be54108754947833fcbeb9eda5` |

The full set of CMJ-0B/0C1/0C2 protocol, report, results, results-table, replay and resource hashes is stored in the audit JSON. Audit diagnostics used only existing public aggregate results and the existing private CMJ-0C2 fit metadata/saved model tensors inspected read-only; no evaluation forward pass was performed.

## 2. Why all 12 ridge predictors selected λ = 1000

### 2.1 Audit question and method

CMJ-0C2 fitted one multi-output ridge predictor per checkpoint seed (`2027`, `2028`, `2029`) and target modality (`EEG`, `EOG`, `EMG`, `ECG`), i.e. 12 predictors. Each was fitted on the 54 fit-role source participants with fit-only standardization and sklearn Ridge objective semantics (`minimize ||Y_c - X_c W||^2 + λ||W||^2`, unpenalized intercept), selecting λ on the 18 select-role participants by participant-mean standardized-target MSE over grid `{0.01, 0.1, 1, 10, 100, 1000}` with ties within `1e-12` favoring larger λ. The audit read the saved selection curves and selected λ from `fit_predictors_metadata_v1.json` and computed singular-value diagnostics from saved `ridge_predictors.npz` weights (no refitting).

### 2.2 Result: all 12 hit the upper grid boundary

- **12/12** predictors selected `λ = 1000.0`.
- For **12/12** predictors, select-role participant-mean MSE **decreased strictly at every step** from `λ=0.01` through `λ=1000`; the tie rule was never triggered.
- Best select metrics ranged from `0.345272` (`2029:EEG`) to `0.999126` (`2029:ECG`) at `λ=1000`.
- The `λ=1000` margin over the next-best `λ=100` was small for some predictors (`2027:EOG` `+0.000038`, `2029:EMG` `+0.000172`) but positive for all 12 and as large as `+0.048257` (`2029:ECG`).

| Seed:target | Selected λ | Best select metric | Curve at λ=0.01 | Curve at λ=1000 | Margin λ=1000 vs λ=100 |
|---|---:|---:|---:|---:|---:|
| 2027:EEG | 1000 | 0.396018 | 0.421088 | 0.396018 | +0.012141 |
| 2027:EOG | 1000 | 0.587786 | 0.590368 | 0.587786 | +0.000038 |
| 2027:EMG | 1000 | 0.712972 | 0.818537 | 0.712972 | +0.040773 |
| 2027:ECG | 1000 | 0.921192 | 1.001204 | 0.921192 | +0.031705 |
| 2028:EEG | 1000 | 0.391075 | 0.410386 | 0.391075 | +0.005661 |
| 2028:EOG | 1000 | 0.530286 | 0.548306 | 0.530286 | +0.005488 |
| 2028:EMG | 1000 | 0.687550 | 0.751077 | 0.687550 | +0.016292 |
| 2028:ECG | 1000 | 0.866675 | 0.957015 | 0.866675 | +0.039470 |
| 2029:EEG | 1000 | 0.345272 | 0.386054 | 0.345272 | +0.013211 |
| 2029:EOG | 1000 | 0.511851 | 0.536650 | 0.511851 | +0.006387 |
| 2029:EMG | 1000 | 0.770028 | 0.819942 | 0.770028 | +0.000172 |
| 2029:ECG | 1000 | 0.999126 | 1.115345 | 0.999126 | +0.048257 |

### 2.3 Interpretation and caveats

1. **Boundary selection, not evidence that λ=1000 is optimal.** The selected value is the largest candidate in the frozen grid, and selection error was still falling at that boundary. The correct statement is “the frozen grid's upper endpoint minimized select-role MSE for all 12 predictors,” not “λ=1000 is the population-optimal regularization.”
2. **Effective sample size and temporal dependence.** Fit-role epochs are numerous (~48k epochs from 54 participants) but strongly clustered within participants and autocorrelated over time. Ridge regularization is operating in a regime where aggressive shrinkage toward the fit-role clean target mean improves participant-level select error; a grid ending at 1000 cannot reveal an interior optimum.
3. **No historical refit.** CMJ-0C2 results remain exactly as frozen and accepted. We do not retroactively expand λ or rescore validation because that would violate the frozen protocol and turn an audit into post hoc tuning.
4. **Separate future grid expansion.** CMJ-0C3-E proposes a **source-only ridge-grid expansion as a separate, separately frozen substudy** (using fit/select/calibrate roles only, no reliability-arm feedback), explicitly not confounded with the C0–C5 reliability comparisons. See `CMJ_0C3_PROTOCOL_PROPOSAL.md` §9 and `CMJ_0C3_GAP_REPORT.md` `RIDGEGRID-01`.
5. **Weight conditioning diagnostic.** Saved standardized ridge weight matrices have numerical rank 128 for all 12 predictors, but raw weight condition numbers span **3,100.8 to 25,738.7** (median ≈ 4,434.2; EMG largest). This reflects strong collinearity/sharpness in context embeddings and regularization geometry. It is a predictor-weight diagnostic only; it is **not** an identifiability guarantee for fault attribution and is one reason CMJ-0C3-C3 must explicitly analyze residual covariance, whitening and dictionary rank/conditioning.

## 3. MLP epoch-zero semantics, trajectories and checkpoint restoration

### 3.1 Audited implementation semantics

The CMJ-0C2 MLP predictor is `Linear(384,256) -> ReLU -> Linear(256,128)` trained with AdamW (`lr=1e-3`, weight decay `1e-4`), batch 256, deterministic shuffled batches, max 30 epochs, patience 5, select-role participant-mean standardized-target MSE. The training loop initializes `best_metric=+inf`, `best_epoch=-1`, `best_state=None`; at the end of each epoch (including **epoch index 0**) it evaluates the select metric and, if `metric < best_metric - 1e-12`, clones the current model `state_dict` as `best_state` and updates `best_epoch`. It stops when `no_improve >= 5` and returns `best_state`; model files load that returned state strictly (`strict=True`).

Consequently:
- **“Epoch 0” is the state after one complete optimization pass over the fit role, not random initialization.**
- When the best metric occurs at epoch 0, the saved/restored checkpoint is the epoch-0 state, while later epochs were trained and evaluated but did not improve select error by more than the tie tolerance.
- Ties keep the earliest epoch because improvement requires strict `metric < best_metric - 1e-12`; saved metadata history rule is “early-stop epoch ties keep earliest epoch.”
- The training loop continues until patience is exhausted even if epoch 0 was best, so epoch counts of 6 occur when epoch 0 is best and epochs 1–5 fail to improve.

### 3.2 Verification of saved trajectories and restoration

For all 12 seed×target MLP predictor records, the audit recomputed the argmin of the saved select-metric history and compared it with `best_epoch` and `best_select_metric`: **12/12 matched exactly within 1e-9**; saved state is the returned best state, not the final state. No retraining was performed.

| Seed:target | Trained epochs | Best epoch | Epoch-0 select metric | Best select metric | Final-epoch select metric | Saved best = history argmin |
|---|---:|---:|---:|---:|---:|---|
| 2027:EEG | 6 | 0 | 0.382524 | 0.382524 | 0.413023 | yes |
| 2027:EOG | 8 | 2 | 0.599957 | 0.593918 | 0.648683 | yes |
| 2027:EMG | 10 | 4 | 0.731146 | 0.727498 | 0.766824 | yes |
| 2027:ECG | 6 | 0 | 1.011325 | 1.011325 | 1.062942 | yes |
| 2028:EEG | 6 | 0 | 0.373388 | 0.373388 | 0.398608 | yes |
| 2028:EOG | 9 | 3 | 0.521610 | 0.511833 | 0.569117 | yes |
| 2028:EMG | 6 | 0 | 0.711707 | 0.711707 | 0.750616 | yes |
| 2028:ECG | 6 | 0 | 0.928087 | 0.928087 | 1.035553 | yes |
| 2029:EEG | 12 | 6 | 0.345080 | 0.332642 | 0.336364 | yes |
| 2029:EOG | 18 | 12 | 0.518772 | 0.501432 | 0.503505 | yes |
| 2029:EMG | 7 | 1 | 0.795932 | 0.789626 | 0.838236 | yes |
| 2029:ECG | 6 | 0 | 1.103410 | 1.103410 | 1.222023 | yes |

- **6/12** predictors selected epoch 0: `2027:EEG`, `2027:ECG`, `2028:EEG`, `2028:EMG`, `2028:ECG`, `2029:ECG`.
- **6/12** improved after epoch 0 (best epochs 1, 2, 3, 4, 6, 12).
- The MLP predictor gate mirrors P/R still passed (reported separately from primary ridge family), so epoch-zero restoration is a training-dynamics fact to disclose and monitor, not evidence of a broken checkpoint restoration.
- Secondary models: among 24 saved remaining-modality linear/MLP classifiers, `best_epoch` ranged 0–29 with 2 models at epoch 0; among 12 probes, 0–26 with 5 at epoch 0; selected weight decays were in `{1e-4, 1e-2}`. Same restoration/tie semantics apply.

## 4. Localization failure decomposition

CMJ-0C2 defines localization on all corrupted validation epochs using the strict `max_m score_m/threshold_m > 1` trigger and canonical first-occurrence argmax tie rule. `correct_localization + missed_detection + wrong_modality_intervention = 1` for each condition, with missed detections included in the denominator. Clean false positives are `max ratio > 1` on clean validation epochs.

### 4.1 Primary residual_ridge decomposition (all eight conditions)

| Condition | Correct localization | Missed detection | Wrong-modality intervention | Detected rate | Clean FP policy |
|---|---:|---:|---:|---:|---:|
| EEG_dropout | 0.976303 | 0.000000 | 0.023697 | 1.000000 | 0.094432 |
| EOG_dropout | 0.769142 | 0.011635 | 0.219223 | 0.988365 | 0.094432 |
| EMG_dropout | 0.169245 | 0.762753 | 0.068003 | 0.237247 | 0.094432 |
| ECG_dropout | 0.005802 | 0.885436 | 0.108762 | 0.114564 | 0.094432 |
| EEG_noise | 0.638021 | 0.263906 | 0.098073 | 0.736094 | 0.094432 |
| EOG_noise | 0.603017 | 0.072451 | 0.324532 | 0.927549 | 0.094432 |
| EMG_noise | 0.025861 | 0.901815 | 0.072323 | 0.098185 | 0.094432 |
| ECG_noise | 0.254104 | 0.669971 | 0.075925 | 0.330029 | 0.094432 |

- **Gate L failure on EEG_noise is mostly missed detection:** of the 0.361979 non-correct EEG_noise fraction, `0.263906 / 0.361979 ≈ 72.9%` are missed detections and `0.098073 / 0.361979 ≈ 27.1%` are wrong-modality interventions. EEG_dropout localization passed (`0.976303`), with only `0.023697` wrong-modality interventions and zero misses.
- Across non-EEG conditions, missed detections dominate failures for EMG/ECG dropout/noise, while EOG_noise has a large wrong-modality share (`0.324532` wrong vs `0.072451` missed). Thus failure modes are heterogeneous: for some modalities the detector fails to trigger; for others the intervention direction is misattributed.
- **Clean false positive rate is 9.4432%**, above the nominal 1% per-modality calibration quantile's naive max-over-four union intuition, consistent with participant heterogeneity/distribution shift across calibration and validation and dependence across modality scores. This motivates source-role participant-equalized matched-FPR calibration in CMJ-0C3-E.

### 4.2 MLP mirror and quality comparator

| Policy | EEG_dropout correct / missed / wrong | EEG_noise correct / missed / wrong | Clean FP |
|---|---|---|---:|
| residual_ridge | 0.976303 / 0.000000 / 0.023697 | 0.638021 / 0.263906 / 0.098073 | 0.094432 |
| residual_mlp | 0.942170 / 0.000000 / 0.057830 | 0.656498 / 0.252461 / 0.091041 | 0.088561 |
| quality | 1.000000 / 0.000000 / 0.000000 | 0.996661 / 0.000000 / 0.003339 | 0.075743 |

Quality-only localization is extremely strong for dropout and most noise conditions (simple amplitude/zero statistics expose those corruptions), but **EMG_noise quality localization collapses to 0.019663** (missed `0.907275`, wrong `0.073062`), showing quality rules have modality/severity blind spots. This makes quality-guided ridge the strongest internal baseline for CMJ-0C3-E and shows why new marginal-statistic-preserving corruptions are needed to test cross-modal reliability rather than trivial signal-quality shortcuts.

## 5. Implications for CMJ-0C3-P

1. **Retain cross-modal reconstruction; retire independent 3-to-1 residual ranking as the primary reliability mechanism.** CMJ-0C2 showed strong prediction/detection but deployable localization/recovery failed; residual ranking should remain as comparator C1, not the default reliability mechanism.
2. **Treat ridge λ selection as a boundary/ceiling issue.** Do not mix a λ-grid expansion into reliability comparisons; propose it as a separate source-only substudy with its own freeze.
3. **Design rules around matched false positives and source-only calibration.** Calibrate thresholds with participant-equalized source-calibrate clean behavior, compare policies at matched FPR, and report realized clean FPR and clean preservation.
4. **Diagnose identifiability explicitly.** Pairwise consistency does not guarantee localization: common-mode shifts, cycle constraints, asymmetric predictor transfer, physiological disagreement and residual covariance can destroy or split attribution. CMJ-0C3-E must include structural counterexamples, dictionary rank/conditioning diagnostics, and matched-FPR comparisons.
5. **Preserve provenance and stop state.** Historical results/receipts are unchanged; CMJ-0C3-E, CMJ-0M and CMJ-1 remain uninitiated pending researcher approval.
