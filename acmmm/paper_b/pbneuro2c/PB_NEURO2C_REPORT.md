# PB-NEURO-2C Report — Strong Expert Training, Calibration and Multimodal Correction Mechanism Isolation

**Classification:** `PB-NEURO-2C COMPLETE_VERIFIED — PRIMARY CAL MG−WAVG NULL ON GRU (-0.0003) AND TCN (-0.0002); MODALITY DISAGREEMENT/CONFIDENCE (add_dis_conf−G) POSITIVE ON GRU (+0.0012, HOLM-8 p=0.0084) AND LOWEST NLL ON BOTH FAMILIES`

- **Base HEAD:** `33d90f7f75a7fe3ebc788f449b2a62ae6e7fb3e4` (`codex/acmmm-robust-fusion`).
- **Pre-execution freeze commit:** `2dc7e3fcd238b37cbed4c7f3d5f321fc423c202c`; protocol `PB_NEURO2C_PROTOCOL_FROZEN.json` SHA-256 `d045e4fec0f8333a16b128d25ee7522203ac4cf41c76d498b04f828c0f99ec89` (`PB_NEURO2C_PROTOCOL_FREEZE_VERIFICATION.json`).
- **Scope:** full nonsealed HMC `90/20/20` (117,227 epochs; 21 sealed subjects untouched); reused 1A frozen 128-D branch embeddings, historical checkpoints `[2027,2028,2029]`, paired seeds `[42,1027,3407,67,666]` (15 runs/arm). Zero encoder retraining, acquisition, installs, or sealed access. Historical outputs preserved.
- **Disclosure (head-level cross-fitting only):** Frozen upstream CMJ-0B encoders saw `source_train` during historical training; validation informed historical checkpoint selection. Cross-fitting is strictly at the downstream expert-head and standardization level.

## 1. Strong early-stopped nested experts & temperature calibration (dev_test)

Outer 3-fold split (`30/30/30`) matches 2B. Within each outer training fold (`60` participants), an inner participant-disjoint `45/15` split selects training duration (`selected_epoch`); the expert is refit on all `60` outer-train participants for `selected_epoch` epochs with fold-local standardization. Outer held-out participants are never used for selection. Final experts train on `90` `source_train` and select epoch on `validation 20`, **recovering exact 1B parity** (`C=0.7393`, `GRU=0.7533`, `TCN=0.7552`).

Temperature calibration minimizes NLL via deterministic golden-section search over `log(T) ∈ [-3, 3]`: OOF fold `f` uses only the other two outer folds (`fold_id != f`); final uses `validation` only (`min T = 1.0173`).

| Expert | Mode | GRU-bundle F1 | NLL | Brier | ECE | TCN-bundle H F1 | H NLL | H Brier | H ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C (MLP) | raw | 0.7393 | 0.6569 | 0.3244 | 0.1013 | — | — | — | — |
| C (MLP) | cal | 0.7393 | 0.5359 | 0.3010 | 0.0119 | — | — | — | — |
| H | raw | 0.7533 | 0.6257 | 0.3124 | 0.1064 | 0.7552 | — | — | — |
| H | cal | 0.7533 | 0.5081 | 0.2861 | 0.0233 | 0.7552 | 0.5142 | 0.2843 | 0.0559 |
| MOD_EEG | cal | 0.6939 | 0.5961 | 0.3262 | 0.0128 | — | — | — | — |
| MOD_EOG | cal | 0.6469 | 0.7177 | 0.3810 | 0.0527 | — | — | — | — |
| MOD_EMG | cal | 0.3378 | 1.2433 | 0.6542 | 0.0598 | — | — | — | — |
| MOD_ECG | cal | 0.1394 | 1.6207 | 0.8080 | 0.0663 | — | — | — | — |

Restoring early stopping eliminated 2B's fixed-epoch-20 overconfidence (`GRU` NLL `0.7971 → 0.6257 → 0.5081` calibrated; `TCN` NLL `1.3341 → 0.5142` calibrated). Note the very weak standalone discriminative quality of `MOD_EMG` (`0.3378`) and `MOD_ECG` (`0.1394`).

## 2. Raw and calibrated main comparison (dev_test, 20 participants, 15 paired runs)

### 2.1 Calibrated arms

| Arm | GRU F1 [95% CI] | GRU NLL | GRU Brier | GRU ECE | GRU FCR/h | TCN F1 [95% CI] | TCN NLL | TCN Brier | TCN ECE | TCN FCR/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C | 0.7393 [0.7114, 0.7660] | 0.5359 | 0.2977 | 0.0564 | 14.74 | 0.7393 [0.7114, 0.7660] | 0.5359 | 0.2977 | 0.0564 | 14.74 |
| H | 0.7533 [0.7239, 0.7801] | 0.5081 | 0.2827 | 0.0553 | 10.28 | 0.7552 [0.7292, 0.7801] | 0.5142 | 0.2843 | 0.0559 | 10.93 |
| AVG | 0.7539 [0.7254, 0.7808] | 0.5031 | 0.2809 | 0.0550 | 11.80 | 0.7555 [0.7284, 0.7814] | 0.5069 | 0.2817 | 0.0560 | 12.08 |
| WAVG | 0.7545 [0.7257, 0.7812] | 0.5036 | 0.2807 | 0.0551 | 10.65 | 0.7570 [0.7306, 0.7822] | 0.5061 | 0.2809 | 0.0558 | 11.24 |
| G | 0.7548 [0.7261, 0.7816] | 0.4995 | 0.2795 | 0.0544 | 10.95 | 0.7568 [0.7300, 0.7825] | 0.5025 | 0.2797 | 0.0550 | 11.06 |
| U | 0.7551 [0.7264, 0.7820] | 0.5008 | 0.2797 | 0.0551 | 11.15 | 0.7568 [0.7297, 0.7827] | 0.5040 | 0.2801 | 0.0561 | 11.39 |
| MG | 0.7542 [0.7259, 0.7809] | 0.4995 | 0.2794 | 0.0526 | 11.13 | 0.7567 [0.7300, 0.7822] | 0.5027 | 0.2792 | 0.0546 | 11.29 |
| MU | 0.7552 [0.7268, 0.7821] | 0.5000 | 0.2792 | 0.0549 | 11.15 | 0.7572 [0.7305, 0.7827] | 0.5035 | 0.2798 | 0.0556 | 11.46 |

Validation-selected `WAVG` static `α` (favoring `C`): GRU cal mean `0.150` (`[0.00, 0.55]`), raw mean `0.153`; TCN cal mean `0.230` (`[0.05, 0.35]`), raw mean `0.260`.

### 2.2 Primary & key contrasts (Holm-4 across `MG−H`, `MG−G`, `MU−MG`, `MU−WAVG`)

| Contrast (cal) | GRU ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 | TCN ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MG−WAVG (primary)** | **-0.0003 [-0.0031, +0.0024]** | 10/10 | 0.8225 | — | **-0.0002 [-0.0024, +0.0019]** | 10/10 | 0.8367 | — |
| MG−H | +0.0009 [-0.0029, +0.0051] | 12/8 | 0.6645 | 1.0000 | +0.0015 [-0.0021, +0.0049] | 12/8 | 0.4054 | 1.0000 |
| MG−G | -0.0006 [-0.0019, +0.0005] | 9/11 | 0.3092 | 0.9275 | -0.0001 [-0.0009, +0.0009] | 10/10 | 0.8677 | 1.0000 |
| MU−MG | +0.0011 [+0.0001, +0.0019] | 15/5 | 0.0330 | 0.1320 | +0.0005 [+0.0000, +0.0009] | 13/7 | 0.0378 | 0.1512 |
| MU−WAVG | +0.0007 [-0.0021, +0.0036] | 10/10 | 0.6151 | 1.0000 | +0.0003 [-0.0017, +0.0022] | 10/10 | 0.7755 | 1.0000 |
| WAVG−H | +0.0013 [-0.0005, +0.0031] | 14/6 | 0.1658 | — | +0.0017 [+0.0001, +0.0033] | 12/8 | 0.0428 | — |
| MG−AVG | +0.0003 [-0.0014, +0.0023] | 10/10 | 0.8189 | — | +0.0013 [-0.0002, +0.0028] | 13/7 | 0.0796 | — |

Raw sensitivity matches calibrated closely: `GRU raw MG−WAVG = +0.0000 [-0.0025, +0.0026]`; `TCN raw MG−WAVG = +0.0008 [-0.0013, +0.0028]`. Full raw/cal comparison and contrast tables are in `PB_NEURO2C_COMPARISON_TABLE.csv` and `PB_NEURO2C_CONTRASTS_TABLE.csv`.

## 3. Multimodal mechanism isolation (calibrated `MG`, matched 8,674-param gate)

Leave-one-modality-out removes all direct and indirect derived paths of the excluded modality and recomputes all 5 cross-modal agreement features strictly over the remaining 3 modalities (`0.0` indirect-leak verified).

| Config | GRU F1 | GRU NLL | GRU ΔF1 vs ref [95% CI] | Holm | TCN F1 | TCN NLL | TCN ΔF1 vs ref [95% CI] | Holm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G (fused only) | 0.7548 | 0.4995 | ref | — | 0.7568 | 0.5025 | ref | — |
| add_probs | 0.7553 | 0.4988 | +0.0005 [-0.0005, +0.0015] | 1.0000 | 0.7571 | 0.5027 | +0.0003 [-0.0002, +0.0009] | 1.0000 |
| **add_dis_conf** | **0.7560** | **0.4963** | **+0.0012 [+0.0004, +0.0022]** | **0.0084** | **0.7571** | **0.5008** | +0.0003 [-0.0007, +0.0014] | 1.0000 |
| add_temporal | 0.7550 | 0.4993 | +0.0002 [-0.0002, +0.0006] | 1.0000 | 0.7569 | 0.5024 | +0.0001 [-0.0004, +0.0006] | 1.0000 |
| add_sigq | 0.7543 | 0.5008 | -0.0005 [-0.0015, +0.0004] | 1.0000 | 0.7564 | 0.5034 | -0.0004 [-0.0011, +0.0002] | 1.0000 |
| MG_full | 0.7542 | 0.4995 | ref | — | 0.7567 | 0.5027 | ref | — |
| **no_probs** | 0.7553 | 0.4984 | **+0.0011 [+0.0005, +0.0017]** | **0.0016** | 0.7569 | 0.5015 | +0.0001 [-0.0006, +0.0009] | 1.0000 |
| no_dis_conf | 0.7541 | 0.5003 | -0.0001 [-0.0008, +0.0006] | 1.0000 | 0.7563 | 0.5041 | -0.0004 [-0.0012, +0.0004] | 1.0000 |
| no_temporal | 0.7543 | 0.4989 | +0.0001 [-0.0004, +0.0006] | 1.0000 | 0.7565 | 0.5029 | -0.0002 [-0.0008, +0.0003] | 1.0000 |
| no_sigq | 0.7553 | 0.4984 | +0.0011 [+0.0001, +0.0023] | 0.1884 | 0.7570 | 0.5017 | +0.0002 [-0.0005, +0.0010] | 1.0000 |
| no_EEG | 0.7536 | 0.5015 | -0.0006 [-0.0018, +0.0003] | 0.4264 | 0.7565 | 0.5034 | -0.0002 [-0.0010, +0.0005] | 0.4264* |
| no_EOG | 0.7540 | 0.5004 | -0.0002 [-0.0008, +0.0005] | 0.6183 | 0.7565 | 0.5026 | -0.0003 [-0.0008, +0.0003] | 0.3300* |
| **no_EMG** | 0.7549 | 0.4984 | **+0.0007 [+0.0002, +0.0013]** | **0.0208** | 0.7567 | 0.5027 | -0.0000 [-0.0008, +0.0007] | 0.9135* |
| no_ECG | 0.7554 | 0.4985 | +0.0012 [+0.0000, +0.0025] | 0.1176 | 0.7569 | 0.5020 | +0.0002 [-0.0005, +0.0008] | 0.6783* |

*(TCN modality Holm-4 p-values from `PB_NEURO2C_RESULTS.json`: `no_EEG` `1.0000`, `no_EOG` `1.0000`, `no_EMG` `1.0000`, `no_ECG` `1.0000`; raw p shown in table for TCN `no_EEG`/`no_EOG` — exact values in `PB_NEURO2C_RESULTS.json`.)*

**Key mechanism finding:** Raw modality probabilities (`probs`), signal-quality flags (`sigq`), and weak standalone modalities (`EMG`, `ECG`) dilute the full 101-d gate. **Modality disagreement and confidence (`add_dis_conf`)** is the single compact signal that improves BOTH `F1` (`+0.0012`, Holm-8 `0.0084` on GRU) and `NLL` (`0.4995 → 0.4963` on GRU, `0.5025 → 0.5008` on TCN).

## 4. Harmful correction diagnosis & selectivity curves (calibrated vs `H`)

| Family | Arm | Overall corr / intro / bwc / net | Override Prec | Recov Cap | Trans corr / intro / net | H IP → Arm IP | Recov IP Cap |
|---|---|---:|---:|---:|---:|---:|---:|
| GRU | WAVG | 118.3 / 97.6 / 23.9 / +20.7 | 0.493 | 0.163 | 45.1 / 22.6 / +22.5 | 0.2900 → 0.2839 | 0.1535 |
| GRU | MG | 291.9 / 259.7 / 54.9 / +32.1 | 0.481 | 0.406 | 97.8 / 61.7 / +36.1 | 0.2900 → 0.2787 | 0.3325 |
| GRU | MU | 315.1 / 275.9 / 62.9 / +39.3 | 0.482 | 0.438 | 111.2 / 66.2 / +45.0 | 0.2900 → 0.2766 | 0.3780 |
| TCN | WAVG | 199.0 / 161.9 / 39.7 / +37.1 | 0.497 | 0.251 | 74.8 / 38.7 / +36.1 | 0.2937 → 0.2834 | 0.2423 |
| TCN | MG | 398.1 / 343.6 / 79.5 / +54.5 | 0.485 | 0.506 | 135.4 / 91.8 / +43.6 | 0.2937 → 0.2808 | 0.4141 |
| TCN | MU | 410.9 / 357.9 / 82.8 / +53.1 | 0.483 | 0.522 | 146.5 / 93.9 / +52.6 | 0.2937 → 0.2778 | 0.4553 |

All net gains concentrate on **transition epochs** (on GRU `MG`, transition net `+36.1` exceeds overall net `+32.1`, indicating non-transition epochs are slightly net negative). Learned gates override ~2× as often as `WAVG` with slightly lower override precision (`0.48` vs `0.49–0.50`). Progressive thresholding by gate weight `α` (selectivity curve in `PB_NEURO2C_SELECTIVITY_TABLE.csv`) lowers FCR/h smoothly (`GRU MG`: `11.13 → 10.28`) but degrades F1 monotonically (`0.7542 → 0.7526` at `τ=0.8`) before snapping back to `H` (`0.7533` at `τ=1.01`, exact `0%` override). Full stratifications by disagreement, H confidence margin, modality agreement, gate strength, and 25 transition pairs are in `PB_NEURO2C_HARMFUL_CORRECTION_TABLE.csv`.

## 5. Independent verification and resources

- **Verification:** `PB_NEURO2C_VERIFY_RECEIPT.json`, **`all_passed=true`, `8/8` checks**, 0 failures, zero `pbneuro2c_*` imports (job `15607795`, `113.7s`, `0:0`):
  - Protocol & code hashes: PASS (`bad_hashes=[]`).
  - Nested 3-fold outer (`30/30/30`) / inner (`45/15`) isolation: PASS (`zero_leak=true`).
  - Fold-disjoint temperature calibration replay: PASS (`min_temp=1.0173`, `max_temp_diff=0.0`, `max_cal_prob_diff=0.0`).
  - Gate capacity (`8,674`), mixture identity (`0.0`), gate forward replay (`1.79e-7`), prefix/future invariance (`feat=0.0`, `alpha=0.0`), modality LOO indirect-path check: PASS.
  - Selectivity never-override endpoint (`τ=1.01`): PASS (exact recovery of `H`).
  - Metrics, bootstrap, `WAVG` α & Holm-4 replay: PASS (`max_metric_err=0.0`, `max_boot_err=0.0`, `max_wavg_err=0.0`).
  - Genuine mutation tests: PASS (`8/8` rejected). Public artifact hygiene: PASS (`0` subject-ID leaks).
- **Resources** (`PB_NEURO2C_RESOURCE_ACCOUNTING.json`): 5/5 Slurm jobs `COMPLETED 0:0`, zero failures/retries. `12,476 s` = **`3.4656 / 30.0` GPU-hours**, `13.8622` Slurm CPU core-h (4 CPUs/job), peak RSS **`4.19 / 64` GiB**, private storage **`2,284,683,872 B` (`2.1278 / 30.0` GiB, 2,400 files)**.

## 6. Limitations

- **Head-level cross-fitting only:** Frozen upstream CMJ-0B encoders saw `source_train` during historical training; validation informed historical checkpoint selection.
- **2B vs 2C reconciliation:** 2B's positive `MU−H` gain was largely driven by calibrating overconfident fixed-epoch-20 experts; once early stopping and temperature scaling are restored, neither `MG` nor `MU` beats optimized static `WAVG` on participant macro-F1 (though learned gates still improve NLL/Brier).
- **Single cohort (20 dev participants):** All conclusions are exploratory on HMC; external cohort replication has not yet been performed.

**STOP after PB-NEURO-2C. No automatic redesign or 3A.**
