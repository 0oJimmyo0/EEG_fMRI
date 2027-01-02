# PB-NEURO-2B Report — Multimodal Evidence-Conditioned Temporal Correction

**Classification:** `PB-NEURO-2B COMPLETE_VERIFIED — PRIMARY MU−H POSITIVE ON GRU (+0.0050) AND TCN (+0.0108); MULTIMODAL CONDITIONING (MU−U) SUPPORTED; UTILITY AND TRANSITION AUXILIARY EFFECTS MIXED/NULL`

- **Base HEAD:** `3aefc745a147ea8f9478b615b8e0dc3278d295cb` (`codex/acmmm-robust-fusion`).
- **Pre-execution freeze commit:** `ea40a33dd70c8fc5e514287763830359691146e6`; protocol `PB_NEURO2B_PROTOCOL_FROZEN.json` SHA-256 `64971f6b93a9ad9ba1968fe3ad9b6031706887bb9b61a5fd67337f01d3611013` (`PB_NEURO2B_PROTOCOL_FREEZE_VERIFICATION.json`).
- **Scope:** full nonsealed HMC cohort `90/20/20` (117,227 epochs; 21 sealed subjects untouched); reused 1A frozen 128-D branch embeddings, historical checkpoints `[2027,2028,2029]`, paired seeds `[42,1027,3407,67,666]` (15 runs/arm). No encoder retraining, acquisition, installs, or sealed access. Historical outputs preserved.
- **Important disclosure (head-level cross-fitting only):** Frozen upstream CMJ-0B encoders saw the 90 `source_train` participants during historical training, and validation informed historical checkpoint selection. Cross-fitting is strictly at the downstream expert-head and standardization level.

## 1. Recoverable error analysis (existing 1A/1B predictions, dev_test 20 participants, 18,287 epochs)

Oracle hard-switch retains `H` on ties (switches to `C` only when `C` is correct and `H` is wrong). Values are mean per run across 15 seed×checkpoint runs; participant macro-F1/accuracy use paired participant bootstrap.

| Pair (C vs H) | H F1 | C F1 | Oracle F1 | Oracle−H ΔF1 | Oracle Acc | Both OK | C-only OK | H-only OK | Both Wrong | Disagree | Trans Err | Rec IP | Other Rec | Unrec IP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP vs GRU | 0.7533 | 0.7393 | 0.8005 | +0.0473 | 0.8364 | 13,617.6 | 712.4 | 920.2 | 3,036.8 | 1,818.8 | 1,303.5 | 206.3 | 66.6 | 711.7 |
| MLP vs TCN | 0.7552 | 0.7393 | 0.8062 | +0.0509 | 0.8397 | 13,548.2 | 781.8 | 975.7 | 2,981.3 | 1,948.3 | 1,306.4 | 223.1 | 76.5 | 706.3 |
| legacy vs GRU | 0.7533 | 0.7465 | 0.8090 | +0.0557 | 0.8439 | 13,636.3 | 841.3 | 901.5 | 2,907.9 | 1,930.8 | 1,303.5 | 213.9 | 75.3 | 704.1 |
| legacy vs TCN | 0.7552 | 0.7465 | 0.8128 | +0.0576 | 0.8461 | 13,587.6 | 890.1 | 936.3 | 2,873.0 | 2,020.1 | 1,306.4 | 228.7 | 79.5 | 700.7 |

Full breakdowns by stage (`W, N1, N2, N3, R`), stability (`stable`, `transition`, `other_boundary`), and all 25 ordered transition pairs are in `PB_NEURO2B_RECOVERABLE_RESULTS.json` and `PB_NEURO2B_RECOVERABLE_{STAGE,STABILITY,TRANSITION}_TABLE.csv`.

## 2. Cross-fitted experts & correction setup

- **Symmetric 3-fold participant cross-fitting** within 90 `source_train` participants (`PCG64(20270202)`, 30/30/30, disjoint, zero val/dev/sealed leakage).
- **Fold-local standardization** (float64 mean/std, ddof=0, std floor `1e-6`) computed strictly on the 60 in-fold training participants.
- **Fixed schedules (no held-out-fold selection):** `MLP`/`GRU`/`TCN` trained 20 epochs (`AdamW lr=1e-3 wd=1e-4 bs=256`); four independent linear modality heads (`EEG/EOG/EMG/ECG`, `128→5`) trained 30 epochs (`AdamW lr=1e-3 wd=1e-4 bs=512`). Full-source refit uses identical schedules for `validation` and `dev_test` inference.
- **Matched-capacity correction gate:** `101 → 64 → 32` shared trunk with `gate_head(1)` and `bnd_head(1)` (**8,674 parameters** across every learned arm; multimodal block `[36:101]` zero-masked for `BND/G/U`). Mixture output `p = (1−α)pH + αpC`, no feedback into frozen experts, no labels or future observations at inference.
- **Observable signal-quality indicators** (from existing HDF5 cache + header ranges): per-modality discontinuity flag, max high-clipping flag, max clipped fraction, and bounded `log1p(max_jump_ratio)/5`.

## 3. Main comparison (dev_test 20 participants, 18,287 epochs, 15 paired runs)

### 3.1 GRU family (primary)

| Arm | Selected `(λ_u, λ_b)` | Primary F1 [95% CI] | NLL | Stable Acc | Trans Acc | Exact Rec | ±1 Rec | FCR/h | Run1 Rec | Run2 Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H | — | 0.7527 [0.7238, 0.7792] | 0.7971 | 0.8646 | 0.6060 | 0.3521 | 0.5348 | 10.86 | 0.5366 | 0.5616 |
| C | — | 0.7366 [0.7084, 0.7634] | 0.7078 | 0.8463 | 0.6224 | 0.3852 | 0.5837 | 15.64 | 0.5530 | 0.5608 |
| AVG | — | 0.7557 [0.7272, 0.7823] | 0.6368 | 0.8647 | 0.6240 | 0.3772 | 0.5632 | 12.11 | 0.5508 | 0.5720 |
| CONF | — | 0.7551 [0.7267, 0.7815] | 0.8539 | 0.8650 | 0.6228 | 0.3760 | 0.5611 | 12.08 | 0.5488 | 0.5700 |
| BND | (0.0, 0.1) | 0.7551 [0.7262, 0.7820] | 0.6291 | 0.8672 | 0.6175 | 0.3696 | 0.5559 | 11.64 | 0.5420 | 0.5693 |
| G | (0.0, 0.0) | 0.7553 [0.7263, 0.7824] | 0.6286 | 0.8679 | 0.6163 | 0.3683 | 0.5543 | 11.52 | 0.5420 | 0.5678 |
| U | (0.1, 0.0) | 0.7555 [0.7268, 0.7823] | 0.6336 | 0.8671 | 0.6191 | 0.3716 | 0.5569 | 11.63 | 0.5452 | 0.5703 |
| MG | (0.0, 0.0) | 0.7569 [0.7286, 0.7837] | 0.6269 | 0.8697 | 0.6213 | 0.3723 | 0.5602 | 11.70 | 0.5448 | 0.5711 |
| **MU** | (0.1, 0.0) | **0.7577 [0.7295, 0.7844]** | 0.6306 | 0.8693 | 0.6227 | 0.3743 | 0.5610 | 11.61 | 0.5455 | 0.5750 |
| MU+B | (0.25, 0.1) | 0.7573 [0.7289, 0.7841] | 0.6320 | 0.8686 | 0.6245 | 0.3759 | 0.5631 | 11.78 | 0.5483 | 0.5735 |

### 3.2 TCN family (replication)

| Arm | Selected `(λ_u, λ_b)` | Primary F1 [95% CI] | NLL | Stable Acc | Trans Acc | Exact Rec | ±1 Rec | FCR/h | Run1 Rec | Run2 Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H | — | 0.7467 [0.7222, 0.7702] | 1.3341 | 0.8617 | 0.5928 | 0.3394 | 0.5393 | 12.60 | 0.5220 | 0.5492 |
| C | — | 0.7366 [0.7084, 0.7634] | 0.7078 | 0.8463 | 0.6224 | 0.3852 | 0.5837 | 15.64 | 0.5530 | 0.5608 |
| AVG | — | 0.7535 [0.7282, 0.7778] | 0.6922 | 0.8659 | 0.6108 | 0.3606 | 0.5551 | 12.41 | 0.5375 | 0.5589 |
| CONF | — | 0.7530 [0.7278, 0.7771] | 1.3246 | 0.8661 | 0.6092 | 0.3593 | 0.5536 | 12.46 | 0.5355 | 0.5575 |
| BND | (0.0, 0.25) | 0.7540 [0.7271, 0.7795] | 0.6598 | 0.8685 | 0.6111 | 0.3622 | 0.5513 | 11.86 | 0.5328 | 0.5619 |
| G | (0.0, 0.0) | 0.7539 [0.7268, 0.7796] | 0.6582 | 0.8692 | 0.6091 | 0.3583 | 0.5471 | 11.66 | 0.5312 | 0.5604 |
| U | (0.5, 0.0) | 0.7543 [0.7280, 0.7796] | 0.6875 | 0.8679 | 0.6130 | 0.3639 | 0.5556 | 11.98 | 0.5377 | 0.5619 |
| **MG** | (0.0, 0.0) | **0.7580 [0.7318, 0.7829]** | 0.6567 | 0.8716 | 0.6176 | 0.3662 | 0.5571 | 11.78 | 0.5368 | 0.5655 |
| MU | (0.1, 0.0) | 0.7575 [0.7313, 0.7825] | 0.6764 | 0.8704 | 0.6190 | 0.3674 | 0.5588 | 11.94 | 0.5390 | 0.5676 |
| MU+B | (0.25, 0.25) | 0.7569 [0.7306, 0.7821] | 0.6812 | 0.8702 | 0.6179 | 0.3670 | 0.5586 | 11.98 | 0.5380 | 0.5660 |

## 4. Primary and mechanism contrasts (paired participant bootstrap, 10,000 draws)

Holm-Bonferroni adjustment is applied across the four predeclared mechanism contrasts (`MU−U`, `MU−MG`, `U−G`, `MU+B−MU`) within each family.

| Contrast | GRU ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 p | TCN ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MU−H (primary)** | **+0.0050 [+0.0002, +0.0095]** | 13/7 | 0.0418 | — | **+0.0108 [+0.0052, +0.0158]** | 16/4 | 0.0002 | — |
| MU−U (multimodal) | +0.0022 [+0.0001, +0.0042] | 17/3 | 0.0392 | 0.1176 | +0.0032 [+0.0007, +0.0061] | 14/6 | 0.0096 | **0.0384** |
| MU−MG (utility) | +0.0008 [+0.0002, +0.0014] | 14/6 | 0.0052 | **0.0208** | -0.0005 [-0.0013, +0.0002] | 5/15 | 0.1364 | 0.2728 |
| U−G (utility, fused) | +0.0002 [-0.0005, +0.0010] | 10/10 | 0.5613 | 0.9671 | +0.0005 [-0.0007, +0.0017] | 12/8 | 0.4468 | 0.4468 |
| MU+B−MU (boundary) | -0.0004 [-0.0014, +0.0005] | 11/9 | 0.4836 | 0.9671 | -0.0006 [-0.0012, -0.0000] | 8/12 | 0.0356 | 0.1068 |
| MU−AVG | +0.0020 [-0.0003, +0.0040] | 17/3 | 0.0840 | — | +0.0040 [+0.0012, +0.0067] | 16/4 | 0.0076 | — |
| MU−CONF | +0.0026 [-0.0001, +0.0049] | 17/3 | 0.0584 | — | +0.0045 [+0.0016, +0.0072] | 16/4 | 0.0032 | — |
| MU−C | +0.0211 [+0.0152, +0.0275] | 19/1 | 0.0002 | — | +0.0209 [+0.0153, +0.0266] | 20/0 | 0.0002 | — |
| MU−BND | +0.0026 [+0.0006, +0.0048] | 16/4 | 0.0072 | — | +0.0035 [+0.0011, +0.0064] | 16/4 | 0.0004 | — |
| MG−H | +0.0042 [-0.0006, +0.0088] | 14/6 | 0.0852 | — | +0.0113 [+0.0055, +0.0167] | 16/4 | 0.0004 | — |

## 5. Error correction decomposition (MU vs H, mean per run)

| Family | Scope | Corrected | Introduced | Net | Recov Capture | Override Prec | Override Rate | H IP Rate | Rem IP Rate | Recov IP Cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | overall | 503.5 | 386.2 | +117.3 | 0.5654 | 0.5142 | 0.0535 | — | — | — |
| GRU | stable | 269.6 | 213.9 | +55.7 | 0.6184 | 0.5211 | 0.0390 | — | — | — |
| GRU | transition | 158.1 | 106.3 | +51.7 | 0.4930 | 0.5235 | 0.0954 | 0.2886 | 0.2719 | 0.4707 |
| TCN | overall | 682.6 | 484.7 | +197.9 | 0.6420 | 0.5230 | 0.0714 | — | — | — |
| TCN | stable | 374.6 | 261.1 | +113.5 | 0.7049 | 0.5418 | 0.0522 | — | — | — |
| TCN | transition | 214.3 | 138.5 | +75.7 | 0.5638 | 0.5266 | 0.1286 | 0.2970 | 0.2743 | 0.5288 |

Mean gate weight `α` for `MU`: GRU stable `0.5002` / transition `0.5091` (`>0.5`: `0.494` / `0.537`); TCN stable `0.5316` / transition `0.5853` (`>0.5`: `0.634` / `0.778`).

## 6. 1B Operating-curve evaluation (representative target `3.7810` changes/h)

Validation-selected hysteresis δ per arm/run/target across all 5 frozen 1B targets (`2.474, 3.151, 3.781, 4.895, 5.815`). Full 100-row table in `PB_NEURO2B_OPERATING_TABLE.csv`.

| Arm | GRU valCov | GRU devFCR | GRU res | GRU F1 | GRU exR | GRU ±1R | TCN valCov | TCN devFCR | TCN res | TCN F1 | TCN exR | TCN ±1R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H | 1.00 | 3.881 | +0.100 | 0.7243 | 0.1749 | 0.2904 | 0.00 | 5.377 | +1.596 | 0.7365 | 0.2082 | 0.3456 |
| AVG | 1.00 | 4.039 | +0.258 | 0.7261 | 0.1899 | 0.2989 | 1.00 | 3.998 | +0.217 | 0.7228 | 0.1764 | 0.2831 |
| CONF | 0.40 | 3.614 | -0.167 | 0.7139 | 0.1600 | 0.2636 | 0.00 | 5.803 | +2.022 | 0.7409 | 0.2254 | 0.3659 |
| G | 1.00 | 4.010 | +0.229 | 0.7269 | 0.1894 | 0.2986 | 1.00 | 3.963 | +0.182 | 0.7204 | 0.1773 | 0.2799 |
| U | 1.00 | 4.058 | +0.277 | 0.7274 | 0.1919 | 0.3013 | 1.00 | 4.029 | +0.248 | 0.7241 | 0.1787 | 0.2853 |
| MG | 1.00 | 4.088 | +0.307 | 0.7285 | 0.1915 | 0.3025 | 1.00 | 3.960 | +0.179 | 0.7251 | 0.1790 | 0.2832 |
| **MU** | 1.00 | 4.109 | +0.328 | **0.7297** | **0.1941** | **0.3060** | 1.00 | 3.930 | +0.149 | 0.7245 | 0.1773 | 0.2820 |
| MU+B | 1.00 | 4.110 | +0.329 | 0.7293 | 0.1938 | 0.3048 | 0.93 | 3.958 | +0.177 | 0.7232 | 0.1762 | 0.2808 |

Dev realized FCR consistently shifts above validation targets (+0.10 to +0.33 changes/h for learned gates; up to +2.02 for uncalibrated `TCN`/`CONF` which lack validation coverage within 0.25). Exact FCR matching is **not** claimed.

## 7. Independent verification, failure record, and resources

- **Verification receipt:** `PB_NEURO2B_VERIFY_RECEIPT.json`, **`all_passed=true`, `9/9` checks**, 0 failures, zero `pbneuro2b_*` imports (`pbneuro2b_verify.py`, job `15607671`, 141s, 0:0).
  - Protocol & code hashes: PASS (`bad_hashes=[]`).
  - Symmetric 3-fold isolation: PASS (`[30, 30, 30]`, zero leakage).
  - OOF provenance, fold-local std & expert replay (15 bundles): PASS (`max_std_diff=0.0`, `max_expert_prob_diff=4.05e-6`).
  - Gate capacity (`8,674` params), mixture identity (`0.0`), gate forward replay (`1.79e-7`), prefix/future perturbation (`feat=0.0`, `alpha=0.0`): PASS.
  - Utility target exact: PASS. Validation selection replay: PASS.
  - Metrics, bootstrap, Holm-4 & 1B operating-point replay: PASS (`max_metric_err=0.0`, `max_boot_err=0.0`, `max_op_err=0.0`).
  - Genuine mutation tests: PASS (`6/6` rejected). Public artifact hygiene: PASS (`0` subject ID leaks).
- **Failure & repair note:** `pbneuro2b_tr` job `15607032` completed all 570 gate trainings, selection, evaluation, operating curves, `PB_NEURO2B_RESULTS.json`, `COMPARISON_TABLE.csv`, `MECHANISM_TABLE.csv`, and all private artifacts before exiting `1:0` in `csv.DictWriter` on `ERROR_CORRECTION_TABLE.csv` (transition rows carry persistence keys absent from overall/stable rows). Frozen scripts were NOT modified; standalone `pbneuro2b_export_tables.py` exported the remaining two CSVs from `PB_NEURO2B_RESULTS.json` with zero recomputation (`PB_NEURO2B_FAILURE_AND_REPAIR_NOTE.json`).
- **Resources** (`PB_NEURO2B_RESOURCE_ACCOUNTING.json`): `batch_gpu`/`neurogroup_acc`, max 2 A6000s, `7,742 s` = **`2.1506 / 20.0` GPU-hours**, `8.6022` Slurm CPU core-h (4 CPUs/job), peak RSS **`2.58 / 64` GiB**, private storage **`609,901,592 B` (`0.568 / 25` GiB, 826 files)**. Zero downloads, installs, encoder retraining, or sealed access.

## 8. Limitations

- **Head-level cross-fitting only:** Frozen upstream CMJ-0B encoders saw `source_train` during historical training; validation informed historical checkpoint selection.
- **Fixed-epoch expert calibration:** Refit `GRU`/`TCN` experts used fixed epoch 20 (no early stopping), giving worse NLL (`0.7971`/`1.3341`) than 1B early-stopped experts (`0.6257`/`0.6994`). Part of `MU−H` reflects probability calibration/averaging (also captured partially by `AVG`), though multimodal conditioning (`MU−U`) and `MU−AVG` remain positive.
- **Mixed auxiliary effects:** Signed-utility regression (`MU−MG`) is small positive on GRU (`+0.0008`, Holm-4 `0.0208`) and null/negative on TCN (`-0.0005`, Holm-4 `0.2728`), and modestly worsens NLL on both families. Boundary auxiliary (`MU+B−MU`) is null/slightly negative on both families.
- **Single cohort, 20 dev participants:** Uncertainty is participant-bootstrap only; no external replication yet.
- **Operating-point mismatch:** Validation-selected hysteresis deltas drift upward on dev_test; exact FCR matching is not claimed.

## 9. Stop state

STOP after PB-NEURO-2B. No automatic redesign or unauthorized downstream experiments executed.
