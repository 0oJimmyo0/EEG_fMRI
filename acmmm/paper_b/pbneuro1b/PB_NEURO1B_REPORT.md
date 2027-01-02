# PB-NEURO-1B Report — Temporal Evidence Characterization and Strong Causal Baselines

**Classification:** `PB-NEURO-1B COMPLETE_VERIFIED — PRIMARY MECHANISM AND PRIMARY BASELINE CONTRASTS BOTH INCLUDE ZERO`

- **Base HEAD:** `7aeb965a443321071ff0165df9eec84398e270e5`; protocol `PB_NEURO1B_PROTOCOL_FROZEN.json` SHA `aa597672432d8f6ef42a8aff581117e41999ee001ed73fd24c1db4ca5c5444a9`; pre-execution freeze commit `afe86d8...` (receipt `PB_NEURO1B_PROTOCOL_FREEZE_VERIFICATION.json` / `..._V1.json`); TCN repair re-freeze commit `f64c774...` before any dev scoring (receipt `PB_NEURO1B_PROTOCOL_FREEZE_VERIFICATION_V2.json`).
- **Scope:** reused 1A frozen embeddings and 1A arms on full nonsealed HMC 90/20/20 (117,227 epochs; 3 historical checkpoints `[2027,2028,2029]`; paired seeds `[42,1027,3407,67,666]`; 15 runs/arm). No encoder retraining, no acquisition/installs/external data, 21 sealed subjects untouched, all historical outputs preserved.
- **Protocol commit:** frozen implementation includes 40 new linear readouts (Task1 10 + Task2 30), neural baselines/control, source-only Markov filter, selection/evaluation/operating scripts, inference-cost script and independent verifier. Task1+Task2 trained 600 runs; neural+MLP 60 runs; Markov 15 deterministic runs. All dev scoring used validation-frozen settings only.

## 1. Historical modality attribution (Task 1)

All arms use fixed padded 1552-d linear readouts with fixed modality masks; excluded modality summaries **and** count/mask availability slots are zero in every feature path (current modalities always available). Add-one = single history modality − no history; leave-one-out = all-except-modality − all history.

| Arm | Primary F1 | NLL | W | N1 | N2 | N3 | R | Stable acc | Transition acc | Exact recall | ±1 recall | False changes/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1_none | 0.7308 | 0.6322 | 0.7580 | 0.4525 | 0.7917 | 0.8104 | 0.8415 | 0.8465 | 0.6179 | 0.3712 | 0.5607 | 15.0285 |
| T1_EEG | 0.7454 | 0.6062 | 0.7804 | 0.4702 | 0.8012 | 0.8276 | 0.8477 | 0.8613 | 0.5994 | 0.3409 | 0.5193 | 11.8040 |
| T1_EOG | 0.7441 | 0.5971 | 0.7799 | 0.4646 | 0.8021 | 0.8222 | 0.8519 | 0.8602 | 0.6092 | 0.3527 | 0.5316 | 12.1995 |
| T1_EMG | 0.7379 | 0.6179 | 0.7720 | 0.4574 | 0.7963 | 0.8149 | 0.8488 | 0.8522 | 0.6181 | 0.3689 | 0.5564 | 14.0957 |
| T1_ECG | 0.7327 | 0.6404 | 0.7723 | 0.4516 | 0.7922 | 0.8163 | 0.8314 | 0.8469 | 0.6168 | 0.3727 | 0.5611 | 14.5907 |
| T1_all | 0.7467 | 0.6160 | 0.7856 | 0.4681 | 0.7995 | 0.8297 | 0.8505 | 0.8618 | 0.5976 | 0.3341 | 0.5101 | 11.0488 |
| T1_noEEG | 0.7440 | 0.6188 | 0.7842 | 0.4657 | 0.7984 | 0.8263 | 0.8454 | 0.8589 | 0.6067 | 0.3503 | 0.5314 | 12.0873 |
| T1_noEOG | 0.7453 | 0.6179 | 0.7847 | 0.4678 | 0.7970 | 0.8295 | 0.8473 | 0.8599 | 0.5995 | 0.3394 | 0.5174 | 11.5560 |
| T1_noEMG | 0.7472 | 0.6091 | 0.7887 | 0.4682 | 0.8009 | 0.8303 | 0.8478 | 0.8627 | 0.5984 | 0.3369 | 0.5175 | 11.2288 |
| T1_noECG | 0.7504 | 0.5963 | 0.7852 | 0.4758 | 0.8026 | 0.8263 | 0.8622 | 0.8652 | 0.6012 | 0.3393 | 0.5136 | 10.9883 |

| Attribution contrast | Δ primary F1 [95% CI] | raw p | Holm p | Δ NLL [95% CI] | Δ stable acc [95% CI] | Δ transition acc [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| add_one_ECG_minus_none | +0.0019 [-0.0024, +0.0057] | 0.3442 | 1.0000 | +0.0082 [-0.0039, +0.0208] | +0.0003 [-0.0039, +0.0041] | -0.0011 [-0.0078, +0.0053] |
| add_one_EEG_minus_none | +0.0146 [+0.0087, +0.0211] | 0.0002 | 0.0016 | -0.0260 [-0.0426, -0.0101] | +0.0148 [+0.0104, +0.0192] | -0.0185 [-0.0268, -0.0100] |
| add_one_EMG_minus_none | +0.0071 [+0.0035, +0.0114] | 0.0002 | 0.0016 | -0.0142 [-0.0294, -0.0027] | +0.0057 [+0.0026, +0.0091] | +0.0002 [-0.0054, +0.0074] |
| add_one_EOG_minus_none | +0.0133 [+0.0061, +0.0216] | 0.0004 | 0.0024 | -0.0351 [-0.0624, -0.0140] | +0.0137 [+0.0076, +0.0201] | -0.0088 [-0.0201, +0.0044] |
| leave_out_noECG_minus_all | +0.0037 [+0.0010, +0.0070] | 0.0040 | 0.0200 | -0.0197 [-0.0331, -0.0091] | +0.0034 [+0.0000, +0.0073] | +0.0036 [+0.0003, +0.0074] |
| leave_out_noEEG_minus_all | -0.0027 [-0.0088, +0.0034] | 0.3688 | 1.0000 | +0.0029 [-0.0171, +0.0182] | -0.0029 [-0.0063, +0.0013] | +0.0090 [+0.0014, +0.0171] |
| leave_out_noEMG_minus_all | +0.0005 [-0.0021, +0.0034] | 0.7581 | 1.0000 | -0.0069 [-0.0129, -0.0010] | +0.0009 [-0.0010, +0.0027] | +0.0008 [-0.0022, +0.0038] |
| leave_out_noEOG_minus_all | -0.0015 [-0.0048, +0.0016] | 0.3570 | 1.0000 | +0.0019 [-0.0091, +0.0140] | -0.0019 [-0.0054, +0.0015] | +0.0019 [-0.0013, +0.0050] |

**Primary mechanism contrast T1_all − T1_EEG:** primary F1 +0.0013 [-0.0028, +0.0055]; NLL +0.0098 [-0.0012, +0.0209]; stable acc +0.0005; transition acc -0.0017; exact recall -0.0068 CI [-0.0132, -0.0004]; ±1 recall -0.0092; false changes/h -0.7552.

Holm-Bonferroni over the 8 attribution contrasts on primary F1 rejected add-one EEG, EOG and EMG and leave-out noECG; add-one ECG and the other leave-one-out contrasts were not supported. Leaving out ECG increased F1 (+0.0037) and lowered NLL (−0.0197), indicating the fixed unit-weight all-history readout is slightly harmed by ECG history despite its low standalone add-one effect.

## 2. Temporal range (Task 2)

Cumulative past-only means over lags `1..K` with identical 1552-d padded layout (band0 summary slot, band1 zero; availability in band0 slots). K=0 is current-only (`T1_none`). Common support = dev epochs with 32 contiguous available predecessors in all four modalities (14,646/18,287 epochs, 80.1%; all 20 participants have ≥249 such epochs).

| K | Joint F1 | Joint NLL | ΔF1 vs K0 [95% CI] | ΔNLL vs K0 [95% CI] | Incremental ΔF1 vs prev K [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.7308 | 0.6322 | — | — | — |
| 1 | 0.7440 | 0.6188 | +0.0132 [+0.0081, +0.0192] | -0.0133 [-0.0249, -0.0023] | +0.0132 [+0.0081, +0.0192] |
| 2 | 0.7436 | 0.6127 | +0.0128 [+0.0079, +0.0184] | -0.0195 [-0.0327, -0.0067] | -0.0004 [-0.0028, +0.0018] |
| 4 | 0.7439 | 0.6160 | +0.0131 [+0.0074, +0.0192] | -0.0162 [-0.0279, -0.0045] | +0.0003 [-0.0014, +0.0017] |
| 8 | 0.7443 | 0.6186 | +0.0135 [+0.0078, +0.0194] | -0.0135 [-0.0280, +0.0003] | +0.0004 [-0.0019, +0.0026] |
| 16 | 0.7448 | 0.6199 | +0.0140 [+0.0078, +0.0208] | -0.0122 [-0.0298, +0.0027] | +0.0005 [-0.0018, +0.0029] |
| 32 | 0.7447 | 0.6184 | +0.0139 [+0.0072, +0.0217] | -0.0138 [-0.0391, +0.0071] | -0.0001 [-0.0028, +0.0026] |

| Modality | K=1 F1 | K=2 F1 | K=4 F1 | K=8 F1 | K=16 F1 | K=32 F1 | K=32 − K=0 F1 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| EEG | 0.7417 | 0.7407 | 0.7422 | 0.7421 | 0.7415 | 0.7421 | +0.0112 [+0.0065, +0.0167] |
| EOG | 0.7394 | 0.7406 | 0.7416 | 0.7420 | 0.7419 | 0.7411 | +0.0102 [+0.0049, +0.0172] |
| EMG | 0.7352 | 0.7358 | 0.7369 | 0.7370 | 0.7372 | 0.7362 | +0.0053 [+0.0028, +0.0083] |
| ECG | 0.7350 | 0.7333 | 0.7337 | 0.7334 | 0.7341 | 0.7335 | +0.0026 [-0.0007, +0.0058] |

**Common-support sensitivity (same 14,646 dev epochs, all 31 K/mode arms):** joint F1 K0=0.7248, K1=0.7332, K2=0.7329, K4=0.7332, K8=0.7338, K16=0.7345, K32=0.7354. K32−K0 joint F1 +0.0106 [+0.0055, +0.0172]; K32−K16 joint F1 +0.0009 [-0.0019, +0.0040]. Individual-modality K32−K0 F1 contrasts: EEG +0.0080; EOG +0.0080; EMG +0.0048; ECG +0.0009. Saturation (joint K32−K16) is null; cumulative-window gains are not described as isolated-lag effects.

## 3. Strong causal baselines (Task 3)

Sequence neural models use identical 33×516 causal inputs (lag32…0 masked standardized branch embeddings + availability bits); Markov uses 1A C current emissions and source-only transition/prior estimates; MLP is current-only capacity control. Params and measured GPU forward latency on 18,287 dev epochs (excluding encoder feature extraction) are reported separately.

| Arm | Params | Val F1 (selection) | Dev F1 [95% CI] | NLL | Stable acc | Transition acc | Exact recall | ±1 recall | False changes/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 0 | n/a | 0.7465 [0.7202, 0.7710] | 0.5624 | 0.8632 | 0.6198 | 0.3670 | 0.5594 | 13.4162 |
| E | 645 | n/a | 0.6944 [0.6691, 0.7203] | 0.5993 | 0.8423 | 0.5738 | 0.3390 | 0.5403 | 18.4442 |
| C | 2565 | n/a | 0.7329 [0.7018, 0.7625] | 0.6295 | 0.8479 | 0.6197 | 0.3732 | 0.5617 | 14.9312 |
| P | 2565 | n/a | 0.7358 [0.7039, 0.7659] | 0.5491 | 0.8577 | 0.5934 | 0.3332 | 0.5061 | 11.9214 |
| H | 3925 | n/a | 0.7471 [0.7174, 0.7752] | 0.5967 | 0.8629 | 0.6004 | 0.3414 | 0.5206 | 11.7248 |
| F | 7765 | n/a | 0.7467 [0.7170, 0.7744] | 0.6160 | 0.8618 | 0.5976 | 0.3341 | 0.5101 | 11.0488 |
| S | 107677 | n/a | 0.7484 [0.7191, 0.7763] | 0.6339 | 0.8651 | 0.6017 | 0.3388 | 0.5220 | 10.8134 |
| M | 107677 | n/a | 0.7527 [0.7266, 0.7776] | 0.6276 | 0.8663 | 0.6054 | 0.3439 | 0.5287 | 10.9428 |
| GRU | 143925 | 0.7520 | 0.7533 [0.7239, 0.7801] | 0.6257 | 0.8691 | 0.6069 | 0.3453 | 0.5273 | 10.2768 |
| TCN | 138165 | 0.7501 | 0.7552 [0.7292, 0.7801] | 0.6994 | 0.8677 | 0.6046 | 0.3491 | 0.5357 | 10.9296 |
| Attention | 130965 | 0.7225 | 0.7281 [0.6991, 0.7558] | 0.6819 | 0.8472 | 0.5973 | 0.3381 | 0.5156 | 12.9391 |
| Markov | 2595 | 0.7285 | 0.7382 [0.7064, 0.7676] | 0.7656 | 0.8687 | 0.5295 | 0.2451 | 0.4027 | 6.6804 |
| MLP | 132613 | 0.7308 | 0.7393 [0.7114, 0.7660] | 0.6569 | 0.8511 | 0.6250 | 0.3842 | 0.5807 | 14.7442 |

Validation-only baseline selection among GRU/TCN/Attention/Markov (MLP control excluded) chose **GRU** (validation F1 0.7520; TCN 0.7501; Attention 0.7225; Markov 0.7285; MLP control 0.7308).

| M − baseline contrast | Δ primary F1 [95% CI] | Pos/Neg | Δ NLL [95% CI] |
|---|---:|---:|---:|
| M − GRU | -0.0006 [-0.0073, +0.0072] | 7/13 | +0.0019 [-0.0271, +0.0275] |
| M − TCN | -0.0026 [-0.0069, +0.0012] | 8/12 | -0.0718 [-0.1070, -0.0428] |
| M − Attention | +0.0246 [+0.0186, +0.0307] | 20/0 | -0.0543 [-0.0841, -0.0240] |
| M − Markov | +0.0144 [+0.0037, +0.0261] | 14/6 | -0.1379 [-0.2019, -0.0835] |
| M − MLP | +0.0133 [+0.0072, +0.0190] | 16/4 | -0.0293 [-0.0602, +0.0040] |
| M − legacy | +0.0062 [-0.0009, +0.0134] | 12/8 | +0.0652 [+0.0357, +0.0969] |
| M − E | +0.0582 [+0.0417, +0.0746] | 19/1 | +0.0284 [-0.0192, +0.0753] |
| M − C | +0.0197 [+0.0122, +0.0282] | 18/2 | -0.0019 [-0.0213, +0.0173] |
| M − P | +0.0169 [+0.0088, +0.0263] | 16/4 | +0.0785 [+0.0281, +0.1529] |
| M − H | +0.0056 [+0.0005, +0.0123] | 16/4 | +0.0310 [+0.0138, +0.0479] |
| M − F | +0.0059 [+0.0010, +0.0122] | 10/10 | +0.0117 [-0.0080, +0.0293] |
| M − S | +0.0043 [-0.0006, +0.0093] | 14/6 | -0.0063 [-0.0186, +0.0064] |

**Primary baseline contrast M − GRU:** primary F1 -0.0006 [-0.0073, +0.0072], 7/13 participants, p=0.8487; NLL +0.0019 [-0.0271, +0.0275]. M has higher false changes/h (+0.666 [+0.256,+1.083]) than GRU. TCN has highest dev F1 (.7552) but was not validation-selected; M beats Attention/Markov/MLP F1 but not GRU or TCN.

Inference cost (params / median forward latency on 18,287 dev epochs, excludes encoder): linear_1552_T1_T2 7765 / 0.20 ms (0.01 µs/epoch); E 645 / 0.04 ms (0.00 µs/epoch); C 2565 / 0.08 ms (0.00 µs/epoch); H 3925 / 0.11 ms (0.01 µs/epoch); F 7765 / 0.20 ms (0.01 µs/epoch); S 107677 / 1.56 ms (0.09 µs/epoch); M 107677 / 1.56 ms (0.09 µs/epoch); P 2565 / 38.42 ms (2.10 µs/epoch); legacy 0 / 0.00 ms (0.00 µs/epoch); GRU 143925 / 15.90 ms (0.87 µs/epoch); TCN 138165 / 43.25 ms (2.37 µs/epoch); Attention 130965 / 17.46 ms (0.95 µs/epoch); MLP 132613 / 0.64 ms (0.03 µs/epoch); Markov 2595 / 171.89 ms (9.40 µs/epoch).

## 4. Stability–responsiveness operating points (Task 4)

Validation hysteresis grid `0.00..0.95` step 0.05 for 15 principal arms; validation overlap `L=2.4736`, `U=6.3474`; 50 retained common candidates; 5 frozen targets `2.474, 3.151, 3.781, 4.895, 5.815`. `0.25` changes/h tolerance defined attainment. Full 75 arm×target rows and curves are in `PB_NEURO1B_OPERATING_RESULTS.json`/`PB_NEURO1B_OPERATING_TABLE.csv`.

Representative frozen target `3.7810` changes/h (all 15 principal arms; validation-selected delta):

| Arm | Val coverage | Dev realized FCR | Dev residual | Primary F1 | Exact recall | ±1 recall | Exact precision | ±1 precision | Missed events | Signed delay | Stable acc | Run1 recall | Run2 recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 1.00 | 3.7753 | -0.0056 | 0.7199 | 0.1622 | 0.2641 | 0.3647 | 0.5915 | 2377.3333 | 0.0553 | 0.8813 | 0.3555 | 0.4725 |
| E | 1.00 | 3.5505 | -0.2305 | 0.6434 | 0.1118 | 0.1880 | 0.3141 | 0.5243 | 2604.7333 | 0.0589 | 0.8686 | 0.2750 | 0.3510 |
| C | 0.87 | 4.4527 | +0.6717 | 0.7115 | 0.1739 | 0.2750 | 0.3506 | 0.5566 | 2333.2667 | 0.0629 | 0.8679 | 0.3734 | 0.4666 |
| P | 0.87 | 4.2088 | +0.4279 | 0.7127 | 0.1443 | 0.2630 | 0.3063 | 0.5616 | 2370.4000 | 0.1423 | 0.8736 | 0.3420 | 0.4603 |
| H | 0.93 | 4.3428 | +0.5618 | 0.7335 | 0.1900 | 0.3005 | 0.3717 | 0.5872 | 2258.6000 | 0.0715 | 0.8745 | 0.3877 | 0.4941 |
| F | 1.00 | 4.4311 | +0.6501 | 0.7321 | 0.1944 | 0.3067 | 0.3724 | 0.5899 | 2232.9333 | 0.0741 | 0.8694 | 0.4042 | 0.4886 |
| S | 1.00 | 4.1759 | +0.3949 | 0.7319 | 0.1914 | 0.3075 | 0.3727 | 0.6013 | 2232.0000 | 0.0847 | 0.8733 | 0.4034 | 0.4916 |
| M | 1.00 | 4.1189 | +0.3379 | 0.7324 | 0.1862 | 0.3013 | 0.3671 | 0.5984 | 2245.2000 | 0.0922 | 0.8721 | 0.4007 | 0.4846 |
| GRU | 1.00 | 4.1421 | +0.3611 | 0.7333 | 0.2018 | 0.3226 | 0.3770 | 0.6101 | 2198.8000 | 0.0961 | 0.8750 | 0.4122 | 0.5075 |
| TCN | 0.93 | 4.0421 | +0.2611 | 0.7348 | 0.1899 | 0.3083 | 0.3719 | 0.6070 | 2235.1333 | 0.1184 | 0.8731 | 0.4002 | 0.5017 |
| Attention | 0.93 | 4.4458 | +0.6648 | 0.6963 | 0.1682 | 0.2655 | 0.3498 | 0.5537 | 2357.0667 | 0.0397 | 0.8554 | 0.3728 | 0.4524 |
| Markov | 1.00 | 3.8654 | +0.0844 | 0.7211 | 0.1581 | 0.2860 | 0.3241 | 0.5987 | 2301.3333 | 0.1257 | 0.8669 | 0.3808 | 0.4890 |
| MLP | 0.87 | 3.9333 | +0.1523 | 0.7057 | 0.1643 | 0.2600 | 0.3611 | 0.5752 | 2389.7333 | 0.0748 | 0.8683 | 0.3671 | 0.4584 |
| T1_all | 1.00 | 4.4311 | +0.6501 | 0.7321 | 0.1944 | 0.3067 | 0.3724 | 0.5899 | 2232.9333 | 0.0741 | 0.8694 | 0.4042 | 0.4886 |
| T1_EEG | 1.00 | 4.3039 | +0.5229 | 0.7306 | 0.1854 | 0.2939 | 0.3670 | 0.5823 | 2278.0667 | 0.0703 | 0.8723 | 0.3852 | 0.4902 |

Target-by-target realized FCR / residual mismatch / validation coverage (representative arms):

| Arm | Target | Val coverage | Dev realized FCR | Dev residual |
|---|---:|---:|---:|---:|
| M | 2.474 | 1.00 | 2.6275 | +0.1540 |
| M | 3.151 | 1.00 | 3.4034 | +0.2519 |
| M | 3.781 | 1.00 | 4.1189 | +0.3379 |
| M | 4.895 | 1.00 | 5.4555 | +0.5608 |
| M | 5.815 | 1.00 | 6.3897 | +0.5749 |
| S | 2.474 | 1.00 | 2.5813 | +0.1077 |
| S | 3.151 | 1.00 | 3.3863 | +0.2348 |
| S | 3.781 | 1.00 | 4.1759 | +0.3949 |
| S | 4.895 | 1.00 | 5.3624 | +0.4676 |
| S | 5.815 | 0.93 | 6.3624 | +0.5476 |
| GRU | 2.474 | 0.93 | 2.5628 | +0.0892 |
| GRU | 3.151 | 1.00 | 3.2683 | +0.1168 |
| GRU | 3.781 | 1.00 | 4.1421 | +0.3611 |
| GRU | 4.895 | 1.00 | 5.4183 | +0.5236 |
| GRU | 5.815 | 1.00 | 6.2890 | +0.4742 |
| T1_all | 2.474 | 1.00 | 2.6683 | +0.1947 |
| T1_all | 3.151 | 1.00 | 3.6813 | +0.5298 |
| T1_all | 3.781 | 1.00 | 4.4311 | +0.6501 |
| T1_all | 4.895 | 1.00 | 5.7648 | +0.8701 |
| T1_all | 5.815 | 0.93 | 6.7046 | +0.8898 |
| T1_EEG | 2.474 | 1.00 | 2.7155 | +0.2419 |
| T1_EEG | 3.151 | 1.00 | 3.5487 | +0.3972 |
| T1_EEG | 3.781 | 1.00 | 4.3039 | +0.5229 |
| T1_EEG | 4.895 | 1.00 | 5.5915 | +0.6968 |
| T1_EEG | 5.815 | 1.00 | 6.5572 | +0.7424 |
| legacy | 2.474 | 1.00 | 2.6058 | +0.1323 |
| legacy | 3.151 | 1.00 | 3.1779 | +0.0265 |
| legacy | 3.781 | 1.00 | 3.7753 | -0.0056 |
| legacy | 4.895 | 1.00 | 5.4178 | +0.5231 |
| legacy | 5.815 | 1.00 | 6.2758 | +0.4611 |

Exact matching is **not** claimed: validation attained within 0.25 for most arm/run/target settings, but dev realized FCR shifts above validation targets (residuals generally +0.03 to +0.9 changes/h) and no dev residual is treated as exact.

Error decomposition over stage-change epochs (correct / incorrect persistence pred=previous stage / other error):

| Arm | Correct | Incorrect persistence | Other error | Persistence among errors |
|---|---:|---:|---:|---:|
| M | 0.5913 | 0.2844 | 0.1243 | 0.6959 |
| S | 0.5856 | 0.2864 | 0.1280 | 0.6911 |
| GRU | 0.5882 | 0.2900 | 0.1218 | 0.7043 |
| TCN | 0.5872 | 0.2937 | 0.1191 | 0.7115 |
| Attention | 0.5842 | 0.2722 | 0.1437 | 0.6545 |
| Markov | 0.5148 | 0.3526 | 0.1327 | 0.7266 |
| MLP | 0.6089 | 0.2561 | 0.1350 | 0.6548 |
| legacy | 0.6035 | 0.2577 | 0.1388 | 0.6499 |
| E | 0.5607 | 0.2392 | 0.2001 | 0.5445 |
| C | 0.6022 | 0.2498 | 0.1480 | 0.6280 |
| P | 0.5762 | 0.2793 | 0.1445 | 0.6591 |
| H | 0.5846 | 0.2819 | 0.1336 | 0.6785 |
| F | 0.5820 | 0.2900 | 0.1280 | 0.6938 |
| T1_all | 0.5820 | 0.2900 | 0.1280 | 0.6938 |
| T1_EEG | 0.5825 | 0.2804 | 0.1371 | 0.6715 |

Full previous→current stage-pair decomposition is in `PB_NEURO1B_ERROR_DECOMPOSITION.csv` and `PB_NEURO1B_OPERATING_DECOMPOSITION.csv`; overall rates above are independently reconstructed by the verifier.

## 5. Verification, failures and resources

- **Independent verification:** `PB_NEURO1B_VERIFY_RECEIPT.json` `all_passed=True`, `9/9` checks, 0 failures; zero production imports. Reconstructed all 1,200 linear model-prediction checks (max prob diff `1.11e-5`, mask paths zero, padded 1552), all 60 neural+MLP and 15 Markov predictions (max diff `1.14e-5`, Markov diff `0.0`, reset/emission and no-double-counting verified with naive variant max diff `0.82`), chronology/window prefix/future perturbation (max prefix prob diff `2.62e-6`), validation selection curves/targets/deltas exact (0 mismatch), all 75 operating arm-target dev points and CIs exact, all 1,325 arm summary cells and 2,150 contrast cells + bootstrap/Holm/support/decomposition/counts exact (`0.0` error), 6/6 genuine mutations rejected, inference receipt params/latency valid.
- **Failures preserved:** (1) Linear array submission `15606511_2` used shard id 2 with num_shards 2 and trained 0 arms (88 s; receipt/log preserved; re-submitted shard 0 job `15606513_0` under unchanged protocol; all 40 arms completed). (2) Neural job `15606541_1` failed on TCN residual padding bug (`33 vs 35`) and `15606541_0` was cancelled after preserving completed GRU/Attention artifacts; fixed TCN forward minimally (`hp=F.pad`, `h=relu(conv(hp))+h`), re-froze protocol SHA `aa597672...` before any dev scoring, and resumed with `15606546_0/1` (completed; existing unaffected GRU/Attention runs reused). (3) Frozen verifier `15606865` returned `all_passed=false` due verifier-only bugs (mutation test shadowed timer `t0`; metric count reconstruction read metric dict instead of counts dict); original verifier preserved, repaired `pbneuro1b_verify_v2.py` job `15606873` passed 9/9; production/protocol/outcomes unchanged. See `PB_NEURO1B_FAILURE_AND_REPAIR_NOTE.json`; private logs preserved.
- **Resources:** All jobs `batch_gpu/neurogroup_acc`, 1 A6000/4 CPUs/24 GiB request, 14 attempts incl. failed/cancelled/wasted: total `4,110 s` = **1.1417 GPU-h** (cap 15), Slurm CPU `4.5667 core-h` (+0.10 local conservative = `4.6667`), peak RSS `3.22 GiB` (cap 64), private new storage `547,658,864 B` (`0.510/20 GiB`), zero downloads/installs/encoder retraining, zero sealed access. Detailed job list in `PB_NEURO1B_RESOURCE_ACCOUNTING.json`.

## 6. Limitations

- Primary mechanism F1/NLL CIs include zero; all-history vs EEG-only differs on transition metrics in the opposite direction (lower false changes/h but also lower exact and ±1 transition recall). The fixed unit-weight readout is harmful when ECG history is included (leave-out noECG improves F1/NLL); raw tie/weights are not optimized. No claim of superiority for all-modality history is supported.
- Primary baseline contrast M − GRU is null/slightly negative; TCN has higher dev F1 but was not validation-selected. Neural/MLP budgets were 20 epochs (linear probes 30), GRU/TCN/Attention/MLP parameter counts 131–144k; Markov uses reused 1A C emissions and source-only transitions (2,595 params) so its NLL is poor; attention is single-head; no TTA/adaptation.
- Task1/2 history readouts use source-in-sample frozen branch embeddings; 20 dev participants, 15 paired runs; seed/checkpoint pairing and participant bootstrap respect participant as unit. Label-derived transition evaluation/decomposition is separate from all features.
- Operating targets were selected only on validation overlap; validation coverage within 0.25 is high but dev realized FCR still drifts upward; residuals are reported, never assumed exact. Cumulative K effects are not isolated-lag effects. Public outputs contain aggregates only; private artifacts, predictions, labels and model states remain outside Git.
