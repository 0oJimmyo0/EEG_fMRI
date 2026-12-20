# CMJ-0C1 Final Report — Normalization Failure Mechanism Qualification

**CMJ-0C1 closeout classification:** **`CMJ-0C1 COMPLETE — MECHANISM DIAGNOSTICS VERIFIED`**

**Scope:** validation-only controlled normalization-statistics and entropy-update comparison using the existing three CMJ-0B source checkpoints and 20 validation subjects (18,242 epochs). No retraining, dev_test inference, sealed access, tuning or CM-JEPA-TTA implementation occurred. Labels were never loaded by the evaluator and never entered adaptation or block construction; the post-prediction analyzer read validation labels only after predictions were finalized.

## 1. Frozen protocol and implementation provenance

- **Repository/branch:** `https://github.com/0oJimmyo0/EEG_FMRI`, `codex/acmmm-robust-fusion`; verified start HEAD/remote `1a5e9953aff28e3e1aabbde9cbbfcdb51107733b` (CMJ-0B accepted complete).
- **Frozen protocol:** `acmmm/paper_b/cmj0c1/CMJ_0C1_PROTOCOL_FROZEN.json`, SHA-256 `1feebbc0a7dcfeff587d828da636f0442f78883228c97bcca19052cbc62bc20b`, status `FROZEN_BEFORE_VALIDATION_SCORING`; freeze verification `CMJ_0C1_PROTOCOL_FREEZE_VERIFICATION.json` **18/18 VERIFIED**, failure_count 0.
- **Data/partition:** validation only, 20 subjects / 18,242 epochs; partition manifest SHA-256 `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07` (90/20/20/21); validation cache manifest SHA-256 `8e1cc7d2fe1d59eb40d08f078e3eac650a59c34ea59639453bd21a325069f93d` (40 files, 1,752,729,287 B); source channel stats SHA-256 `768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3`.
- **Checkpoints:** seeds 2027/2028/2029 SHA-256 `f52546cd276b7593f51df1f42967afce87d5e3d904e87f7cb26624f847173771` / `72ee2b0371ec97706025e100ca8af340ba42f1ec041bf90ad0409771e4cb8152` / `84fac1c000ac6eeffc9948d1494da03a87e8b8f7096fad7c0b0f157e93c2c260`; selected LRs `1e-4/1e-4/3e-4`, steps K=1, Adam betas `(0.9,0.999)`, eps `1e-8`, weight decay 0; model parameter count 727,173.
- **Candidates (10):** C0 frozen source/no update; C1 current block/no update; C2 frozen source + entropy update; C3 current block + entropy update (= CMJ-0B Tent-PU K=1); C4_a0p1/C4_a0p25/C4_a0p5 source-target mixture/no update; C5_a0p1/C5_a0p25/C5_a0p5 source-target mixture + entropy update. Mixture moments over BN1d axes (0,2), population variance (`unbiased=False`), alpha in {0.1,0.25,0.5}, statistics detached from gradients, source buffers preserved, no running-stat accumulation. C2/C4/C5 are explicitly not official Tent.
- **Main grid:** 10 candidates × 3 seeds × 4 streams × 16-epoch blocks (`clean_shuffled`, `clean_chronological`, `EEG_dropout`, `EEG_noise`; corruption chronological using exact CMJ-0B operators/severity/seed laws). **Secondary diagnostic:** C0/C1/C3 at block sizes 4 and 64 under both clean regimes, all three seeds.
- **Validation evaluation:** Slurm job `15459612` (A6000, 1 CPU, wall `50:22`, max RSS `2,668,976 KB`, exit 0), completed with no labels loaded (`labels_loaded_during_evaluation: false`) and validation-only guard. Failed device-placement profile job `15459603` and log preserved privately; fixed before scoring; successful profile `15459604` estimated `0.666 GPU-h`. Synthetic normalization tests **7/7 OK**; deterministic CPU fixture parity C0 vs CMJ-0B source-only maxabs `9.3e-9`, C1 vs BN-Adapt `0.0`, C3 vs Tent-PU `0.0`, C3 displacement/loss `0.0`, mixture alpha-0/alpha-1 forward endpoints `0.0`. Analyzer synthetic smoke passed.

## 2. Absolute validation results (mean across 3 seeds)

### 2.1 Primary subject-macro Macro-F1 by candidate and stream

| Candidate | Clean shuffled | Clean chronological | EEG dropout | EEG noise |
|---|---:|---:|---:|---:|
| C0 | 0.732631 | 0.732631 | 0.065998 | 0.372640 |
| C1 | 0.706187 | 0.289749 | 0.216023 | 0.206590 |
| C2 | 0.717354 | 0.726377 | 0.064856 | 0.326801 |
| C3 | 0.708568 | 0.287741 | 0.209626 | 0.202641 |
| C4_a0p1 | 0.761741 | 0.706569 | 0.102072 | 0.389520 |
| C4_a0p25 | 0.749691 | 0.532451 | 0.172993 | 0.309215 |
| C4_a0p5 | 0.722308 | 0.338289 | 0.210502 | 0.223010 |
| C5_a0p1 | 0.754953 | 0.693256 | 0.079431 | 0.319764 |
| C5_a0p25 | 0.752248 | 0.493815 | 0.131635 | 0.264878 |
| C5_a0p5 | 0.725366 | 0.324147 | 0.199525 | 0.205742 |

### 2.2 Full clean chronological primary metrics and class distributions

| Candidate | Primary F1 | Fixed-5 F1 | Balanced acc | Accuracy | N1 F1 | Pooled per-class F1 (W,N1,N2,N3,R) | Predicted props (W,N1,N2,N3,R) | N2 bias | JS div | Pred entropy | Flip vs C0 |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| C0 | 0.732631 | 0.718102 | 0.741475 | 0.786067 | 0.445532 | 0.8863,0.4752,0.8106,0.8217,0.8067 | 0.1925,0.0931,0.3544,0.1659,0.1941 | 0.001626 | 0.002963 | 0.544204 | 0.000000 |
| C1 | 0.289749 | 0.284135 | 0.319688 | 0.399608 | 0.265819 | 0.2597,0.2823,0.5411,0.1667,0.1716 | 0.0465,0.1226,0.7482,0.0405,0.0422 | 0.395406 | 0.143755 | 0.915335 | 0.594635 |
| C2 | 0.726377 | 0.712081 | 0.728819 | 0.787417 | 0.412498 | 0.8857,0.4425,0.8113,0.8293,0.8066 | 0.1981,0.0775,0.3769,0.1622,0.1853 | 0.024175 | 0.005851 | 0.499950 | 0.047180 |
| C3 | 0.287741 | 0.282148 | 0.318522 | 0.400299 | 0.265371 | 0.2587,0.2810,0.5422,0.1631,0.1637 | 0.0461,0.1178,0.7580,0.0390,0.0390 | 0.405274 | 0.149383 | 0.893735 | 0.594562 |
| C4_a0p1 | 0.706569 | 0.692266 | 0.704669 | 0.761115 | 0.437071 | 0.8349,0.4625,0.8021,0.8115,0.7779 | 0.1598,0.1160,0.4279,0.1409,0.1553 | 0.075175 | 0.004575 | 0.716472 | 0.145269 |
| C4_a0p25 | 0.532451 | 0.521615 | 0.523211 | 0.596179 | 0.348449 | 0.6017,0.3595,0.6835,0.5760,0.5375 | 0.1020,0.1339,0.5864,0.0854,0.0923 | 0.233655 | 0.048305 | 0.912322 | 0.375672 |
| C4_a0p5 | 0.338289 | 0.331505 | 0.356275 | 0.438957 | 0.284287 | 0.3408,0.2995,0.5686,0.2305,0.2359 | 0.0605,0.1076,0.7419,0.0419,0.0480 | 0.389157 | 0.130302 | 0.945146 | 0.552151 |
| C5_a0p1 | 0.693256 | 0.678968 | 0.685269 | 0.757722 | 0.415156 | 0.8456,0.4410,0.7929,0.8134,0.7565 | 0.1685,0.0993,0.4502,0.1367,0.1454 | 0.097431 | 0.008003 | 0.670899 | 0.160618 |
| C5_a0p25 | 0.493815 | 0.483105 | 0.485582 | 0.571453 | 0.319924 | 0.6041,0.3297,0.6585,0.5511,0.4191 | 0.1016,0.1131,0.6432,0.0780,0.0641 | 0.290429 | 0.071308 | 0.830049 | 0.405200 |
| C5_a0p5 | 0.324147 | 0.317611 | 0.344652 | 0.433911 | 0.276870 | 0.3289,0.2890,0.5653,0.2222,0.1900 | 0.0566,0.0924,0.7754,0.0390,0.0366 | 0.422688 | 0.150956 | 0.869187 | 0.558455 |

Clean shuffled per-class F1/distributions and all diagnostics for every stream are in `CMJ_0C1_RESULTS_TABLE.csv` and `CMJ_0C1_VALIDATION_RESULTS.json`.

### 2.3 Absolute corrupted-stream results (per-class F1 and prediction distributions)

**EEG_dropout (chronological)**

| Candidate | Primary F1 | Balanced acc | Accuracy | Per-class F1 (W,N1,N2,N3,R) | Predicted props (W,N1,N2,N3,R) | N2 bias | JS div | Pred entropy | Flip vs C0 | Mean loss |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| C0 | 0.065998 | 0.209148 | 0.191314 | 0.3182,0.0179,0.0287,0.0000,0.0027 | 0.9801,0.0080,0.0116,0.0000,0.0002 | -0.341154 | 0.582780 | 0.292773 | 0.000000 |  |
| C1 | 0.216023 | 0.271586 | 0.385769 | 0.0765,0.2100,0.5464,0.0144,0.2114 | 0.0096,0.0806,0.8476,0.0016,0.0605 | 0.494847 | 0.249925 | 1.174108 | 0.978676 |  |
| C2 | 0.064856 | 0.208764 | 0.191521 | 0.3173,0.0102,0.0336,0.0000,0.0042 | 0.9836,0.0020,0.0141,0.0000,0.0004 | -0.338669 | 0.590695 | 0.149286 | 0.012462 | 0.105642 |
| C3 | 0.209626 | 0.266974 | 0.385810 | 0.0717,0.1959,0.5461,0.0135,0.1976 | 0.0088,0.0685,0.8689,0.0016,0.0523 | 0.516117 | 0.262956 | 1.117738 | 0.979534 | 0.775453 |
| C4_a0p1 | 0.102072 | 0.239090 | 0.210783 | 0.3601,0.1055,0.0076,0.0000,0.0880 | 0.8388,0.1497,0.0023,0.0000,0.0092 | -0.350455 | 0.509081 | 0.772575 | 0.152688 |  |
| C4_a0p25 | 0.172993 | 0.291015 | 0.240670 | 0.4293,0.2216,0.0274,0.0000,0.2338 | 0.5287,0.4279,0.0092,0.0000,0.0341 | -0.343511 | 0.411704 | 1.227076 | 0.463838 |  |
| C4_a0p5 | 0.210502 | 0.287620 | 0.247437 | 0.2078,0.2413,0.2891,0.0000,0.3046 | 0.0397,0.6579,0.1707,0.0000,0.1317 | -0.182016 | 0.304010 | 1.447562 | 0.953203 |  |
| C5_a0p1 | 0.079431 | 0.219661 | 0.196480 | 0.3316,0.0724,0.0010,0.0000,0.0335 | 0.9295,0.0669,0.0003,0.0000,0.0033 | -0.352447 | 0.551761 | 0.537370 | 0.064211 | 0.377388 |
| C5_a0p25 | 0.131635 | 0.257272 | 0.217681 | 0.3838,0.1666,0.0077,0.0000,0.1243 | 0.6747,0.3049,0.0026,0.0000,0.0178 | -0.350199 | 0.474863 | 0.977334 | 0.318039 | 0.682140 |
| C5_a0p5 | 0.199525 | 0.279786 | 0.246220 | 0.1678,0.2398,0.3024,0.0000,0.2828 | 0.0270,0.6691,0.1923,0.0000,0.1115 | -0.160417 | 0.323472 | 1.361978 | 0.966469 | 0.944789 |

**EEG_noise (chronological)**

| Candidate | Primary F1 | Balanced acc | Accuracy | Per-class F1 (W,N1,N2,N3,R) | Predicted props (W,N1,N2,N3,R) | N2 bias | JS div | Pred entropy | Flip vs C0 | Mean loss |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| C0 | 0.372640 | 0.427330 | 0.487720 | 0.6111,0.2281,0.4665,0.3050,0.4808 | 0.4012,0.1368,0.3468,0.0336,0.0816 | -0.005993 | 0.164295 | 0.996481 | 0.000000 |  |
| C1 | 0.206590 | 0.260613 | 0.376750 | 0.0523,0.2024,0.5361,0.0664,0.1577 | 0.0071,0.0734,0.8654,0.0139,0.0403 | 0.512681 | 0.246455 | 0.916956 | 0.645470 |  |
| C2 | 0.326801 | 0.384962 | 0.456155 | 0.5667,0.1509,0.4386,0.2723,0.4289 | 0.4604,0.0789,0.3617,0.0302,0.0688 | 0.008917 | 0.199136 | 0.823134 | 0.122264 | 0.572760 |
| C3 | 0.202641 | 0.258255 | 0.376636 | 0.0503,0.1949,0.5363,0.0634,0.1493 | 0.0067,0.0675,0.8757,0.0134,0.0368 | 0.522896 | 0.254289 | 0.887104 | 0.644027 | 0.615373 |
| C4_a0p1 | 0.389520 | 0.430388 | 0.513268 | 0.6205,0.2902,0.6082,0.3137,0.3175 | 0.3053,0.1322,0.4915,0.0346,0.0363 | 0.138764 | 0.101259 | 1.292911 | 0.311278 |  |
| C4_a0p25 | 0.309215 | 0.330387 | 0.448104 | 0.3126,0.1998,0.5772,0.2015,0.2976 | 0.0492,0.0672,0.8214,0.0222,0.0399 | 0.468680 | 0.185471 | 1.095799 | 0.568030 |  |
| C4_a0p5 | 0.223010 | 0.270367 | 0.393177 | 0.1006,0.1723,0.5464,0.0795,0.1903 | 0.0138,0.0504,0.8871,0.0117,0.0369 | 0.534390 | 0.253232 | 0.962856 | 0.627069 |  |
| C5_a0p1 | 0.319764 | 0.370296 | 0.464858 | 0.5373,0.1974,0.5673,0.2904,0.2176 | 0.3923,0.0833,0.4698,0.0314,0.0231 | 0.117092 | 0.137232 | 1.113496 | 0.321182 | 0.773639 |
| C5_a0p25 | 0.264878 | 0.298516 | 0.426028 | 0.2515,0.1377,0.5608,0.1838,0.2098 | 0.0349,0.0379,0.8813,0.0200,0.0259 | 0.528560 | 0.237598 | 0.886325 | 0.592406 | 0.619112 |
| C5_a0p5 | 0.205742 | 0.259466 | 0.387796 | 0.0853,0.1415,0.5426,0.0750,0.1494 | 0.0110,0.0361,0.9148,0.0110,0.0272 | 0.562000 | 0.281082 | 0.849766 | 0.631565 | 0.591390 |

## 3. Paired contrasts, chronology interactions, effects, factorial interaction and recovery

All intervals are exploratory participant-clustered paired percentile bootstrap (10,000 replicates, `PCG64(2030)`, shared `10000 x 20` index matrix, seeds averaged within participant, two-sided 95% linear quantiles, no multiplicity adjustment).

### 3.1 Chronology interactions by candidate (vs C0)

| Candidate | Point | 95% CI |
|---|---:|---|
| C0 | 0.000000 | [0.000000, 0.000000] |
| C1 | -0.416439 | [-0.449517, -0.380794] |
| C2 | 0.009023 | [-0.002207, 0.020758] |
| C3 | -0.420827 | [-0.453549, -0.385352] |
| C4_a0p1 | -0.055172 | [-0.068838, -0.042501] |
| C4_a0p25 | -0.217240 | [-0.245181, -0.189066] |
| C4_a0p5 | -0.384019 | [-0.417067, -0.348823] |
| C5_a0p1 | -0.061697 | [-0.080209, -0.045332] |
| C5_a0p25 | -0.258432 | [-0.287922, -0.227620] |
| C5_a0p5 | -0.401219 | [-0.432661, -0.367002] |

### 3.2 Normalization, entropy-update and factorial effects

| Effect / stream | Point | 95% CI |
|---|---:|---|
| C1-C0 / clean_shuffled | -0.026444 | [-0.067719, 0.009590] |
| C2-C0 / clean_shuffled | -0.015277 | [-0.026383, -0.003047] |
| C3-C1 / clean_shuffled | 0.002381 | [0.001277, 0.003559] |
| (C3-C1)-(C2-C0) / clean_shuffled | 0.017658 | [0.005299, 0.029043] |
| C1-C0 / clean_chronological | -0.442882 | [-0.480566, -0.402842] |
| C2-C0 / clean_chronological | -0.006254 | [-0.011713, -0.000966] |
| C3-C1 / clean_chronological | -0.002008 | [-0.002648, -0.001386] |
| (C3-C1)-(C2-C0) / clean_chronological | 0.004246 | [-0.001080, 0.009598] |
| C1-C0 / EEG_dropout | 0.150025 | [0.115100, 0.182391] |
| C2-C0 / EEG_dropout | -0.001143 | [-0.003435, 0.001483] |
| C3-C1 / EEG_dropout | -0.006397 | [-0.007407, -0.005294] |
| (C3-C1)-(C2-C0) / EEG_dropout | -0.005254 | [-0.008246, -0.002696] |
| C1-C0 / EEG_noise | -0.166050 | [-0.194937, -0.138273] |
| C2-C0 / EEG_noise | -0.045839 | [-0.055552, -0.036790] |
| C3-C1 / EEG_noise | -0.003949 | [-0.005099, -0.002611] |
| (C3-C1)-(C2-C0) / EEG_noise | 0.041890 | [0.032752, 0.051627] |

### 3.3 Paired gains over C0 for every candidate and stream

| Candidate | Stream | Point | 95% CI |
|---|---|---:|---|
| C0 | clean_shuffled | 0.000000 | [0.000000, 0.000000] |
| C0 | clean_chronological | 0.000000 | [0.000000, 0.000000] |
| C0 | EEG_dropout | 0.000000 | [0.000000, 0.000000] |
| C0 | EEG_noise | 0.000000 | [0.000000, 0.000000] |
| C1 | clean_shuffled | -0.026444 | [-0.067719, 0.009590] |
| C1 | clean_chronological | -0.442882 | [-0.480566, -0.402842] |
| C1 | EEG_dropout | 0.150025 | [0.115100, 0.182391] |
| C1 | EEG_noise | -0.166050 | [-0.194937, -0.138273] |
| C2 | clean_shuffled | -0.015277 | [-0.026383, -0.003047] |
| C2 | clean_chronological | -0.006254 | [-0.011713, -0.000966] |
| C2 | EEG_dropout | -0.001143 | [-0.003435, 0.001483] |
| C2 | EEG_noise | -0.045839 | [-0.055552, -0.036790] |
| C3 | clean_shuffled | -0.024063 | [-0.064849, 0.011433] |
| C3 | clean_chronological | -0.444890 | [-0.482473, -0.404755] |
| C3 | EEG_dropout | 0.143628 | [0.108543, 0.176487] |
| C3 | EEG_noise | -0.169999 | [-0.198569, -0.142521] |
| C4_a0p1 | clean_shuffled | 0.029110 | [0.013667, 0.047111] |
| C4_a0p1 | clean_chronological | -0.026062 | [-0.040528, -0.009013] |
| C4_a0p1 | EEG_dropout | 0.036074 | [0.025486, 0.047576] |
| C4_a0p1 | EEG_noise | 0.016880 | [0.001497, 0.032017] |
| C4_a0p25 | clean_shuffled | 0.017061 | [-0.012148, 0.047000] |
| C4_a0p25 | clean_chronological | -0.200179 | [-0.234406, -0.162352] |
| C4_a0p25 | EEG_dropout | 0.106995 | [0.088841, 0.126873] |
| C4_a0p25 | EEG_noise | -0.063425 | [-0.086727, -0.040559] |
| C4_a0p5 | clean_shuffled | -0.010323 | [-0.048265, 0.023377] |
| C4_a0p5 | clean_chronological | -0.394342 | [-0.433854, -0.352765] |
| C4_a0p5 | EEG_dropout | 0.144504 | [0.116557, 0.172040] |
| C4_a0p5 | EEG_noise | -0.149630 | [-0.177546, -0.122648] |
| C5_a0p1 | clean_shuffled | 0.022323 | [0.006493, 0.040005] |
| C5_a0p1 | clean_chronological | -0.039374 | [-0.054835, -0.021550] |
| C5_a0p1 | EEG_dropout | 0.013432 | [0.007778, 0.020922] |
| C5_a0p1 | EEG_noise | -0.052876 | [-0.074765, -0.032437] |
| C5_a0p25 | clean_shuffled | 0.019617 | [-0.006981, 0.047884] |
| C5_a0p25 | clean_chronological | -0.238815 | [-0.273460, -0.200832] |
| C5_a0p25 | EEG_dropout | 0.065637 | [0.051134, 0.082853] |
| C5_a0p25 | EEG_noise | -0.107762 | [-0.133066, -0.083887] |
| C5_a0p5 | clean_shuffled | -0.007265 | [-0.044204, 0.026163] |
| C5_a0p5 | clean_chronological | -0.408484 | [-0.447483, -0.367305] |
| C5_a0p5 | EEG_dropout | 0.133527 | [0.104405, 0.161754] |
| C5_a0p5 | EEG_noise | -0.166898 | [-0.195232, -0.139736] |

### 3.4 Recovery fractions `(candidate - C1) / (C0 - C1)` (point estimates; defined only when denominator > 0)

| Candidate | Stream | C0 | C1 | Candidate | Denominator C0-C1 | Recovery fraction |
|---|---|---:|---:|---:|---:|---:|
| C0 | clean_shuffled | 0.732631 | 0.706187 | 0.732631 | 0.026444 | 1.000000 |
| C0 | clean_chronological | 0.732631 | 0.289749 | 0.732631 | 0.442882 | 1.000000 |
| C0 | EEG_dropout | 0.065998 | 0.216023 | 0.065998 | -0.150025 | undefined |
| C0 | EEG_noise | 0.372640 | 0.206590 | 0.372640 | 0.166050 | 1.000000 |
| C1 | clean_shuffled | 0.732631 | 0.706187 | 0.706187 | 0.026444 | 0.000000 |
| C1 | clean_chronological | 0.732631 | 0.289749 | 0.289749 | 0.442882 | 0.000000 |
| C1 | EEG_dropout | 0.065998 | 0.216023 | 0.216023 | -0.150025 | undefined |
| C1 | EEG_noise | 0.372640 | 0.206590 | 0.206590 | 0.166050 | 0.000000 |
| C2 | clean_shuffled | 0.732631 | 0.706187 | 0.717354 | 0.026444 | 0.422279 |
| C2 | clean_chronological | 0.732631 | 0.289749 | 0.726377 | 0.442882 | 0.985879 |
| C2 | EEG_dropout | 0.065998 | 0.216023 | 0.064856 | -0.150025 | undefined |
| C2 | EEG_noise | 0.372640 | 0.206590 | 0.326801 | 0.166050 | 0.723944 |
| C3 | clean_shuffled | 0.732631 | 0.706187 | 0.708568 | 0.026444 | 0.090034 |
| C3 | clean_chronological | 0.732631 | 0.289749 | 0.287741 | 0.442882 | -0.004533 |
| C3 | EEG_dropout | 0.065998 | 0.216023 | 0.209626 | -0.150025 | undefined |
| C3 | EEG_noise | 0.372640 | 0.206590 | 0.202641 | 0.166050 | -0.023783 |
| C4_a0p1 | clean_shuffled | 0.732631 | 0.706187 | 0.761741 | 0.026444 | 2.100849 |
| C4_a0p1 | clean_chronological | 0.732631 | 0.289749 | 0.706569 | 0.442882 | 0.941154 |
| C4_a0p1 | EEG_dropout | 0.065998 | 0.216023 | 0.102072 | -0.150025 | undefined |
| C4_a0p1 | EEG_noise | 0.372640 | 0.206590 | 0.389520 | 0.166050 | 1.101659 |
| C4_a0p25 | clean_shuffled | 0.732631 | 0.706187 | 0.749691 | 0.026444 | 1.645169 |
| C4_a0p25 | clean_chronological | 0.732631 | 0.289749 | 0.532451 | 0.442882 | 0.548008 |
| C4_a0p25 | EEG_dropout | 0.065998 | 0.216023 | 0.172993 | -0.150025 | undefined |
| C4_a0p25 | EEG_noise | 0.372640 | 0.206590 | 0.309215 | 0.166050 | 0.618038 |
| C4_a0p5 | clean_shuffled | 0.732631 | 0.706187 | 0.722308 | 0.026444 | 0.609632 |
| C4_a0p5 | clean_chronological | 0.732631 | 0.289749 | 0.338289 | 0.442882 | 0.109601 |
| C4_a0p5 | EEG_dropout | 0.065998 | 0.216023 | 0.210502 | -0.150025 | undefined |
| C4_a0p5 | EEG_noise | 0.372640 | 0.206590 | 0.223010 | 0.166050 | 0.098882 |
| C5_a0p1 | clean_shuffled | 0.732631 | 0.706187 | 0.754953 | 0.026444 | 1.844156 |
| C5_a0p1 | clean_chronological | 0.732631 | 0.289749 | 0.693256 | 0.442882 | 0.911095 |
| C5_a0p1 | EEG_dropout | 0.065998 | 0.216023 | 0.079431 | -0.150025 | undefined |
| C5_a0p1 | EEG_noise | 0.372640 | 0.206590 | 0.319764 | 0.166050 | 0.681566 |
| C5_a0p25 | clean_shuffled | 0.732631 | 0.706187 | 0.752248 | 0.026444 | 1.741832 |
| C5_a0p25 | clean_chronological | 0.732631 | 0.289749 | 0.493815 | 0.442882 | 0.460770 |
| C5_a0p25 | EEG_dropout | 0.065998 | 0.216023 | 0.131635 | -0.150025 | undefined |
| C5_a0p25 | EEG_noise | 0.372640 | 0.206590 | 0.264878 | 0.166050 | 0.351027 |
| C5_a0p5 | clean_shuffled | 0.732631 | 0.706187 | 0.725366 | 0.026444 | 0.725275 |
| C5_a0p5 | clean_chronological | 0.732631 | 0.289749 | 0.324147 | 0.442882 | 0.077669 |
| C5_a0p5 | EEG_dropout | 0.065998 | 0.216023 | 0.199525 | -0.150025 | undefined |
| C5_a0p5 | EEG_noise | 0.372640 | 0.206590 | 0.205742 | 0.166050 | -0.005109 |

## 4. Screening flags (exploratory point estimates; majority collapse is a warning, not recovery)

Screen definitions (frozen): clean recovery >=0.90; clean deficit max over both clean regimes relative to C0 <=0.01; useful adaptation gain over C0 >=0.02 on at least one primary EEG corruption stream; residual EEG corruption failure if gain <= -0.02 on EEG_dropout or EEG_noise; majority-class collapse warning if max clean predicted class proportion >=0.50.

| Candidate | Clean recovery | Recovery >=0.90 | Clean deficit max | Deficit <=0.01 | EEG dropout gain | EEG noise gain | Useful gain max | Useful gain >=0.02 | Residual EEG failure | Majority collapse warning |
|---|---:|---|---:|---|---:|---:|---:|---|---|---|
| C0 | 1.000000 | True | 0.000000 | True | 0.000000 | 0.000000 | 0.000000 | False | False | False |
| C1 | 0.000000 | False | 0.442882 | False | 0.150025 | -0.166050 | 0.150025 | True | True | True |
| C2 | 0.985879 | True | 0.015277 | False | -0.001143 | -0.045839 | -0.001143 | False | True | False |
| C3 | -0.004533 | False | 0.444890 | False | 0.143628 | -0.169999 | 0.143628 | True | True | True |
| C4_a0p1 | 0.941154 | True | 0.026062 | False | 0.036074 | 0.016880 | 0.036074 | True | False | False |
| C4_a0p25 | 0.548008 | False | 0.200179 | False | 0.106995 | -0.063425 | 0.106995 | True | True | True |
| C4_a0p5 | 0.109601 | False | 0.394342 | False | 0.144504 | -0.149630 | 0.144504 | True | True | True |
| C5_a0p1 | 0.911095 | True | 0.039374 | False | 0.013432 | -0.052876 | 0.013432 | False | True | False |
| C5_a0p25 | 0.460770 | False | 0.238815 | False | 0.065637 | -0.107762 | 0.065637 | True | True | True |
| C5_a0p5 | 0.077669 | False | 0.408484 | False | 0.133527 | -0.166898 | 0.133527 | True | True | True |

**Screening conclusion:** No candidate satisfies all three primary screens simultaneously. C2 passes clean recovery (0.9859) but fails clean deficit (0.0153 >0.01) and has a residual EEG-noise failure (-0.0458) with no useful adaptation gain. C4_a0p1 passes clean recovery and the useful-gain screen and has no residual EEG-corruption failure, but fails the clean-deficit <=0.01 screen (0.0261). C5_a0p1 passes clean recovery (0.9111) but fails the useful-gain screen (maximum gain +0.013432 < 0.02), has a residual EEG-noise failure (-0.052876), and fails the clean-deficit <=0.01 screen (0.0394). C0 passes recovery and deficit but has no useful adaptation gain. C1/C3 exhibit large clean deficit (0.4429/0.4449) and majority-class collapse toward N2 (predicted N2 74.8%/75.8% clean chronological; N2 bias ~0.395/0.405), which is explicitly not treated as recovery.

**Documentation correction (CMJ-0C2-P):** Corrected a textual grouping error in this screening conclusion: C5_a0p1 does not pass the useful-gain screen and does have a residual EEG-noise failure. All numerical results, tables, protocols, and historical receipts are unchanged.

## 5. Secondary block-size diagnostics (C0/C1/C3; clean regimes)

| Block size | Regime | Candidate | Primary F1 mean | Std across subjects/seeds | Contrast vs block16 | 95% CI |
|---:|---|---|---:|---:|---:|---|
| 4 | clean_shuffled | C0 | 0.732631 | 0.071115 | 0.000000 | [0.000000, 0.000000] |
| 4 | clean_shuffled | C1 | 0.621067 | 0.074325 | -0.085120 | [-0.099311, -0.071608] |
| 4 | clean_shuffled | C3 | 0.622433 | 0.075754 | -0.086135 | [-0.100574, -0.072323] |
| 4 | clean_chronological | C0 | 0.732631 | 0.071115 | 0.000000 | [0.000000, 0.000000] |
| 4 | clean_chronological | C1 | 0.197733 | 0.043505 | -0.092015 | [-0.101903, -0.081991] |
| 4 | clean_chronological | C3 | 0.189624 | 0.042992 | -0.098117 | [-0.108517, -0.087687] |
| 64 | clean_shuffled | C0 | 0.732631 | 0.071115 | 0.000000 | [0.000000, 0.000000] |
| 64 | clean_shuffled | C1 | 0.726305 | 0.074984 | 0.020118 | [0.016085, 0.023543] |
| 64 | clean_shuffled | C3 | 0.726840 | 0.073995 | 0.018272 | [0.014378, 0.021655] |
| 64 | clean_chronological | C0 | 0.732631 | 0.071115 | 0.000000 | [0.000000, 0.000000] |
| 64 | clean_chronological | C1 | 0.462063 | 0.076274 | 0.172314 | [0.149791, 0.194144] |
| 64 | clean_chronological | C3 | 0.461894 | 0.076673 | 0.174153 | [0.151138, 0.196346] |

Block-size sensitivity: C0 is exactly invariant (all contrasts 0.0). Current-block C1/C3 clean chronological performance drops at block 4 (-0.092/-0.098) and strongly improves at block 64 (+0.172/+0.174) relative to block 16, while clean shuffled C1/C3 also drops at block 4 (-0.085/-0.086) and slightly improves at block 64 (+0.020/+0.018). This is an empirical block-size dependence of current-block BN statistics, consistent with the block-statistic shift hypothesis; it does not by itself establish the full causal mechanism.

## 6. Post-prediction diagnostics

- **Global block label statistics (16-epoch blocks):** true-label block homogeneity chronological mean **0.789702** vs shuffled **0.442112**; true block label entropy chronological **0.667987** vs shuffled **1.835807**. Chronological blocks are much more label-homogeneous than shuffled blocks under the validation labels.
- **Predicted block homogeneity, class entropy, N2 bias:** full values for every candidate/stream are in `CMJ_0C1_VALIDATION_RESULTS.json` and `CMJ_0C1_RESULTS_TABLE.csv`; key clean chronological values are in Section 2.2. C1/C3 show block-prediction concentration and N2 prediction bias alongside majority-class collapse; C2 preserves class entropy/prediction distribution close to C0.

### 6.1 Layerwise BN statistic shifts (passive forward summaries; relative to source statistics)

Mean standardized absolute mean shift = mean over layers/channels/blocks of `|mu_eff - mu_source| / sqrt(var_source + eps)`; mean variance ratio = mean over layers/channels/blocks of `(var_eff + eps)/(var_source + eps)`. Full 40-layer vectors are in `CMJ_0C1_VALIDATION_RESULTS.json` (`layerwise_bn_shift_main`).

| Candidate | Clean shuffled (shift/ratio) | Clean chronological (shift/ratio) | EEG dropout (shift/ratio) | EEG noise (shift/ratio) |
|---|---:|---:|---:|---:|
| C0 | 0.0000/1.0000 | 0.0000/1.0000 | 0.0000/1.0000 | 0.0000/1.0000 |
| C1 | 0.0907/0.9806 | 0.1122/0.9588 | 0.1980/0.8158 | 0.1252/1.1218 |
| C2 | 0.0000/1.0000 | 0.0000/1.0000 | 0.0000/1.0000 | 0.0000/1.0000 |
| C3 | 0.0905/0.9813 | 0.1123/0.9592 | 0.1980/0.8161 | 0.1252/1.1221 |
| C4_a0p1 | 0.0172/0.9867 | 0.0227/0.9794 | 0.0362/0.9852 | 0.0291/1.0131 |
| C4_a0p25 | 0.0311/0.9545 | 0.0413/0.9320 | 0.0703/0.9161 | 0.0494/0.9911 |
| C4_a0p5 | 0.0437/0.9160 | 0.0562/0.8735 | 0.1054/0.7996 | 0.0667/0.9691 |
| C5_a0p1 | 0.0176/0.9873 | 0.0229/0.9796 | 0.0369/0.9869 | 0.0295/1.0135 |
| C5_a0p25 | 0.0320/0.9555 | 0.0422/0.9321 | 0.0728/0.9182 | 0.0501/0.9910 |
| C5_a0p5 | 0.0443/0.9170 | 0.0573/0.8729 | 0.1057/0.7988 | 0.0676/0.9687 |

Modality-specific effects are reported through separate EEG_dropout and EEG_noise absolute corruption tables and paired gains/contrasts in Sections 2.3 and 3; no cross-modality pooling was used for primary conclusions.

## 7. Verification evidence and resources

- **Protocol freeze:** 18/18 VERIFIED, failure_count 0; all 13 frozen code hashes match at analysis/replay time.
- **Synthetic tests:** `python3 -m unittest test_cmj0c1_normalization -v` → **7/7 OK**, including C0/C1/C3 parity with CMJ-0B production, mixture formula, endpoint equivalence, detached-statistic gradients, parameter ownership, buffer preservation, reset/isolation, partial singleton blocks, causal access, corruption/shuffle/block parity.
- **Validation evaluation:** job `15459612` completed exit 0; metadata records `labels_loaded_during_evaluation: false`, validation split only, deterministic algorithms and TF32 disabled.
- **Analysis:** deterministic `analyze_validation.py` completed exit 0 (`2.19 s` user CPU local); public results JSON/CSV internally consistent.
- **Independent replay:** job `15459700` (1 CPU, `1:19` wall, max RSS `862,808 KB`) → **VERIFIED 19/19 checks**, failure_count 0, importing no production evaluation, normalization, metric, model or access modules; independently recomputed checkpoint/cache/protocol hashes, per-subject metrics, aggregates, contrasts, recovery, screening, secondary diagnostics, layerwise summaries, fixture numerics and resource caps. Public receipt `CMJ_0C1_INDEPENDENT_REPLAY_RECEIPT.json`; private `.../evaluation/independent_replay_v1.json`.
- **Failed/preserved records:** pre-fix profile job `15459603` failed in 14 s due to custom BN module device placement; failed log preserved privately (`receipts/cmj0c1_validation_profile_failed_device_v1.log`); fixed by device-preserving replacement, tests rerun, successful profile job `15459604` (18 s); no production methodology/data/result changes from the fix.
- **Resources:** cumulative CMJ-0C1 Slurm jobs: failed profile `15459603` 14 s GPU, successful profile `15459604` 18 s GPU, validation evaluation `15459612` 50:22 GPU (3,022 s), CPU replay `15459700` 1:19 (79 s). Final totals in `CMJ_0C1_RESOURCE_CONSUMPTION_RECEIPT.json`: GPU `0.8483 h` (cap 1.5 h), Slurm CPU `3,133 s` plus conservative local CPU `120 s` → `0.9036 core-h` including local conservative (cap 4.0), private derived storage ~`60 MB` (cap 500 MB), new dataset acquisition `0`, max concurrent GPUs observed `1` (cap 2).

## 8. Limitations and stop

- Validation-only 20 subjects/18,242 epochs; no dev_test or sealed access; no tuning or retraining; results are not dev_test performance claims.
- Bootstrap intervals are exploratory and unadjusted; screens are point-estimate diagnostic flags, not confirmatory success claims. No candidate satisfies all three primary screens in this validation set.
- C2/C4/C5 use frozen-source or detached mixture statistics and are not official Tent; C3 is current-block Tent-PU K=1. Block-online latency is 16 epochs/8 minutes (or secondary diagnostic block sizes 4/64); not strict epoch-online causality.
- Empirical diagnostics support block-statistic shift as a major contributor to chronological collapse, but the full causal mechanism is not proven by an independent intervention beyond the frozen candidate/block-size comparisons.
- **Stop for researcher review.** Do not initiate CMJ-0C2, CMJ-0M or CMJ-1 without explicit authorization; never commit raw data, labels, private predictions, caches or checkpoints.
