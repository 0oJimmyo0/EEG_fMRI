# CMJ-0B Validation Tuning and Development-Test Qualification Report

**Final classification:** **PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED**

**Protocol:** `CMJ_0B_PROTOCOL_FROZEN.json` SHA-256 `56634986...`; all 29 prior decision IDs resolved. **Eval config frozen before dev scoring:** `CMJ_0B_EVAL_CONFIG_FROZEN.json` SHA-256 `7bca74e8480cb7bbb98045ca4ac7b83340e52c2658b53a7d73fe78b51d7d3fa9`. **Independent replay:** VERIFIED (26/26 checks); see `CMJ_0B_INDEPENDENT_VERIFICATION_REPORT.md`. **Machine-readable complete results:** `CMJ_0B_DEV_RESULTS_SUMMARY.json`; per-subject gains `CMJ_0B_PER_SUBJECT_RESULTS.csv`; per-subject chronology interactions `CMJ_0B_CHRONOLOGY_INTERACTIONS_BY_SUBJECT.csv`.

## 1. Validation-only Tent-PU tuning (20 validation subjects, no dev_test access)

Selection criterion: per source seed, mean validation primary subject-macro Macro-F1 across clean shuffled and clean chronological regimes; tie-break fewer steps then lower learning rate. Candidate scores are in `CMJ_0B_EVAL_CONFIG_FROZEN.json`. Selected configs:

| Source seed | Selected config | LR | K steps | Clean shuffled val F1 | Clean chronological val F1 | Mean selection score | Checkpoint SHA-256 (prefix) |
|---:|---|---:|---:|---:|---:|---:|---|
| 2027 | `lr0.0001_K1` | 0.0001 | 1 | 0.698987 | 0.276650 | 0.487819 | `f52546cd276b7593...` |
| 2028 | `lr0.0001_K1` | 0.0001 | 1 | 0.717561 | 0.294968 | 0.506264 | `72ee2b0371ec9770...` |
| 2029 | `lr0.0003_K1` | 0.0003 | 1 | 0.709156 | 0.291604 | 0.500380 | `84fac1c000ac6eef...` |

Validation tuning already revealed a large chronological Tent-PU degradation relative to within-subject shuffled blocks, despite similar shuffled performance (~0.70–0.72).

## 2. Development-test evaluation (20 dev_test subjects, evaluated once after freeze)

Block-online protocol: 16 completed epochs (8 minutes observed data) per block, final partial blocks retained, source model/optimizer reset at every subject/regime boundary. Primary metric uses eligible classes present in each subject's ground truth, averaged subjects equally then seeds; fixed-five-class Macro-F1 is secondary. Bootstrap: participant-clustered 10,000 replicates, PCG64 seed 2030, percentile CIs, shared resample index matrix.

### 2.1 Clean regimes: full key metrics (mean across three seeds; N1 eligible subjects 20)

| Regime | Method | Primary subject-macro F1 | Fixed-5 macro F1 | Balanced accuracy | Accuracy | N1-F1 | N1 eligible | Per-class pooled F1 (W,N1,N2,N3,R) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| clean_shuffled | source_only | 0.746462 | 0.746462 | 0.754806 | 0.794906 | 0.457842 | 20 | 0.8248,0.4592,0.8275,0.8301,0.8723 |
| clean_shuffled | bn_adapt | 0.731864 | 0.731864 | 0.757193 | 0.768250 | 0.425213 | 20 | 0.7833,0.4204,0.7945,0.8115,0.8762 |
| clean_shuffled | tent_pu | 0.733571 | 0.733571 | 0.758044 | 0.770706 | 0.425929 | 20 | 0.7876,0.4209,0.7961,0.8124,0.8793 |
| clean_chronological | source_only | 0.746462 | 0.746462 | 0.754806 | 0.794906 | 0.457842 | 20 | 0.8248,0.4592,0.8275,0.8301,0.8723 |
| clean_chronological | bn_adapt | 0.306670 | 0.306670 | 0.325057 | 0.423760 | 0.285310 | 20 | 0.2765,0.2924,0.5607,0.1813,0.1966 |
| clean_chronological | tent_pu | 0.304298 | 0.304298 | 0.323097 | 0.424363 | 0.285298 | 20 | 0.2751,0.2924,0.5613,0.1787,0.1881 |

### 2.2 Primary subject-macro Macro-F1 across all dev streams (mean across seeds)

| Stream | Source-Only | BN-Adapt | Tent-PU |
|---|---:|---:|---:|
| clean_shuffled | 0.746462 | 0.731864 | 0.733571 |
| clean_chronological | 0.746462 | 0.306670 | 0.304298 |
| EEG_dropout | 0.058364 | 0.213146 | 0.205901 |
| EOG_dropout | 0.390015 | 0.258111 | 0.254827 |
| EMG_dropout | 0.665206 | 0.300458 | 0.298126 |
| ECG_dropout | 0.755418 | 0.307137 | 0.304586 |
| EEG_noise | 0.329609 | 0.205752 | 0.201361 |
| EOG_noise | 0.519173 | 0.258840 | 0.256859 |
| EMG_noise | 0.718460 | 0.297255 | 0.295056 |
| ECG_noise | 0.694193 | 0.303776 | 0.301019 |

### 2.3 Primary contrasts, multiplicity-adjusted and unadjusted inference

Primary family M=6: two chronology interactions + four EEG corruption gains; Bonferroni two-sided level `1-0.05/6`. Secondary family M=12: remaining six corruption gains × two methods; level `1-0.05/12`. Point estimates are mean paired subject contrasts after seed averaging within participant; unadjusted 95% intervals are descriptive.

| Contrast | Family (M) | Point | Unadjusted 95% CI | Adjusted CI | Threshold/clause |
|---|---|---:|---|---|---|
| Chronology interaction bn_adapt | primary (6) | -0.425194 | [-0.446397, -0.402244] | [-0.452828, -0.393886] | <=-0.02 & adjusted upper<0: PASS |
| Chronology interaction tent_pu | primary (6) | -0.429273 | [-0.450385, -0.406313] | [-0.456934, -0.398164] | <=-0.02 & adjusted upper<0: PASS |
| Corruption gain bn_adapt / EEG_dropout | primary (6) | 0.154783 | [0.120463, 0.185304] | [0.105914, 0.194711] | <=-0.02 & adjusted upper<0: no |
| Corruption gain tent_pu / EEG_dropout | primary (6) | 0.147538 | [0.113293, 0.178158] | [0.099324, 0.187203] | <=-0.02 & adjusted upper<0: no |
| Corruption gain bn_adapt / EOG_dropout | secondary (12) | -0.131904 | [-0.166856, -0.098104] | [-0.182784, -0.082627] | secondary diagnostic |
| Corruption gain tent_pu / EOG_dropout | secondary (12) | -0.135188 | [-0.170164, -0.101113] | [-0.186300, -0.085053] | secondary diagnostic |
| Corruption gain bn_adapt / EMG_dropout | secondary (12) | -0.364747 | [-0.398806, -0.332019] | [-0.412936, -0.317023] | secondary diagnostic |
| Corruption gain tent_pu / EMG_dropout | secondary (12) | -0.367079 | [-0.401530, -0.333923] | [-0.415447, -0.319085] | secondary diagnostic |
| Corruption gain bn_adapt / ECG_dropout | secondary (12) | -0.448281 | [-0.476389, -0.422072] | [-0.490534, -0.411115] | secondary diagnostic |
| Corruption gain tent_pu / ECG_dropout | secondary (12) | -0.450832 | [-0.478704, -0.424618] | [-0.492591, -0.413475] | secondary diagnostic |
| Corruption gain bn_adapt / EEG_noise | primary (6) | -0.123857 | [-0.172874, -0.071910] | [-0.189917, -0.051376] | <=-0.02 & adjusted upper<0: PASS |
| Corruption gain tent_pu / EEG_noise | primary (6) | -0.128248 | [-0.177157, -0.075989] | [-0.194123, -0.055412] | <=-0.02 & adjusted upper<0: PASS |
| Corruption gain bn_adapt / EOG_noise | secondary (12) | -0.260333 | [-0.321619, -0.198422] | [-0.348314, -0.171425] | secondary diagnostic |
| Corruption gain tent_pu / EOG_noise | secondary (12) | -0.262314 | [-0.323689, -0.200516] | [-0.349935, -0.172801] | secondary diagnostic |
| Corruption gain bn_adapt / EMG_noise | secondary (12) | -0.421205 | [-0.455208, -0.382383] | [-0.468593, -0.365439] | secondary diagnostic |
| Corruption gain tent_pu / EMG_noise | secondary (12) | -0.423404 | [-0.457669, -0.384715] | [-0.471261, -0.367711] | secondary diagnostic |
| Corruption gain bn_adapt / ECG_noise | secondary (12) | -0.390417 | [-0.428073, -0.352298] | [-0.445120, -0.335673] | secondary diagnostic |
| Corruption gain tent_pu / ECG_noise | secondary (12) | -0.393174 | [-0.430681, -0.354988] | [-0.448101, -0.338384] | secondary diagnostic |

### 2.4 Diagnostics: class proportions, JS divergence, entropy, flip rate, BN affine displacement

Full per-stream/per-seed values are in `CMJ_0B_DEV_RESULTS_SUMMARY.json`. Summary for clean regimes and primary EEG corruption conditions (mean across seeds):

| Stream | Method | Predicted proportions (W,N1,N2,N3,R) | True proportions | JS div (base2) | Prediction entropy (base2) | Flip vs Source | BN affine displacement |
|---|---|---|---|---:|---:|---:|---:|
| clean_shuffled | source_only | 0.1607,0.1170,0.4014,0.1692,0.1517 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.000859 | 0.514178 | 0.000000 | 0.000000 |
| clean_shuffled | bn_adapt | 0.1470,0.1182,0.4006,0.1862,0.1480 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.001443 | 0.589115 | 0.193999 | 0.000000 |
| clean_shuffled | tent_pu | 0.1481,0.1153,0.4021,0.1859,0.1486 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.001383 | 0.579167 | 0.191921 | 0.327693 |
| clean_chronological | source_only | 0.1607,0.1170,0.4014,0.1692,0.1517 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.000859 | 0.514178 | 0.000000 | 0.000000 |
| clean_chronological | bn_adapt | 0.0472,0.1244,0.7452,0.0408,0.0424 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.130417 | 0.915587 | 0.546253 | 0.000000 |
| clean_chronological | tent_pu | 0.0467,0.1194,0.7553,0.0394,0.0393 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.135481 | 0.893772 | 0.545488 | 0.396136 |
| EEG_dropout | source_only | 0.9882,0.0072,0.0046,0.0000,0.0000 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.614516 | 0.254325 | 0.000000 | 0.000000 |
| EEG_dropout | bn_adapt | 0.0089,0.0860,0.8471,0.0012,0.0568 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.240612 | 1.182254 | 0.986548 | 0.000000 |
| EEG_dropout | tent_pu | 0.0083,0.0727,0.8694,0.0011,0.0485 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.252553 | 1.125793 | 0.987113 | 0.501396 |
| EEG_noise | source_only | 0.4375,0.1610,0.3085,0.0252,0.0679 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.189945 | 1.043972 | 0.000000 | 0.000000 |
| EEG_noise | bn_adapt | 0.0081,0.0767,0.8672,0.0112,0.0368 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.234969 | 0.921354 | 0.678898 | 0.000000 |
| EEG_noise | tent_pu | 0.0078,0.0701,0.8777,0.0106,0.0337 | 0.1751,0.1151,0.3792,0.1784,0.1522 | 0.242012 | 0.890933 | 0.678861 | 0.444328 |

### 2.5 Natural-saturation exploratory slice

Eligibility (frozen): dev_test subject with any channel full-recording raw clipped fraction >= 0.01 → **3/20** subjects: `SN018, SN098, SN111`. **Label: EXPLORATORY; never used for progression.**

| Stream | Source-Only primary | BN-Adapt primary | Tent-PU primary |
|---|---:|---:|---:|
| clean_shuffled | 0.731502 | 0.721251 | 0.723113 |
| clean_chronological | 0.731502 | 0.289951 | 0.287575 |
| EEG_dropout | 0.057858 | 0.235702 | 0.228552 |
| EOG_dropout | 0.378159 | 0.236074 | 0.234864 |
| EMG_dropout | 0.643812 | 0.284268 | 0.281931 |
| ECG_dropout | 0.745325 | 0.286716 | 0.286399 |
| EEG_noise | 0.381094 | 0.210917 | 0.205119 |
| EOG_noise | 0.468961 | 0.247489 | 0.246145 |
| EMG_noise | 0.718820 | 0.276430 | 0.277101 |
| ECG_noise | 0.636283 | 0.286381 | 0.283761 |

### 2.6 Per-subject paired gains and chronology interactions

All per-subject paired adaptation gains (seed-averaged within participant) for every stream/method are in `CMJ_0B_PER_SUBJECT_RESULTS.csv`; per-subject chronology interactions are in `CMJ_0B_CHRONOLOGY_INTERACTIONS_BY_SUBJECT.csv`. Chronology interaction per-subject table (primary macro F1):

| Subject | BN-Adapt interaction | Tent-PU interaction |
|---|---:|---:|
| SN003 | -0.455830 | -0.461511 |
| SN005 | -0.401200 | -0.408024 |
| SN007 | -0.444699 | -0.447092 |
| SN018 | -0.428668 | -0.432464 |
| SN025 | -0.386930 | -0.388340 |
| SN040 | -0.435587 | -0.436177 |
| SN048 | -0.446293 | -0.455905 |
| SN069 | -0.396031 | -0.398646 |
| SN085 | -0.449717 | -0.455797 |
| SN095 | -0.293351 | -0.300418 |
| SN098 | -0.441718 | -0.444090 |
| SN103 | -0.494904 | -0.499843 |
| SN106 | -0.486673 | -0.491713 |
| SN111 | -0.423512 | -0.430061 |
| SN123 | -0.480053 | -0.485895 |
| SN139 | -0.499426 | -0.500216 |
| SN141 | -0.423731 | -0.423210 |
| SN147 | -0.395280 | -0.401803 |
| SN149 | -0.392099 | -0.391958 |
| SN153 | -0.328170 | -0.332294 |

## 3. Progression gates and final decision

- **Gate 1 (source competence):** clean chronological Source-Only primary subject-macro Macro-F1 averaged across 3 seeds = **0.746462** (per-seed 0.744129, 0.747705, 0.747553), threshold **>=0.70** → **PASS**.
- **Gate 2 (implementation checks):** all mandatory production tests, protocol/eval verification and independent replay checks passed → **PASS**.
- **Gate 3 (failure mechanism):**
  - chronology clause (both BN-Adapt and Tent-PU interactions <=-0.02 with adjusted upper CI <0): **PASS** ({'bn_adapt': True, 'tent_pu': True}).
  - corruption clause (primary EEG conditions): {'EEG_dropout': {'per_method': {'bn_adapt': False, 'tent_pu': False}, 'pass': False}, 'EEG_noise': {'per_method': {'bn_adapt': True, 'tent_pu': True}, 'pass': True}}; overall clause pass **PASS**.
  - **Gate 3 overall: PASS**; primary qualifying mechanism recorded: **chronology** (both chronology and EEG Gaussian-noise clauses passed; secondary corruption conditions reported diagnostically only).
- **Final classification:** **PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED** (thresholds and conditions unchanged after scoring).

## 4. Limitations

- **Block-online latency:** all adaptation is block-online with 16-epoch blocks corresponding to 8 minutes of observed data; this is not strict epoch-online causality.
- **Selected Tent-PU configs:** all three seeds selected K=1, LR 1e-4/1e-4/3e-4 by validation mean of clean shuffled + chronological primary Macro-F1; K=3/Tent-PU pre-update scoring differs from official Tent final-forward semantics for K>1 (documented/tested).
- **Natural-saturation slice:** only 3/20 dev subjects eligible; exploratory only, no causal/exclusion inference.
- **Scope:** only conventional Source-Only/BN-Adapt/Tent-PU on HMC synchronized modalities; no CM-JEPA-TTA/SIGReg/SAR/EATA/READ/ATTA, no model selection on dev_test, no sealed_subject access, no new dataset acquisition.
