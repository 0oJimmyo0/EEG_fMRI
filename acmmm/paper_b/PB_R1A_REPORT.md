# PB-R1A — WEAR Real-Data Recognition, Few-Pair Transfer and Temporal Allocation Feasibility Report

**Status:** `PB_R1A_COMPLETE_VERIFIED` — CPU-only development-cohort feasibility completed under frozen pre-scoring protocol; independent no-production-import verification VERIFIED (35/35 checks, failures=0).

- **Protocol:** `acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json` SHA-256 `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; freeze commit `d191deeab75e42b0c555873383ecd80a173cf793` (protocol v3 after preserved pre-scoring/implementation failures; v1/v2 preserved).
- **Initial HEAD:** `e05ed7f063e863925a80311a7071caa78947b4ff`; branch `codex/acmmm-robust-fusion`; audit receipt SHA-256 `f6981fe4012ac1528003ce063fc35e174d91b962462e0110a32c0f31cd3e0fac`.
- **Scope/limits:** read-only existing processed WEAR development cache `sbj_1..17`; no `sbj_0`/sealed/test data, downloads of datasets/packages/checkpoints, installations, GPU, JEPA, new methodology, synthetic campaigns or historical changes. Processed features used as given; I3D receptive-field/flow/upstream-normalization scope remains `UNVERIFIED`; this is a custom 1 s continuous frame-classification protocol, not an official WEAR detection reproduction.

## 1. Data, labels, access and selection manifests

- 34/34 feature files verified against PB-N3B hashes/sizes/shapes/dtype/finite; 0 NaN/Inf/zero rows; annotation SHA-256 `83aac59f...`; 1 s nonoverlapping grid from original rows `2j` with continuous midpoint labels (0 background + 1..18 activities; half-open intervals; no exclusions).
- 17 cyclic participant-disjoint rotations; 5 labeled video-only, 5 unlabeled IMU-only, 3 unlabeled paired anchors, 4 evaluation; seeds `[42,1027,3407,67,666]`. Labels used for transfer/tuning never include anchor or target labels; privileged references separated.
- 85 label-blind/feature-blind selection manifests; nested budgets 1/3/10/30 min with equal 10 s blocks per anchor (2/6/20/60 blocks per anchor) plus all available anchor rows; manifest master SHA-256 `f31ddfca2557c0502fcbcd5b96c0ad762fa7c5dfad1aa52d87ef7b616712ae99`.

## 2. Primary all-pair recognition (native 600/2048 features; participant-averaged macro-F1)

Privileged references (marked †) use evaluation video or anchor labels and are not transfer methods; transfer rows are label-free on target anchors.

| Method | Macro-F1 mean±SD | Balanced acc | Foreground macro-F1 |
|---|---:|---:|---:|
| direct_logit_ridge | 0.0338±0.0095 | 0.0567 | 0.0041 |
| direct_logit_ridge_shuffled | 0.0295±0.0067 | 0.0528 | 0.0000 |
| historical_alignment | 0.0413±0.0135 | 0.0620 | 0.0119 |
| historical_alignment_shuffled | 0.0296±0.0067 | 0.0528 | 0.0001 |
| lightalign_ridge | 0.0337±0.0095 | 0.0566 | 0.0041 |
| lightalign_ridge_shuffled | 0.0295±0.0067 | 0.0528 | 0.0000 |
| majority | 0.0295±0.0067 | 0.0528 | 0.0000 |
| matched_labeled_imu † | 0.3567±0.0962 | 0.4305 | 0.3550 |
| procrustes | 0.0773±0.0167 | 0.0904 | 0.0495 |
| procrustes_shuffled | 0.0413±0.0063 | 0.0583 | 0.0116 |
| soft_distill | 0.1430±0.0377 | 0.1489 | 0.1173 |
| soft_distill_shuffled | 0.0506±0.0062 | 0.0632 | 0.0205 |
| supervised_fusion † | 0.4308±0.0823 | 0.4712 | 0.4229 |
| supervised_imu † | 0.3567±0.0962 | 0.4305 | 0.3550 |
| supervised_video † | 0.3140±0.0750 | 0.3249 | 0.2947 |

PCA16 diagnostic primary transfer comparisons:

| Method | Native macro-F1 | PCA16 macro-F1 |
|---|---:|---:|
| majority | 0.0295 | 0.0295 |
| lightalign_ridge | 0.0337 | 0.0836 |
| lightalign_ridge_shuffled | 0.0295 | 0.0295 |
| direct_logit_ridge | 0.0338 | 0.0844 |
| procrustes | 0.0773 | 0.1239 |
| soft_distill | 0.1430 | 0.1849 |
| historical_alignment | 0.0413 | 0.0824 |
| supervised_video | 0.3140 | 0.3042 |
| supervised_imu | 0.3567 | 0.3935 |

## 3. Development gates (frozen thresholds; no post-hoc changes)

| Gate | Observed | Threshold | Passed |
|---|---:|---:|---|
| G1 supervised video & IMU | video 0.3140; IMU 0.3567 | each >0.4000 | False |
| G2 | diff +0.0042 (+0.42 pp) [95% CI +0.0018, +0.0068] | >= 0.0500 | False |
| G3 | diff -0.0553 (-5.53 pp) [95% CI -0.0670, -0.0448] | >= 0.0500 | False |
| G4 | diff -0.0024 (-0.24 pp) [95% CI -0.0071, +0.0025] | >= 0.0300 | False |

- G2 compares all-pair native LightAlign-style ridge vs its seeded shuffled-pair control.
- G3 comparator (strongest 3-minute baseline): `soft_distill` / `uniform` at macro-F1 `0.0891`.
- Uniform comparison reported separately (not gated): 3-minute uniform macro-F1 `0.0626`; `uniform-contiguous` and `random-uniform` CIs are in `PB_R1A_RESULTS.json` / CSV.

## 4. Budget / temporal allocation curves and post-hoc selection diagnostics

Primary LightAlign-style ridge native macro-F1 by budget and selection strategy:

| Budget | Contiguous | Uniform | Random dispersed |
|---|---:|---:|---:|
| 1m | 0.0552 | 0.0621 | 0.0567 |
| 3m | 0.0538 | 0.0626 | 0.0514 |
| 10m | 0.0553 | 0.0328 | 0.0367 |
| 30m | 0.0506 | 0.0337 | 0.0356 |
| all available | 0.0337 | — | — |

Post-hoc selection diagnostics (mean over rotation×seed; labels/features never used to select):

| Cell | Actual duration s | Foreground classes present | Class redundancy | Temporal redundancy | Feature redundancy IMU / Video |
|---|---:|---:|---:|---:|---:|
| all_pair | 9126.5 | 18.00 | 0.2005 | 0.6644 | 0.1149 / 0.2061 |
| 1m_contiguous | 60.0 | 1.53 | 0.7825 | 0.9966 | 0.7242 / 0.7817 |
| 1m_uniform | 60.0 | 4.29 | 0.4848 | 0.4991 | 0.0379 / 0.1427 |
| 1m_random | 60.0 | 3.76 | 0.5387 | 0.6709 | 0.1314 / 0.2113 |
| 3m_contiguous | 180.0 | 1.53 | 0.8245 | 0.9920 | 0.7667 / 0.8230 |
| 3m_uniform | 180.0 | 9.53 | 0.3290 | 0.5328 | 0.0716 / 0.1563 |
| 3m_random | 180.0 | 9.01 | 0.3616 | 0.6733 | 0.1069 / 0.2099 |
| 10m_contiguous | 600.0 | 3.18 | 0.5690 | 0.9759 | 0.5523 / 0.6430 |
| 10m_uniform | 600.0 | 17.47 | 0.1939 | 0.6293 | 0.1132 / 0.1973 |
| 10m_random | 600.0 | 16.24 | 0.2446 | 0.6691 | 0.1146 / 0.2101 |
| 30m_contiguous | 1800.0 | 8.18 | 0.3310 | 0.9299 | 0.2584 / 0.3869 |
| 30m_uniform | 1800.0 | 18.00 | 0.1891 | 0.6701 | 0.1133 / 0.2064 |
| 30m_random | 1800.0 | 17.98 | 0.2015 | 0.6650 | 0.1150 / 0.2062 |

## 5. Regularization, equivalence, convergence, negative transfer and per-class outcomes

- **Label-free ridge regularization:** closed-form GCV over fixed alpha grid `[0.1, 0.31622776601683794, 1.0, 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0, 3162.2776601683795, 10000.0, 31622.776601683792, 100000.0]` (no evaluation labels). Native all-pair selected alpha distribution `{'31622.776601683792': 1.0}`; macro-F1 sensitivity across grid range `[0.0316, 0.0557]` (full per-alpha table in JSON/CSV).
- **Linear ridge/logit equivalence:** 34 rotation×representation matched-alpha checks; all pass at atol 1e-8: `True`; max abs logit diff `6.040e-14`; predictions equal `True`.
- **Negative transfer (native all-pair, fraction of 17 participants below comparator):** direct_logit_ridge: maj 0.06, own-shuf 0.06; historical_alignment: maj 0.00, own-shuf 0.00; lightalign_ridge: maj 0.06, own-shuf 0.06; procrustes: maj 0.00, own-shuf 0.00; soft_distill: maj 0.00, own-shuf 0.00

Per-class F1 outcomes (participant-averaged, native all-pair):

| Class | LightAlign ridge | Direct logit ridge | Supervised video† | Supervised IMU† |
|---:|---:|---:|---:|---:|
| 0 | 0.5672 | 0.5672 | 0.6618 | 0.3865 |
| 1 | 0.0012 | 0.0012 | 0.2522 | 0.4144 |
| 2 | 0.0457 | 0.0457 | 0.4287 | 0.2956 |
| 3 | 0.0180 | 0.0180 | 0.2573 | 0.2658 |
| 4 | 0.0000 | 0.0000 | 0.3929 | 0.4267 |
| 5 | 0.0003 | 0.0003 | 0.2517 | 0.3780 |
| 6 | 0.0000 | 0.0000 | 0.0888 | 0.5234 |
| 7 | 0.0000 | 0.0000 | 0.0650 | 0.2863 |
| 8 | 0.0000 | 0.0000 | 0.2040 | 0.3066 |
| 9 | 0.0000 | 0.0000 | 0.4335 | 0.5292 |
| 10 | 0.0000 | 0.0000 | 0.2365 | 0.6642 |
| 11 | 0.0000 | 0.0000 | 0.1112 | 0.2716 |
| 12 | 0.0003 | 0.0003 | 0.3017 | 0.2566 |
| 13 | 0.0000 | 0.0000 | 0.3391 | 0.4679 |
| 14 | 0.0083 | 0.0083 | 0.3865 | 0.4387 |
| 15 | 0.0000 | 0.0004 | 0.4585 | 0.1321 |
| 16 | 0.0000 | 0.0000 | 0.3826 | 0.1874 |
| 17 | 0.0000 | 0.0000 | 0.5533 | 0.2713 |
| 18 | 0.0000 | 0.0000 | 0.1604 | 0.2745 |

## 6. Verification, resources, failures and preserved limitations

- Independent verifier: `acmmm/paper_b/pbr1a/indep_verify_pbr1a.py` (no production imports); status `VERIFIED`, checks 35, failures 0; max checked numeric errors `ridge_gcv 4.420e-09` and synthetic equivalence `2.021e-14`; all other checked errors 0.0; tolerances `atol=1e-8, rtol=1e-6`; discrete exact. Covers protocol/data/manifests, role/label access, independent preprocessing, all-fit prediction reconstruction from private linear maps, representative model replay (primary all rotations; other methods sampled), metrics/aggregate/per-class/negative-transfer, 10,000-draw paired participant bootstrap, gates, CSV privacy and caps.
- Resources (all attempts incl. preserved failures): CPU `26.2353` / 50 core-h, GPU 0, new private `266635579` B / 5 GiB, public additions `4178034` B / 12 MB; dataset/package/checkpoint downloads 0, installations 0. Job manifest/ledger/accounting paths under `acmmm/paper_b/` and `acmmm/paper_b/pbr1a/`.
- **Preserved failures:** (i) audit attempt 1 job `15546624` FAILED a manifest self-hash audit check due checker comparing full hash including `manifest_sha256`; fixed in audit, failure receipt/log preserved; (ii) pre-scoring scoring attempt job `15546746` all 17 array tasks FAILED before preprocessing/model fitting on a manifest-master protocol key lookup (`manifest_master_sha256` nested under `audit_receipt`); no score produced; protocol v1 preserved and protocol v2 re-frozen/committed before any scoring; (iii) scoring attempt job `15546847` (17 tasks) FAILED/CANCELLED on a binary sklearn logistic coefficient-shape bug in a privileged matched-duration branch; no rotation output written; protocol v2 preserved, binary expansion fixed and protocol v3 re-frozen/committed before final scoring; (iv) aggregation attempt job `15548158` FAILED a nested-dict initialization bug before writing public JSON/CSV; preserved and fixed in versioned aggregator v2 with no score change; no tolerance relaxation or threshold changes.
- **Negative outcome / limitations:** report gate outcomes faithfully; all-pair gains, if any, are development-cohort descriptive feasibility only. Repeated rotations/seeds reuse participants and overlapping training pools; participant bootstrap treats 17 participant means as units, not independent windows. Offline pair-selection simulation only; no causal, real-time, wearable energy/privacy/deployment, confirmatory-significance, or official-reproduction claim. Native historical solver convergence/residual records are retained in private/public results; no claim beyond recorded solver qualification.
- **STOP after PB-R1A:** no PB-R1B/R2, new dataset acquisition, methodological redesign or subsequent experiments without new authorization.

