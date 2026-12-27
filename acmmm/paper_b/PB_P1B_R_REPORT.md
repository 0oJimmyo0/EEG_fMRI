# PB-P1B-R Targeted Correction and Final Report

**Status:** `PB_P1B_R_COMPLETE_VERIFIED` — both authorized PB-P1B scoring defects corrected; frozen original outputs preserved unchanged; independent no-production-import verification VERIFIED.

- Frozen PB-P1B protocol SHA-256: `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`; PB-P1B-R correction contract SHA-256: `8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b` (freeze commit `994041e0fd56d5ec37de89b546b6b0911f1e226c`).
- Frozen pre-correction head: `74be079d73f7f2aa4c1c8e53f378e18a7086388d`; pre-PB-P1B base: `34a9aa381aa28b67f420b7ecff0ea5be15565664`.
- Independent corrected verification: **VERIFIED** (10/10 checks, failures=0).
- Scope: PB-P1B only, CPU-only synthetic; no GPUs/downloads/installations/real data/JEPA/PB-P1C/PB-P2; no new hyperparameters, methods, or DSA optimization. Original protocol, results, receipts, audit/erratum and all 1000 frozen private systems are unchanged.

## 1. Authorized correction inventory, parity, runtime and verification

- Corrected fields/replay/parity: affected allowed metric cells checked `22600` (L 18200, condition-10 J 2400, condition-10 non-J/L population residuals 2000), condition-10 estimation-error keys `6400`; changed allowed cells `27887`; unchanged original fields checked exact `617900`; disallowed changes: 0.
- Independent public/CSV parity: public allowed changed paths `418`; corrected CSV rows `4686` vs frozen `4685` (one new allowed condition-10 J `condition_number` row); changed allowed CSV cells `3621`; unchanged CSV cells exact `337160`; disallowed changed cells 0.
- SOBI diagnostic parity: assignment matched on all corrected cells; max reported cost parity diff `0` (frozen diagnostic fields themselves copied unchanged; sweeps diff 0; orthogonality max diff `0`); Jacobi settings/assignment/cost/sweeps/orth diagnostic definitions preserved.
- Correction runtime (recorded separately; frozen timing fields left unchanged): job `15543179` 10 CPU array tasks, elapsed sum `2029` s (`0.5636` CPU core-h); in-worker corrected compute sum across 1000 systems `1013.78` s (mean `1.014` s/system, max `4.352` s); local aggregation `17.28` s; non-scoring profile projection `0.1740` CPU-h. Independent correction verifier job `15543227`: `71` s.
- Cumulative resources: CPU `6.0675` / 40 core-h; GPU 0; new private storage `115897536` / 4 GB; public additions `10619154` / 20 MB; reference source `18658939` / 100 MB; downloads 0; all failed prior attempts preserved/counted.

## 2. Corrected primary condition `2_ar_mixture_primary` Recall@1 for m={2,4,8,16,32}, arms A-L

| Arm | m=2 | m=4 | m=8 | m=16 | m=32 |
|---|---|---|---|---|---|
| A | 0.0049 | 0.0375 | 0.3286 | 0.8358 | 1.0000 |
| B | 0.0049 | 0.0375 | 0.3286 | 0.8354 | 1.0000 |
| C | 0.0037 | 0.0178 | 0.1599 | 0.9653 | 1.0000 |
| D | 0.0050 | 0.0338 | 0.2645 | 0.9017 | 1.0000 |
| E | 0.0049 | 0.0356 | 0.2911 | 0.8848 | 1.0000 |
| F | 0.0447 | 0.2375 | 0.7550 | 0.9911 | 1.0000 |
| G | 0.0704 | 0.3626 | 0.8859 | 0.9968 | 1.0000 |
| H | 0.0097 | 0.0745 | 0.4831 | 0.9596 | 1.0000 |
| I | 0.0052 | 0.0328 | 0.2487 | 0.9522 | 1.0000 |
| J | 0.2763 | 0.8093 | 0.9938 | 0.9957 | 1.0000 |
| K | 0.0217 | 0.0328 | 0.0387 | 0.0447 | 0.0466 |
| L | 0.0757 | 0.1087 | 0.1320 | 0.1487 | 0.1583 |

Primary condition 1 (`1_pb_p1_primary`) full m grid corrected Recall@1 is also in `PB_P1B_R_RESULTS.json`/CSV; both conditions retain all 100 systems per setting.

## 3. Primary m=4 paired system-level differences (condition 2; 100 paired systems; 10,000 bootstrap draws)

| Comparison | Metric | Mean diff | 95% CI low | 95% CI high | Pos/Neg/Zero |
|---|---|---:|---:|---:|---|
| G-E | recall_at_1 | 0.32699 | 0.31335 | 0.34081 | 100/0/0 |
| G-E | shared_reconstruction_error | -0.16589 | -0.17054 | -0.16125 | 0/100/0 |
| G-E | operator_commutator_residual_population | -0.03241 | -0.03369 | -0.03117 | 0/100/0 |
| G-D | recall_at_1 | 0.32879 | 0.31505 | 0.34245 | 100/0/0 |
| G-D | shared_reconstruction_error | -0.17965 | -0.18466 | -0.17466 | 0/100/0 |
| G-D | operator_commutator_residual_population | -0.03704 | -0.03848 | -0.03564 | 0/100/0 |
| G-F | recall_at_1 | 0.12504 | 0.11533 | 0.13477 | 100/0/0 |
| G-F | shared_reconstruction_error | -0.04963 | -0.05365 | -0.04587 | 0/100/0 |
| G-F | operator_commutator_residual_population | -0.00705 | -0.00735 | -0.00675 | 0/100/0 |
| G-B | recall_at_1 | 0.32507 | 0.31130 | 0.33894 | 100/0/0 |
| G-B | shared_reconstruction_error | -0.15055 | -0.15478 | -0.14622 | 0/100/0 |
| G-B | operator_commutator_residual_population | -0.02719 | -0.02842 | -0.02600 | 0/100/0 |
| G-K | recall_at_1 | 0.32980 | 0.31639 | 0.34343 | 100/0/0 |
| G-K | shared_reconstruction_error | -0.43754 | -0.45658 | -0.41918 | 0/100/0 |
| G-K | operator_commutator_residual_population | -0.02056 | -0.02137 | -0.01976 | 0/100/0 |
| G-L | recall_at_1 | 0.25386 | 0.23454 | 0.27229 | 99/1/0 |
| G-L | shared_reconstruction_error | -0.30642 | -0.32479 | -0.28768 | 0/100/0 |
| G-L | operator_commutator_residual_population | -0.00529 | -0.00567 | -0.00492 | 1/99/0 |

All primary comparison metrics with paired differences and bootstrap CIs are in `PB_P1B_R_RESULTS.json` and the G-row paired columns of `CMJ_PBP1B_R_COMPARISON_TABLE.csv`; frozen deterministic RNG `SeedSequence([20261227,cid,m,metric_index,comparison_index])` and 10,000 draws retained.

## 4. G versus powered / direct / delay-block DSA controls (unchanged exact from frozen; convergence qualifications)

| Condition | m | G Recall@1 | powered R@1 | direct R@1 | delay R@1 | powered loss | direct loss | delay loss | mean steps (p/d/db) | det+/- selected (p/d/db) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_pb_p1_primary | 4 | 1.0000 | 0.9998 | 0.9995 | 0.9966 | 0.1971 | 0.2169 | 0.2136 | 1000/1000/1000 | 53/47; 53/47; 53/47 |
| 1_pb_p1_primary | 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3188 | 0.3299 | 0.3345 | 1000/1000/1000 | 53/47; 53/47; 53/47 |
| 2_ar_mixture_primary | 4 | 0.3626 | 0.0169 | 0.1618 | 0.0727 | 0.0676 | 0.1138 | 0.0861 | 999/1000/1000 | 51/49; 39/61; 47/53 |
| 2_ar_mixture_primary | 16 | 0.9968 | 0.8888 | 0.9614 | 0.9279 | 0.2285 | 0.2736 | 0.2384 | 1000/1000/1000 | 55/45; 48/52; 52/48 |
| 8_ar_private8 | 4 | 0.0469 | 0.0034 | 0.0156 | 0.0091 | 0.8751 | 0.9690 | 0.9080 | 999/1000/1000 | 42/58; 40/60; 50/50 |
| 8_ar_private8 | 16 | 0.2239 | 0.1021 | 0.1763 | 0.1340 | 3.0558 | 3.2769 | 3.1140 | 992/1000/998 | 46/54; 55/45; 61/39 |
| 9_ar_y_delta_permuted | 4 | 0.0316 | 0.0174 | 0.0180 | 0.0194 | 0.0671 | 0.1448 | 0.0913 | 1000/1000/1000 | 47/53; 44/56; 45/55 |
| 9_ar_y_delta_permuted | 16 | 0.9220 | 0.8985 | 0.8901 | 0.8957 | 0.2287 | 0.4547 | 0.2830 | 1000/1000/1000 | 50/50; 48/52; 54/46 |

- DSA audit: 2400 controls / 14,400 restarts all valid det±1 branches, orthogonality ≤1e-10, selection minimum exact (0 tie cases); selected reasons {'max_iters': 2389, 'rel_loss_window10': 11}; restart reasons {'max_iters': 13888, 'rel_loss_window10': 512}; selected final gradient inf min/median/max 0.00010/0.00442/0.08912; no selected gradient ≤1e-8 (0); optimizer stopped by max_iters/loss plateau, retained as convergence qualification; analytic Cayley gradient relative error 5.11e-10; delay-block row order/indexing verified exact matrix error ≤1.66e-10.

## 5. All condition/m Recall@1 outcomes (all arms, including negative controls)

| Condition | m | A | B | C | D | E | F | G | H | I | J | K | L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1_pb_p1_primary | 2 | 0.005 | 0.005 | 0.003 | 1.000 | 1.000 | 1.000 | 1.000 | 0.006 | 0.005 | 1.000 | 0.215 | 0.158 |
| 1_pb_p1_primary | 4 | 0.038 | 0.038 | 0.017 | 1.000 | 1.000 | 1.000 | 1.000 | 0.050 | 0.035 | 1.000 | 0.264 | 0.223 |
| 1_pb_p1_primary | 8 | 0.331 | 0.331 | 0.158 | 1.000 | 1.000 | 1.000 | 1.000 | 0.390 | 0.229 | 1.000 | 0.298 | 0.245 |
| 1_pb_p1_primary | 16 | 0.855 | 0.855 | 0.961 | 1.000 | 1.000 | 1.000 | 1.000 | 0.942 | 0.716 | 1.000 | 0.312 | 0.242 |
| 1_pb_p1_primary | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.978 | 1.000 | 0.310 | 0.241 |
| 2_ar_mixture_primary | 2 | 0.005 | 0.005 | 0.004 | 0.005 | 0.005 | 0.045 | 0.070 | 0.010 | 0.005 | 0.276 | 0.022 | 0.076 |
| 2_ar_mixture_primary | 4 | 0.037 | 0.038 | 0.018 | 0.034 | 0.036 | 0.238 | 0.363 | 0.075 | 0.033 | 0.809 | 0.033 | 0.109 |
| 2_ar_mixture_primary | 8 | 0.329 | 0.329 | 0.160 | 0.265 | 0.291 | 0.755 | 0.886 | 0.483 | 0.249 | 0.994 | 0.039 | 0.132 |
| 2_ar_mixture_primary | 16 | 0.836 | 0.835 | 0.965 | 0.902 | 0.885 | 0.991 | 0.997 | 0.960 | 0.952 | 0.996 | 0.045 | 0.149 |
| 2_ar_mixture_primary | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.047 | 0.158 |
| 3_ar_noiseless | 4 | 0.042 | 0.042 | 0.020 | 0.038 | 0.040 | 0.278 | 0.418 | 0.085 | 0.037 | 0.874 | 0.034 | 0.122 |
| 3_ar_noiseless | 16 | 0.999 | 0.999 | 0.998 | 0.997 | 0.998 | 1.000 | 1.000 | 0.999 | 0.987 | 1.000 | 0.047 | 0.165 |
| 4_ar_noise03 | 4 | 0.018 | 0.018 | 0.009 | 0.016 | 0.017 | 0.079 | 0.122 | 0.031 | 0.017 | 0.309 | 0.016 | 0.054 |
| 4_ar_noise03 | 16 | 0.126 | 0.126 | 0.602 | 0.165 | 0.149 | 0.286 | 0.339 | 0.211 | 0.294 | 0.311 | 0.025 | 0.081 |
| 5_ar_unpaired16 | 4 | 0.037 | 0.037 | 0.018 | 0.023 | 0.027 | 0.030 | 0.074 | 0.039 | 0.033 | 0.792 | 0.003 | 0.005 |
| 5_ar_unpaired16 | 16 | 0.792 | 0.791 | 0.955 | 0.906 | 0.906 | 0.942 | 0.980 | 0.960 | 0.942 | 0.992 | 0.005 | 0.008 |
| 6_ar_unpaired512 | 4 | 0.038 | 0.038 | 0.018 | 0.037 | 0.037 | 0.534 | 0.642 | 0.127 | 0.031 | 0.811 | 0.328 | 0.541 |
| 6_ar_unpaired512 | 16 | 0.842 | 0.841 | 0.963 | 0.870 | 0.860 | 0.993 | 0.996 | 0.942 | 0.948 | 0.996 | 0.397 | 0.611 |
| 7_ar_repeated_delta025 | 4 | 0.038 | 0.038 | 0.018 | 0.034 | 0.036 | 0.032 | 0.035 | 0.036 | 0.036 | 0.038 | 0.002 | 0.001 |
| 7_ar_repeated_delta025 | 16 | 0.838 | 0.837 | 0.967 | 0.902 | 0.886 | 0.917 | 0.932 | 0.927 | 0.935 | 0.837 | 0.002 | 0.002 |
| 8_ar_private8 | 4 | 0.009 | 0.009 | 0.003 | 0.008 | 0.008 | 0.027 | 0.047 | 0.015 | 0.008 | 0.167 | 0.004 | 0.012 |
| 8_ar_private8 | 16 | 0.128 | 0.128 | 0.104 | 0.098 | 0.108 | 0.178 | 0.224 | 0.151 | 0.108 | 0.272 | 0.007 | 0.024 |
| 9_ar_y_delta_permuted | 4 | 0.037 | 0.037 | 0.018 | 0.034 | 0.036 | 0.028 | 0.032 | 0.034 | 0.034 | 0.031 | 0.001 | 0.001 |
| 9_ar_y_delta_permuted | 16 | 0.836 | 0.836 | 0.965 | 0.903 | 0.886 | 0.923 | 0.922 | 0.930 | 0.954 | 0.904 | 0.002 | 0.002 |
| 10_ar_temporal_permutation | 4 | 0.037 | 0.038 | 0.018 | 0.068 | 0.058 | 0.064 | 0.076 | 0.075 | 0.035 | 0.181 | 0.005 | 0.009 |
| 10_ar_temporal_permutation | 16 | 0.836 | 0.835 | 0.965 | 0.950 | 0.900 | 0.948 | 0.960 | 0.960 | 0.943 | 0.926 | 0.008 | 0.014 |

**Condition effects (descriptive; corrected outputs):**
- Unpaired scaling: condition 5 (16 trajectories) vs condition 6 (512 trajectories) at m=4: G Recall@1 `0.0745` vs `0.6418`; at m=16 `0.9801` vs `0.9965`.
- Private dimensions (condition 8, L=24, private dim 8): G Recall@1 m=4/m=16 `0.0469`/`0.2239`; L `0.0124`/`0.0237`.
- Repeated modes (condition 7, all δ=0.25): G `0.0347`/`0.9321`, K `0.0016`/`0.0020` — negative control/repeated-mode failure retained.
- Dynamics mismatch (condition 9, permuted y δ): G `0.0316`/`0.9220`, J `0.0310`/`0.9035`; L `0.0014`/`0.0020`.
- Temporal permutation (condition 10, corrected finite-T population): G empirical `0.0764`/`0.9595`, H empirical unchanged `0.0750`/`0.9598`, corrected J `0.1809`/`0.9255`; empirical H/G scores preserved and their residual covariance reflects finite-T uniform permutation (`Γ_perm` nonzero), not zero-signal destruction.
- Noisy/noiseless scale controls and repeated/permuted/negative outcomes are reported for all arms; no outcome selection or test tuning. Full Recall@5/MRR/shared error/anchor residual/operator residual/rank/nullity/conditioning/SOBI fields are in `PB_P1B_R_RESULTS.json` and `CMJ_PBP1B_R_COMPARISON_TABLE.csv`.

## 6. Frozen-to-corrected changes for J and L

### Method L (all conditions; affected W-dependent fields only)

| Condition | m | Recall@1 F→C | Shared err F→C | Anchor MSE F→C | Arm op res F→C | Pop op res F→C |
|---|---:|---|---|---|---|---|
| 1_pb_p1_primary | 4 | 0.2202→0.2234 | 0.9444→0.9448 | 10.0153→10.0246 | 4.3510→4.3827 | 4.3418→4.3802 |
| 1_pb_p1_primary | 16 | 0.2424→0.2416 | 0.8832→0.8834 | 11.8062→11.8264 | 2.0233→2.0045 | 2.0145→2.0034 |
| 2_ar_mixture_primary | 4 | 0.1107→0.1087 | 1.0225→1.0263 | 11.7749→11.7825 | 0.0307→0.0306 | 0.0142→0.0143 |
| 2_ar_mixture_primary | 16 | 0.1491→0.1487 | 0.9610→0.9618 | 13.6758→13.6852 | 0.0306→0.0305 | 0.0140→0.0142 |
| 3_ar_noiseless | 4 | 0.1237→0.1219 | 1.0222→1.0241 | 11.4563→11.4647 | 0.0308→0.0306 | 0.0143→0.0145 |
| 3_ar_noiseless | 16 | 0.1642→0.1651 | 0.9589→0.9587 | 13.3956→13.4041 | 0.0309→0.0308 | 0.0142→0.0144 |
| 4_ar_noise03 | 4 | 0.0535→0.0541 | 1.0656→1.0653 | 13.4052→13.4117 | 0.0301→0.0300 | 0.0131→0.0133 |
| 4_ar_noise03 | 16 | 0.0809→0.0809 | 0.9836→0.9835 | 15.2645→15.2671 | 0.0301→0.0300 | 0.0131→0.0133 |
| 5_ar_unpaired16 | 4 | 0.0047→0.0048 | 1.2851→1.2856 | 17.7956→17.9074 | 0.2332→0.2322 | 0.0810→0.0827 |
| 5_ar_unpaired16 | 16 | 0.0079→0.0079 | 1.2322→1.2368 | 21.1711→21.3272 | 0.2322→0.2312 | 0.0800→0.0816 |
| 6_ar_unpaired512 | 4 | 0.5426→0.5410 | 0.7362→0.7379 | 6.6558→6.6582 | 0.0078→0.0078 | 0.0035→0.0035 |
| 6_ar_unpaired512 | 16 | 0.6110→0.6107 | 0.6911→0.6913 | 7.4457→7.4476 | 0.0078→0.0078 | 0.0035→0.0036 |
| 7_ar_repeated_delta025 | 4 | 0.0014→0.0014 | 1.3495→1.3509 | 18.6391→18.6381 | 0.0278→0.0278 | 0.0000→0.0000 |
| 7_ar_repeated_delta025 | 16 | 0.0022→0.0022 | 1.3115→1.3114 | 23.4513→23.4634 | 0.0277→0.0277 | 0.0000→0.0000 |
| 8_ar_private8 | 4 | 0.0124→0.0124 | 1.1884→1.1876 | 25.6115→25.6534 | 0.0668→0.0662 | 0.0304→0.0309 |
| 8_ar_private8 | 16 | 0.0236→0.0237 | 1.0982→1.0990 | 30.8736→30.9319 | 0.0670→0.0664 | 0.0304→0.0308 |
| 9_ar_y_delta_permuted | 4 | 0.0014→0.0014 | 1.3629→1.3633 | 18.6802→18.6968 | 0.0309→0.0307 | 0.0143→0.0145 |
| 9_ar_y_delta_permuted | 16 | 0.0020→0.0020 | 1.3348→1.3357 | 23.8206→23.8409 | 0.0308→0.0306 | 0.0144→0.0146 |
| 10_ar_temporal_permutation | 4 | 0.0084→0.0086 | 1.2407→1.2422 | 16.1670→16.1778 | 0.0258→0.0258 | 0.0000→0.0071 |
| 10_ar_temporal_permutation | 16 | 0.0139→0.0140 | 1.1833→1.1839 | 19.7501→19.7672 | 0.0260→0.0260 | 0.0000→0.0069 |

L unchanged fields exactly preserved: identification K0 diagnostics, `method_peak_working_bytes`, spectral/SOBI diagnostic values, timing/serialization metadata. Corrected SOBI synthetic nonidentity-whitening recovery verified `max|W-W_true| ≤1e-8` (frozen failed); assignment matched; Jacobi sweeps parity exact 0 diff; cost/orth tiny cross-node decimal differences recorded only in separately recomputed parity checks, frozen diagnostic fields unchanged.

### Condition-10 method J (200 system-m cells corrected; all other conditions J unchanged exact)

| m | Metric | Frozen | Corrected |
|---:|---|---:|---:|
| 4 | recall_at_1 | 0.037505 | 0.180938 |
| 4 | recall_at_5 | 0.119287 | 0.433169 |
| 4 | mrr | 0.090313 | 0.306077 |
| 4 | shared_reconstruction_error | 0.870403 | 0.775836 |
| 4 | anchor_residual_mse | 0.000002 | 0.000004 |
| 4 | operator_commutator_residual_arm | 0.000000 | 0.000948 |
| 4 | operator_commutator_residual_population | 0.000000 | 0.000948 |
| 4 | identification_rank | 64.000000 | 256.000000 |
| 4 | identification_nullity | 192.000000 | 0.000000 |
| 4 | smallest_singular_value | 0.000000 | 0.000000 |
| 4 | condition_number | NA | 26465431.179044 |
| 16 | recall_at_1 | 0.835396 | 0.925503 |
| 16 | recall_at_5 | 0.925820 | 0.976162 |
| 16 | mrr | 0.876623 | 0.948292 |
| 16 | shared_reconstruction_error | 0.607950 | 0.493484 |
| 16 | anchor_residual_mse | 0.007287 | 0.010921 |
| 16 | operator_commutator_residual_arm | 0.000000 | 0.004601 |
| 16 | operator_commutator_residual_population | 0.000000 | 0.004601 |
| 16 | identification_rank | 256.000000 | 256.000000 |
| 16 | identification_nullity | 0.000000 | 0.000000 |
| 16 | smallest_singular_value | 0.002408 | 0.003135 |
| 16 | condition_number | 1689442.363533 | 2607.595030 |

### Condition-10 population operator estimation errors (selected; all 64 keys corrected)

| Key | Frozen summary | Corrected mean±std (100 systems) |
|---|---|---|
| G_direct_x_h2_abs | 0.230045 | 0.13621±0.00643 |
| G_direct_x_h2_rel | absent/None | 0.724719±0.0342 |
| E_powered_x_h2_abs | 0.0228803 | 0.171299±0.00286 |
| E_powered_x_h2_rel | absent/None | 0.911415±0.0152 |
| H_shuffled_direct_x_h2_abs | 0.228696 | 0.136119±0.00637 |
| H_shuffled_direct_x_h2_rel | absent/None | 0.724236±0.0339 |
| I_random_conjugated_x_h2_abs | 0.230045 | 0.215677±0.0116 |
| I_random_conjugated_x_h2_rel | absent/None | 1.14754±0.0617 |

Condition-10 all-arm `operator_commutator_residual_population` changed from identically 0 to nonzero for A-L; corrected condition10 J rank at m=4 became full 256 (was 64). H/G empirical operators and scores preserved; only their population-reference residuals/errors corrected. All other condition-10 arm metrics unchanged exact.

## 7. Convergence qualifications, costs, correction limitations and negative outcomes

- SOBI convergence qualification (unchanged): deterministic Jacobi hit 100-sweep limit on `153` system-m entries (`75` unique systems) by condition `{'2_ar_mixture_primary': 5, '4_ar_noise03': 8, '5_ar_unpaired16': 16, '7_ar_repeated_delta025': 38, '8_ar_private8': 22, '9_ar_y_delta_permuted': 4, '10_ar_temporal_permutation': 60}`; orthogonality max ≤`5.27e-14`. Corrected W uses same preserved Jacobi settings/sweeps; no extra optimization or tolerance relaxation.
- DSA convergence qualification (unchanged): 2389/2400 selected restarts stopped at max_iters and 11 at loss plateau; 0 selected gradients ≤1e-8 (min `0.0001018`); det± branches and selection rules verified; no extra DSA optimization performed.
- Limitation: finite-T permutation population is T=128 constant-lag covariance; H/G empirical residual covariance is described rather than zero; correction is limited to the two authorized defects. Method L remains weak in repeated-mode/delta-mismatch/low-anchor conditions; condition-10 K/L remain low; H/I negative controls remain low; no hyperparameter tuning or method redesign was performed.
- Cost/caps: cumulative CPU `6.0675`/40 core-h; correction job CPU `0.5636` core-h; correction runtime separately `1013.78` worker-s; private `115897536` B/4 GB; public `10619154` B/20 MB; GPU 0. Original failures preserved/counted; no private data/raw arrays committed.

## 8. Independent verification summary

- PASS `contract_pins_and_original_historical_hashes_unchanged`
- PASS `corrected_sobi_synthetic_and_condition10_identity`
- PASS `complete_affected_inventory_and_unchanged_field_exact_parity`
- PASS `representative_corrected_replay_every_condition_m`
- PASS `corrected_public_metadata`
- PASS `corrected_public_affected_inventory_and_unaffected_exact_parity`
- PASS `corrected_aggregate_summaries_independent_reconstruction`
- PASS `corrected_paired_differences_10000_bootstrap_independent_reconstruction`
- PASS `corrected_DSA_lambda_grids_exact_frozen_parity`
- PASS `corrected_csv_reconstruction_and_unaffected_cell_parity`

STOP after verified PB-P1B-R closeout. No PB-P1C/PB-P2, real data, GPU, downloads, installations, JEPA training or methodology redesign.
