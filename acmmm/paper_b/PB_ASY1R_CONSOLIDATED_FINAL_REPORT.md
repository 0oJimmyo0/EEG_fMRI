# ACM MM 2027 Paper B — PB-ASY1R Correctability versus Predictive Capacity Consolidated Final Report

**Status:** implementation/training/evaluation/benchmark and independent verification `VERIFIED`; descriptive only, executor only, no literature review, methodology redesign, architecture search, tuning, research decision, ASY2 or subsequent experiments.

**Repository / branch / base HEAD:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `1fb117fe773365cd1df9ad3007837528ac4c85db`. Prior PB-N1–PB-L1 and PB-ASY0/ASY1 public/private evidence preserved read-only.

**Frozen machine-readable protocol:** `acmmm/paper_b/pbasy1r/CMJ_PBASY1R_PROTOCOL_FROZEN.json` SHA-256 `b2a5753e2353d20d8421490645fdf20886c775667b4f9fbbe6e665588d8a2c6a` (frozen before new-arm outcome scoring at commit `20168d3`). Official reference pins reused unchanged: S5 `3c18fdb6b06414da35e77b94b9cd855f6a95ef17`, Mamba `e9594ce1c732d97440f0332fdc43170a2294dbfa`, MiniROAD `8307131c1304952d786116ed477c267320ad58f1`, WEAR `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`.

**Scope, provenance and claim limits:** WEAR development `sbj_1..17` standardized caches and original PB-N3B rotations; train only original backbone-training groups, policy-fit groups reserved untouched, evaluate only original G_k; seeds `[42,1027,3407,67,666]`; no test/`sbj_0` access; zero dataset/checkpoint downloads; no new reference source fetch. Synthetic delivery delays are distinguished from measured A6000 execution overhead. Descriptive only: no physical sensing, energy-saving, strict end-to-end causality/real-time, confirmatory-significance, competitor-equivalence or publication-success claim; shared-training dependence across rotations acknowledged. I3D internal receptive-field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used.

## Task 1 — Matched architecture diagnosis

All new arms reuse original splits, frozen PB-N3C preprocessing, AdamW recipe (lr 1e-3, weight decay 1e-4, foreach=False), 20 fixed epochs, chunk 128 detached-state truncated-gradient semantics, identical ASY1 IID uniform `[0,8]` training delay schedules for R1–R3 and zero-delay-only schedules for R4–R6, and identical evaluation delay traces across arms/seeds. No expensive-modality feedback enters correctable recurrence c_t/a_t/P_t; readout changes affect only logits. Historical M2–M5 were recovered read-only with parity checks; no old artifacts were copied or modified.

### Arm parameter counts and training costs

| Arm | Description | Parameters | Runs | Training seconds mean | min | max | total | Updates/run |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | historical synchronous multimodal privileged GRU | 490387 | 20 | 24.48 | 22.48 | 26.20 | 489.63 | 7660 |
| M3 | historical arrival-time GRU | 490771 | 20 | 30.61 | 28.19 | 32.88 | 612.25 | 7660 |
| M4 | historical delay-conditioned GRU | 491155 | 20 | 31.08 | 28.62 | 33.28 | 621.51 | 7660 |
| M5 | historical timestamp-correctable transport recurrence | 476692 | 20 | 73.40 | 67.92 | 78.38 | 1467.91 | 7660 |
| R1 | M5 recurrence + LN(c),LN(m) MLP GELU readout | 507668 | 20 | 82.29 | 76.51 | 90.87 | 1645.86 | 8160.0 |
| R2 | M5 recurrence + LN(c),LN(m) interaction [u;v;u*v] readout (primary candidate) | 524052 | 20 | 81.87 | 75.71 | 87.85 | 1637.49 | 8160.0 |
| R3 | M4 delay-conditioned GRU + LayerNorm(hidden) MLP GELU readout | 507923 | 20 | 35.98 | 33.29 | 38.49 | 719.54 | 8160.0 |
| R4 | original M5 architecture trained zero-delay only | 476692 | 20 | 63.47 | 58.69 | 68.06 | 1269.38 | 8160.0 |
| R5 | R2 architecture trained zero-delay only | 524052 | 20 | 71.58 | 66.54 | 76.83 | 1431.54 | 8160.0 |
| R6 | original M4 architecture trained zero-delay only | 491155 | 20 | 31.10 | 28.94 | 33.96 | 621.99 | 8160.0 |

- Historical M2–M5 parity: **VERIFIED** — 80 checkpoints hash/meta/recipe verified; 2380 participant-arm metric reconstructions max abs `8.882e-16` with violations `0`; 140 old logit configs sha/checkpoint links verified; ledger equal-availability/trace checks passed `True`; old M7 parity max abs `3.052e-05`.

### Primary contrasts at primary delay regime fixed4

| Contrast | Metric | Mean diff | 95% CI | positive/negative/zero (n) | median diff |
|---|---|---:|---|---|---:|
| R2-M4 | macro_f1_19 | -0.053763 | [-0.036422, -0.072165] | 1/16/0 (17) | -0.048711 |
| R2-M4 | ce | +0.813428 | [1.154857, 0.574635] | 17/0/0 (17) | +0.659988 |
| R2-M4 | accuracy | -0.036330 | [-0.025347, -0.049905] | 0/17/0 (17) | -0.029385 |
| R2-M4 | transition_f1 | -0.000109 | [0.011882, -0.013018] | 9/8/0 (17) | +0.001987 |
| R2-M4 | transition_accuracy | +0.023882 | [0.041160, 0.006935] | 11/5/1 (17) | +0.027451 |
| R2-M4 | transition_ce | +1.160932 | [1.406687, 0.954218] | 17/0/0 (17) | +1.042911 |
| R2-M4 | latency_mean_ms | +0.395663 | [0.396785, 0.394517] | 17/0/0 (17) | +0.397900 |
| R2-M4 | throughput_updates_per_sec | -826.405974 | [-819.229223, -833.658911] | 0/17/0 (17) | -821.033966 |
| R2-R3 | macro_f1_19 | -0.023472 | [-0.040467, -0.007541] | 5/12/0 (17) | -0.022343 |
| R2-R3 | ce | +0.350075 | [0.282404, 0.419653] | 17/0/0 (17) | +0.311481 |
| R2-R3 | accuracy | -0.017171 | [-0.028817, -0.007243] | 5/12/0 (17) | -0.016374 |
| R2-R3 | transition_f1 | -0.004018 | [-0.014068, 0.006223] | 8/9/0 (17) | -0.002912 |
| R2-R3 | transition_accuracy | +0.012449 | [-0.002403, 0.026949] | 11/6/0 (17) | +0.014286 |
| R2-R3 | transition_ce | +0.518963 | [0.379080, 0.665714] | 17/0/0 (17) | +0.509258 |
| R2-R3 | latency_mean_ms | +0.323858 | [0.322923, 0.324776] | 17/0/0 (17) | +0.325363 |
| R2-R3 | throughput_updates_per_sec | -594.591310 | [-599.572482, -589.461698] | 0/17/0 (17) | -591.848753 |

All unordered applicable-arm pairwise contrasts (10 arms at fixed0, 7 arms at other regimes), anonymous sorted paired deltas and participant consistency counts are in `PB_ASY1R_RESULTS.json` and the comparison CSV; requested secondary contrasts are summarized below (Macro-F1 and CE).

| Requested contrast | Regime | Macro-F1 mean diff [95% CI] | pos/neg/zero | CE mean diff | Accuracy diff | Transition-F1 diff |
|---|---|---|---:|---:|---:|---:|
| R2-M5 | fixed0 | -0.022197 [0.000697, -0.049920] | 6/11/0 | -0.826849 | -0.017567 | +0.016828 |
| R2-M5 | fixed1 | -0.030002 [-0.010720, -0.052169] | 3/14/0 | -0.305245 | -0.022223 | +0.015912 |
| R2-M5 | fixed2 | -0.033770 [-0.017368, -0.052131] | 3/14/0 | +0.060472 | -0.023363 | +0.011207 |
| R2-M5 | fixed4 | -0.034470 [-0.017700, -0.054971] | 2/15/0 | +0.499760 | -0.020933 | -0.006471 |
| R2-M5 | fixed8 | -0.025759 [0.000915, -0.056865] | 7/10/0 | +0.809226 | -0.007461 | -0.042990 |
| R2-M5 | iid_uniform_0_8 | -0.036786 [-0.020936, -0.055427] | 1/16/0 | +0.351465 | -0.023716 | -0.000178 |
| R2-M5 | correlated_0_8 | -0.037589 [-0.021575, -0.057391] | 2/15/0 | +0.321848 | -0.020560 | -0.005330 |
| R2-R1 | fixed0 | -0.001478 [0.010853, -0.014760] | 10/7/0 | +0.133066 | -0.004574 | -0.003777 |
| R2-R1 | fixed1 | -0.001404 [0.010777, -0.014441] | 10/7/0 | +0.135070 | -0.004516 | -0.007015 |
| R2-R1 | fixed2 | -0.001421 [0.010277, -0.014043] | 10/7/0 | +0.137187 | -0.004526 | -0.006669 |
| R2-R1 | fixed4 | -0.002374 [0.009108, -0.014882] | 10/7/0 | +0.141398 | -0.004748 | -0.004381 |
| R2-R1 | fixed8 | -0.002179 [0.008936, -0.014048] | 10/7/0 | +0.153280 | -0.005185 | -0.001894 |
| R2-R1 | iid_uniform_0_8 | -0.001497 [0.010294, -0.014110] | 10/7/0 | +0.135675 | -0.004831 | -0.003923 |
| R2-R1 | correlated_0_8 | -0.002490 [0.009033, -0.014890] | 10/7/0 | +0.141177 | -0.005108 | -0.002361 |
| R1-M5 | fixed0 | -0.020718 [0.001214, -0.046832] | 5/12/0 | -0.959915 | -0.012993 | +0.020605 |
| R1-M5 | fixed1 | -0.028598 [-0.009970, -0.049120] | 4/13/0 | -0.440316 | -0.017706 | +0.022927 |
| R1-M5 | fixed2 | -0.032349 [-0.016144, -0.048365] | 3/14/0 | -0.076715 | -0.018837 | +0.017876 |
| R1-M5 | fixed4 | -0.032096 [-0.014498, -0.048920] | 4/13/0 | +0.358362 | -0.016185 | -0.002090 |
| R1-M5 | fixed8 | -0.023580 [0.003968, -0.052012] | 6/11/0 | +0.655946 | -0.002276 | -0.041097 |
| R1-M5 | iid_uniform_0_8 | -0.035289 [-0.018556, -0.050995] | 4/13/0 | +0.215790 | -0.018885 | +0.003745 |
| R1-M5 | correlated_0_8 | -0.035099 [-0.018544, -0.050908] | 3/14/0 | +0.180670 | -0.015452 | -0.002970 |
| R5-R6 | fixed0 | -0.074578 [-0.100561, -0.048519] | 3/14/0 | +1.037978 | -0.056058 | -0.016984 |
| R4-R6 | fixed0 | -0.049929 [-0.064519, -0.036174] | 1/16/0 | +0.671682 | -0.037669 | -0.001227 |
| M5-R4 | fixed0 | -0.042237 [-0.061805, -0.022985] | 4/13/0 | +1.105979 | -0.026720 | -0.036858 |
| R2-R5 | fixed0 | -0.039785 [-0.057764, -0.021914] | 1/16/0 | -0.087166 | -0.025898 | -0.004273 |
| M4-R6 | fixed0 | -0.058322 [-0.080524, -0.036783] | 2/15/0 | +0.138813 | -0.044229 | -0.003914 |
| R2-R3_all_regimes | fixed0 | -0.026988 [-0.042587, -0.011785] | 3/14/0 | +0.365650 | -0.020425 | -0.006119 |
| R2-R3_all_regimes | fixed1 | -0.028732 [-0.044291, -0.013942] | 4/13/0 | +0.375722 | -0.021693 | -0.009315 |
| R2-R3_all_regimes | fixed2 | -0.027279 [-0.042862, -0.012395] | 4/13/0 | +0.370503 | -0.020032 | -0.008066 |
| R2-R3_all_regimes | fixed4 | -0.023472 [-0.040467, -0.007541] | 5/12/0 | +0.350075 | -0.017171 | -0.004018 |
| R2-R3_all_regimes | fixed8 | -0.019234 [-0.034636, -0.004738] | 5/12/0 | +0.313764 | -0.013604 | +0.005785 |
| R2-R3_all_regimes | iid_uniform_0_8 | -0.029954 [-0.046813, -0.014089] | 4/13/0 | +0.318473 | -0.019166 | +0.005270 |
| R2-R3_all_regimes | correlated_0_8 | -0.030776 [-0.047457, -0.014688] | 4/13/0 | +0.338209 | -0.019957 | +0.001885 |
| R2-M4_all_regimes | fixed0 | -0.056040 [-0.037772, -0.075736] | 2/15/0 | +0.811998 | -0.037727 | -0.017343 |
| R2-M4_all_regimes | fixed1 | -0.056551 [-0.038655, -0.076109] | 2/15/0 | +0.816075 | -0.037967 | -0.006546 |
| R2-M4_all_regimes | fixed2 | -0.057144 [-0.039305, -0.076551] | 2/15/0 | +0.820945 | -0.038274 | -0.004743 |
| R2-M4_all_regimes | fixed4 | -0.053763 [-0.036422, -0.072165] | 1/16/0 | +0.813428 | -0.036330 | -0.000109 |
| R2-M4_all_regimes | fixed8 | -0.044879 [-0.028513, -0.062351] | 2/15/0 | +0.787490 | -0.031122 | +0.004046 |
| R2-M4_all_regimes | iid_uniform_0_8 | -0.060749 [-0.046251, -0.078108] | 0/17/0 | +0.791234 | -0.039327 | +0.004168 |
| R2-M4_all_regimes | correlated_0_8 | -0.059812 [-0.042911, -0.079230] | 1/16/0 | +0.807770 | -0.039487 | -0.001726 |

### All-arm performance summaries (participant-mean 19-class Macro-F1 / CE / accuracy / transition F1)

| Regime | Arm | Macro-F1 | CE | Accuracy | Transition F1 | Transition accuracy | Transition CE |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed0 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| fixed0 | M3 | 0.634256 | 1.289440 | 0.724696 | 0.127054 | 0.360666 | 3.496924 |
| fixed0 | M4 | 0.641073 | 1.257765 | 0.729145 | 0.138260 | 0.358839 | 3.505113 |
| fixed0 | M5 | 0.607229 | 2.896612 | 0.708985 | 0.104089 | 0.319204 | 8.543372 |
| fixed0 | R1 | 0.586511 | 1.936697 | 0.695992 | 0.124694 | 0.346411 | 4.794151 |
| fixed0 | R2 | 0.585033 | 2.069763 | 0.691418 | 0.120917 | 0.336063 | 4.766153 |
| fixed0 | R3 | 0.612021 | 1.704113 | 0.711843 | 0.127035 | 0.361390 | 4.128476 |
| fixed0 | R4 | 0.649466 | 1.790633 | 0.735705 | 0.140947 | 0.373172 | 5.525373 |
| fixed0 | R5 | 0.624818 | 2.156929 | 0.717315 | 0.125190 | 0.340401 | 5.844745 |
| fixed0 | R6 | 0.699395 | 1.118951 | 0.773374 | 0.142174 | 0.350141 | 4.380645 |
| fixed1 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| fixed1 | M3 | 0.636476 | 1.293899 | 0.724998 | 0.111700 | 0.315312 | 3.853323 |
| fixed1 | M4 | 0.640188 | 1.269489 | 0.727728 | 0.112452 | 0.308268 | 3.871956 |
| fixed1 | M5 | 0.613638 | 2.390809 | 0.711984 | 0.089994 | 0.274780 | 7.867478 |
| fixed1 | R1 | 0.585040 | 1.950493 | 0.694278 | 0.112921 | 0.323690 | 5.084282 |
| fixed1 | R2 | 0.583637 | 2.085564 | 0.689761 | 0.105906 | 0.306072 | 5.088035 |
| fixed1 | R3 | 0.612369 | 1.709841 | 0.711454 | 0.115221 | 0.318203 | 4.477714 |
| fixed2 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| fixed2 | M3 | 0.635345 | 1.300955 | 0.723199 | 0.100017 | 0.281269 | 4.133352 |
| fixed2 | M4 | 0.639118 | 1.282729 | 0.726210 | 0.101609 | 0.273558 | 4.159518 |
| fixed2 | M5 | 0.615744 | 2.043202 | 0.711299 | 0.085660 | 0.256806 | 6.951017 |
| fixed2 | R1 | 0.583395 | 1.966487 | 0.692462 | 0.103536 | 0.305530 | 5.283234 |
| fixed2 | R2 | 0.581974 | 2.103674 | 0.687936 | 0.096866 | 0.287475 | 5.311146 |
| fixed2 | R3 | 0.609253 | 1.733171 | 0.707967 | 0.104933 | 0.283870 | 4.762955 |
| fixed4 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| fixed4 | M3 | 0.625902 | 1.347795 | 0.714742 | 0.088517 | 0.260327 | 4.405932 |
| fixed4 | M4 | 0.631593 | 1.329370 | 0.720055 | 0.085691 | 0.252715 | 4.428250 |
| fixed4 | M5 | 0.612300 | 1.643037 | 0.704658 | 0.092054 | 0.264112 | 5.272018 |
| fixed4 | R1 | 0.580204 | 2.001399 | 0.688473 | 0.089964 | 0.285655 | 5.532193 |
| fixed4 | R2 | 0.577829 | 2.142798 | 0.683726 | 0.085583 | 0.276598 | 5.589182 |
| fixed4 | R3 | 0.601301 | 1.792723 | 0.700897 | 0.089600 | 0.264148 | 5.070219 |
| fixed8 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| fixed8 | M3 | 0.618433 | 1.418620 | 0.706006 | 0.078242 | 0.248069 | 4.685485 |
| fixed8 | M4 | 0.612168 | 1.437369 | 0.704354 | 0.074742 | 0.240077 | 4.735091 |
| fixed8 | M5 | 0.593048 | 1.415633 | 0.680693 | 0.121779 | 0.305414 | 3.632206 |
| fixed8 | R1 | 0.569468 | 2.071579 | 0.678417 | 0.080682 | 0.279785 | 5.738543 |
| fixed8 | R2 | 0.567289 | 2.224859 | 0.673232 | 0.078788 | 0.265761 | 5.842568 |
| fixed8 | R3 | 0.586523 | 1.911095 | 0.686836 | 0.073003 | 0.249497 | 5.381284 |
| iid_uniform_0_8 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| iid_uniform_0_8 | M3 | 0.636501 | 1.333884 | 0.722939 | 0.091631 | 0.280380 | 4.282428 |
| iid_uniform_0_8 | M4 | 0.640450 | 1.324193 | 0.724836 | 0.089485 | 0.271739 | 4.299971 |
| iid_uniform_0_8 | M5 | 0.616487 | 1.763962 | 0.709225 | 0.093831 | 0.281187 | 5.540509 |
| iid_uniform_0_8 | R1 | 0.581198 | 1.979753 | 0.690340 | 0.097577 | 0.305712 | 5.277521 |
| iid_uniform_0_8 | R2 | 0.579701 | 2.115427 | 0.685509 | 0.093654 | 0.293472 | 5.308082 |
| iid_uniform_0_8 | R3 | 0.609654 | 1.796954 | 0.704675 | 0.088383 | 0.275339 | 4.999763 |
| correlated_0_8 | M2 | 0.699890 | 1.146082 | 0.774324 | 0.134188 | 0.337117 | 4.414976 |
| correlated_0_8 | M3 | 0.634012 | 1.338017 | 0.719649 | 0.088486 | 0.272275 | 4.286851 |
| correlated_0_8 | M4 | 0.636775 | 1.330557 | 0.722598 | 0.093991 | 0.268196 | 4.317816 |
| correlated_0_8 | M5 | 0.614552 | 1.816480 | 0.703671 | 0.097595 | 0.281803 | 5.557547 |
| correlated_0_8 | R1 | 0.579453 | 1.997150 | 0.688219 | 0.094626 | 0.299572 | 5.348628 |
| correlated_0_8 | R2 | 0.576963 | 2.138328 | 0.683111 | 0.092265 | 0.286334 | 5.388903 |
| correlated_0_8 | R3 | 0.607738 | 1.800119 | 0.703068 | 0.090379 | 0.273829 | 4.987971 |

## Task 2 — Optimized bounded-suffix chronological replay baseline

Bounded-suffix replay for M5/R2 caches the memory state immediately before the earliest affected timestamp (ring length D+1=9, D=8), pending origin c_s/P_s (max 8, deleted on arrival), causal a scalars and stored delivered b vectors. At arrivals it reads only delivered visual rows, updates b_s, replays the affected suffix at original timestamps with `m_u=a_u*m_u-1+b_u` (zero for not-yet-delivered observations), emits readout(c_t,m_t), and takes one causal step on non-arrival rows. No unavailable/future payload is read; each observation is applied once. Parity vs online correction and literal full-prefix replay is verified independently under every original regime for M5/R2. No full-prefix-only speed claims are made.

### Benchmark summaries across 20 rotation/seed runs (A6000, batch-one, cached host features, 64 warm-up + 1024 timed updates)

| Regime | Arm | Latency mean ms | P50 | P95 | P99 | Throughput upd/s | Peak CUDA B | Cache analytic B | Cache measured B | Replayed rows mean/max | Correction cost mean / P50 ms | Bounded/online latency ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| fixed0 | M4 | 0.5254 | 0.5238 | 0.5327 | 0.5379 | 1904.16 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed0 | R3 | 0.5926 | 0.5932 | 0.5999 | 0.6037 | 1688.00 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed0 | M5 | 0.7727 | 0.7711 | 0.7789 | 0.7871 | 1294.53 | 5.037e+07 | 4160 | 0 | NA | 0.3315 / 0.3319 | NA |
| fixed0 | R2 | 0.9123 | 0.9101 | 0.9185 | 0.9260 | 1096.47 | 5.037e+07 | 4160 | 0 | NA | 0.3279 / 0.3254 | NA |
| fixed0 | bounded_M5 | 0.8769 | 0.8764 | 0.8832 | 0.8904 | 1140.75 | 5.038e+07 | 18101 | 14533 | 1.000/1 | NA | 1.1349 |
| fixed0 | bounded_R2 | 1.0212 | 1.0199 | 1.0282 | 1.0369 | 979.54 | 5.038e+07 | 18101 | 14533 | 1.000/1 | NA | 1.1194 |
| fixed1 | M4 | 0.5220 | 0.5226 | 0.5301 | 0.5332 | 1916.30 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed1 | R3 | 0.5922 | 0.5933 | 0.5993 | 0.6029 | 1689.08 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed1 | M5 | 0.7736 | 0.7734 | 0.7820 | 0.7865 | 1293.18 | 5.037e+07 | 4160 | 520 | NA | 0.3315 / 0.3325 | NA |
| fixed1 | R2 | 0.9164 | 0.9159 | 0.9243 | 0.9303 | 1091.55 | 5.037e+07 | 4160 | 520 | NA | 0.3324 / 0.3309 | NA |
| fixed1 | bounded_M5 | 0.9516 | 0.9510 | 0.9579 | 0.9644 | 1051.11 | 5.038e+07 | 18101 | 15053 | 2.000/2 | NA | 1.2302 |
| fixed1 | bounded_R2 | 1.0976 | 1.0962 | 1.1074 | 1.1155 | 911.36 | 5.038e+07 | 18101 | 15053 | 2.000/2 | NA | 1.1977 |
| fixed2 | M4 | 0.5225 | 0.5226 | 0.5310 | 0.5351 | 1914.76 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed2 | R3 | 0.5930 | 0.5939 | 0.6012 | 0.6052 | 1686.96 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed2 | M5 | 0.7760 | 0.7764 | 0.7833 | 0.7885 | 1289.10 | 5.037e+07 | 4160 | 1040 | NA | 0.3341 / 0.3365 | NA |
| fixed2 | R2 | 0.9169 | 0.9163 | 0.9245 | 0.9303 | 1090.96 | 5.037e+07 | 4160 | 1040 | NA | 0.3329 / 0.3311 | NA |
| fixed2 | bounded_M5 | 0.9929 | 0.9920 | 0.9994 | 1.0063 | 1007.40 | 5.038e+07 | 18101 | 15573 | 3.000/3 | NA | 1.2796 |
| fixed2 | bounded_R2 | 1.1393 | 1.1380 | 1.1491 | 1.1559 | 877.98 | 5.038e+07 | 18101 | 15573 | 3.000/3 | NA | 1.2426 |
| fixed4 | M4 | 0.5214 | 0.5219 | 0.5290 | 0.5316 | 1918.54 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed4 | R3 | 0.5932 | 0.5944 | 0.6004 | 0.6037 | 1686.39 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed4 | M5 | 0.7728 | 0.7734 | 0.7797 | 0.7850 | 1294.57 | 5.037e+07 | 4160 | 2080 | NA | 0.3307 / 0.3330 | NA |
| fixed4 | R2 | 0.9169 | 0.9165 | 0.9239 | 0.9295 | 1090.90 | 5.037e+07 | 4160 | 2080 | NA | 0.3326 / 0.3312 | NA |
| fixed4 | bounded_M5 | 1.0751 | 1.0743 | 1.0834 | 1.0894 | 930.35 | 5.038e+07 | 18101 | 16613 | 5.000/5 | NA | 1.3914 |
| fixed4 | bounded_R2 | 1.2196 | 1.2182 | 1.2307 | 1.2378 | 820.17 | 5.038e+07 | 18101 | 16613 | 5.000/5 | NA | 1.3301 |
| fixed8 | M4 | 0.5220 | 0.5226 | 0.5299 | 0.5335 | 1916.49 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed8 | R3 | 0.5927 | 0.5938 | 0.5998 | 0.6143 | 1687.84 | 5.057e+07 | 0 | 0 | NA | NA | NA |
| fixed8 | M5 | 0.7719 | 0.7726 | 0.7784 | 0.7881 | 1295.87 | 5.038e+07 | 4160 | 4160 | NA | 0.3305 / 0.3333 | NA |
| fixed8 | R2 | 0.9135 | 0.9134 | 0.9197 | 0.9246 | 1095.06 | 5.038e+07 | 4160 | 4160 | NA | 0.3297 / 0.3281 | NA |
| fixed8 | bounded_M5 | 1.2325 | 1.2313 | 1.2430 | 1.2485 | 811.55 | 5.039e+07 | 18101 | 18693 | 9.000/9 | NA | 1.5967 |
| fixed8 | bounded_R2 | 1.3794 | 1.3785 | 1.3911 | 1.3972 | 725.10 | 5.039e+07 | 18101 | 18693 | 9.000/9 | NA | 1.5102 |
| iid_uniform_0_8 | M4 | 0.4799 | 0.5194 | 0.5357 | 0.5423 | 2084.93 | 5.060e+07 | 0 | 0 | NA | NA | NA |
| iid_uniform_0_8 | R3 | 0.5507 | 0.5906 | 0.6058 | 0.6103 | 1816.58 | 5.060e+07 | 0 | 0 | NA | NA | NA |
| iid_uniform_0_8 | M5 | 0.6767 | 0.7694 | 0.7829 | 0.7883 | 1478.47 | 5.042e+07 | 4160 | 4030 | NA | 0.2350 / 0.3298 | NA |
| iid_uniform_0_8 | R2 | 0.8205 | 0.9128 | 0.9260 | 0.9319 | 1219.34 | 5.042e+07 | 4160 | 4030 | NA | 0.2366 / 0.3278 | NA |
| iid_uniform_0_8 | bounded_M5 | 0.9572 | 1.0336 | 1.2964 | 1.3363 | 1045.09 | 5.042e+07 | 18101 | 18563 | 4.156/9 | NA | 1.4146 |
| iid_uniform_0_8 | bounded_R2 | 1.1049 | 1.1806 | 1.4449 | 1.4874 | 905.38 | 5.042e+07 | 18101 | 18563 | 4.156/9 | NA | 1.3467 |
| correlated_0_8 | M4 | 0.4972 | 0.5213 | 0.5338 | 0.5386 | 2012.17 | 5.059e+07 | 0 | 0 | NA | NA | NA |
| correlated_0_8 | R3 | 0.5681 | 0.5927 | 0.6044 | 0.6089 | 1760.88 | 5.059e+07 | 0 | 0 | NA | NA | NA |
| correlated_0_8 | M5 | 0.7162 | 0.7724 | 0.7824 | 0.7874 | 1396.64 | 5.040e+07 | 4160 | 4160 | NA | 0.2739 / 0.3323 | NA |
| correlated_0_8 | R2 | 0.8598 | 0.9151 | 0.9253 | 0.9316 | 1163.38 | 5.040e+07 | 4160 | 4160 | NA | 0.2759 / 0.3298 | NA |
| correlated_0_8 | bounded_M5 | 1.0040 | 1.0631 | 1.2683 | 1.3103 | 996.12 | 5.041e+07 | 18101 | 18693 | 4.573/9 | NA | 1.4021 |
| correlated_0_8 | bounded_R2 | 1.1500 | 1.2097 | 1.4149 | 1.4576 | 869.65 | 5.041e+07 | 18101 | 18693 | 4.573/9 | NA | 1.3378 |

### Bounded-replay versus online summary (per regime; base model)

| Regime | Base | Online mean ms | Bounded mean ms | Latency ratio | Throughput ratio | Replayed rows mean/max | Max pending | Cache analytic/measured B | Online correction cost mean / P50 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| fixed0 | M5 | 0.7727 | 0.8769 | 1.1349 | 0.8812 | 1.000/1 | 0 | 18101/14533 | 0.3315 / 0.3319 |
| fixed0 | R2 | 0.9123 | 1.0212 | 1.1194 | 0.8934 | 1.000/1 | 0 | 18101/14533 | 0.3279 / 0.3254 |
| fixed1 | M5 | 0.7736 | 0.9516 | 1.2302 | 0.8129 | 2.000/2 | 1 | 18101/15053 | 0.3315 / 0.3325 |
| fixed1 | R2 | 0.9164 | 1.0976 | 1.1977 | 0.8349 | 2.000/2 | 1 | 18101/15053 | 0.3324 / 0.3309 |
| fixed2 | M5 | 0.7760 | 0.9929 | 1.2796 | 0.7815 | 3.000/3 | 2 | 18101/15573 | 0.3341 / 0.3365 |
| fixed2 | R2 | 0.9169 | 1.1393 | 1.2426 | 0.8048 | 3.000/3 | 2 | 18101/15573 | 0.3329 / 0.3311 |
| fixed4 | M5 | 0.7728 | 1.0751 | 1.3914 | 0.7187 | 5.000/5 | 4 | 18101/16613 | 0.3307 / 0.3330 |
| fixed4 | R2 | 0.9169 | 1.2196 | 1.3301 | 0.7518 | 5.000/5 | 4 | 18101/16613 | 0.3326 / 0.3312 |
| fixed8 | M5 | 0.7719 | 1.2325 | 1.5967 | 0.6263 | 9.000/9 | 8 | 18101/18693 | 0.3305 / 0.3333 |
| fixed8 | R2 | 0.9135 | 1.3794 | 1.5102 | 0.6622 | 9.000/9 | 8 | 18101/18693 | 0.3297 / 0.3281 |
| iid_uniform_0_8 | M5 | 0.6767 | 0.9572 | 1.4146 | 0.7069 | 4.156/9 | 8 | 18101/18563 | 0.2350 / 0.3298 |
| iid_uniform_0_8 | R2 | 0.8205 | 1.1049 | 1.3467 | 0.7426 | 4.156/9 | 8 | 18101/18563 | 0.2366 / 0.3278 |
| correlated_0_8 | M5 | 0.7162 | 1.0040 | 1.4021 | 0.7133 | 4.573/9 | 8 | 18101/18693 | 0.2739 / 0.3323 |
| correlated_0_8 | R2 | 0.8598 | 1.1500 | 1.3378 | 0.7476 | 4.573/9 | 8 | 18101/18693 | 0.2759 / 0.3298 |

Replayed-row distributions (counts of suffix lengths 1..9 summed over 20 runs/1024 timed updates per run), parity max errors and per-run latency samples are stored in private benchmark files and independently recomputed by the checker.

## Task 3 — Independent verification

- **Status:** `VERIFIED`; checks passed **13/13**; failure_count **0**; checker imports production modules: `False`; elapsed `2343.8` s.
- **Coverage:** `{"arms": 10, "benchmark_tasks": 20, "bounded_replay_trajectories_M5_R2": 280, "checkpoint_count": 220, "historical_metric_reconstructions": 2380, "literal_replay_deadline_checks": 3640, "new_checkpoints_verified": 120, "new_eval_metric_reconstructions": 2040, "old_checkpoints_verified": 100, "regimes": 7, "representative_trajectories": 1040, "rotations": 4, "seeds": 5}`.
- **Max errors:** `{"benchmark_reconstruction": 0.0, "bounded_suffix_vs_online_stored": 1.52587890625e-05, "corruption_invariance_representative": 0.0, "grad_arrival_R3": 1.3877787807814457e-16, "grad_bounded_suffix_R2": 2.220446049250313e-16, "grad_correctable_R1": 1.3877787807814457e-16, "grad_correctable_R2": 2.2898349882893854e-16, "grad_readout_R1": 1.3322676295501878e-15, "grad_readout_R2": 2.220446049250313e-15, "grad_readout_R3": 1.7763568394002505e-15, "historical_metric_reconstruction": 8.881784197001252e-16, "literal_vs_bounded_online": 1.52587890625e-05, "new_eval_metric_reconstruction": 0.0, "public_or_artifact_numeric": 0.0, "readout_and_corruption_invariance": 0.0, "representative_stored_logits": 0.0}`.
- Check list: `protocol_sha256_and_frozen_dependencies`=PASS; `checkpoint_recipes_old100_new120`=PASS; `historical_m2_m5_parity_and_metric_reconstruction`=PASS; `new_eval_npz_sha_metrics_ledgers`=PASS; `representative_full_trajectories_1040`=PASS; `bounded_suffix_replay_parity_vs_online_and_literal_every_regime`=PASS; `corruption_invariance_representative_all_arms_regimes`=PASS; `synthetic_gradients_R1_R2_R3_transport_bounded_suffix`=PASS; `timestamp_semantics_readout_independence_corruption_synthetic`=PASS; `benchmark_quantiles_throughput_memory_cache_replayed_correction_recompute`=PASS; `public_aggregates_CIs_counts_paired_bootstrap_reconstruction`=PASS; `comparison_csv_and_privacy_consistency`=PASS; `receipts_present_precheck_historical_profile`=PASS
- Preserved failed checker evidence: `PRESERVED_FAILED_CHECKER_EVIDENCE` attempts `1` in `pbasy1r/CMJ_PBASY1R_CHECKER_FAILURE_RECORD.json`; no tolerance was relaxed.

- Synthetic differentiable precheck: **PASSED**; 9 tests; arrival R3 gradient max abs `8.882e-16`; correctable R1/R2 gradient max abs `{'R1': 4.440892098500626e-16, 'R2': 2.220446049250313e-16}`; readout gradients `{'R1': 2.220446049250313e-15, 'R2': 3.552713678800501e-15, 'R3': 2.220446049250313e-15}`; bounded/literal synthetic replay parity max abs `4.517e-07` / `5.029e-07`; corruption invariance `0.0`; chunk-truncation/readout-independence/transport/timestamp checks passed; parameter counts `{'R1': 507668, 'R2': 524052, 'R3': 507923, 'R4': 476692, 'R5': 524052, 'R6': 491155}`.
- Profile receipt: projected conservative GPU-hours `3.9175` / `5.0`, within limits `True`; hardware `NVIDIA RTX A6000`; precheck/profile receipts public under `pbasy1r/`.

## Resource accounting and deliverables

- **GPU:** total `3.763611111111111` A6000 h / `5.0` cap; max concurrent campaign A6000 `2` / `2`.
- **CPU:** total `15.104444444444445` core-h / `40.0` cap; **new private storage:** `1204534606` B / `6000000000` cap; **downloads:** `0` B; **public additions:** `None` B / `15000000` cap; **reference source transient:** `0` B.
- All attempts including failed/cancelled/retried/debug jobs are recorded in `pbasy1r/CMJ_PBASY1R_JOB_MANIFEST.json`, `pbasy1r/CMJ_PBASY1R_RESOURCE_LEDGER.json`, `CMJ_PBASY1R_RESOURCE_ACCOUNTING.json` and `pbasy1r/CMJ_PBASY1R_CHECKLIST.json`.

- Final verification receipt `acmmm/paper_b/CMJ_PBASY1R_FINAL_VERIFICATION_RECEIPT.json`: status `None`, all key file hashes verified `True`, HEAD `None` (remote synchronized: `None`).
- Public deliverables: `PB_ASY1R_RESULTS.json`, `PB_ASY1R_CONSOLIDATED_FINAL_REPORT.md`, `CMJ_PBASY1R_COMPARISON_TABLE.csv`, `CMJ_PBASY1R_FINAL_VERIFICATION_RECEIPT.json`, `CMJ_PBASY1R_RESOURCE_ACCOUNTING.json`; stage receipts/scripts/governance under `acmmm/paper_b/pbasy1r/`.
- Private artifacts (checkpoints, eval logits/metrics, benchmark samples, logs, recovery/verification details) remain only under the authorized private root; public machine results/CSV contain aggregate/anonymous data with no participant IDs or private paths.
- **STOP after PB-ASY1R.** No ASY2, external expansion, architecture search, hyperparameter tuning, test/`sbj_0` access, literature review or methodology redesign.

