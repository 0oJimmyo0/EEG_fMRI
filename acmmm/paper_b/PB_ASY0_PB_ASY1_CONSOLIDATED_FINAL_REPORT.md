# ACM MM 2027 Paper B — PB-ASY0–PB-ASY1 Replay-Free Asynchronous Multimodal Perception Consolidated Final Report

**Status:** PB-ASY0 mathematical/synthetic verification `VERIFIED`; PB-ASY1 WEAR development feasibility and independent verification `VERIFIED`; descriptive only, no literature review, methodology redesign, research decision, architecture search or subsequent experiments.

**Repository/branch/base:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `746c447d09f8c399f467fab255603631665c5117`.

**Frozen machine-readable protocol:** `acmmm/paper_b/pbasy/CMJ_PBASY_PROTOCOL_FROZEN.json` SHA-256 `8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5` (`FROZEN_BEFORE_SCORING`, frozen commit `0374cdf`).

**Scope and limits:** WEAR development `sbj_1..17` standardized caches and original rotations; train on original backbone-training groups, policy-fit groups reserved untouched, evaluate only on G_k; seeds [42,1027,3407,67,666]. Synthetic delivery delays are explicitly distinguished from measured A6000 execution overhead. No physical sensing, energy-saving, strict end-to-end real-time/causality, confirmatory-significance or publication-success claim; shared-training dependence across rotations acknowledged. I3D internal receptive field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used. No test/`sbj_0` access, external data, raw video or dataset/checkpoint downloads.

## PB-ASY0 — Mathematical and synthetic verification

- Chronological state/logit equivalence every deadline for lengths 16/128/1024/8192, 3 replicates each: float64 max abs `1.343e-13` (violations `0`), float32 max abs `4.076e-07` (violations `0`).
- Edge cases (arrival-order invariance, simultaneous arrivals, zero delay, permanent missingness, duplicate rejection, sequence reset): passed `True`; gradient parity 3 short sequences max abs `4.163e-17`, violations `0`; corruption invariance future inertial/pending visual/missing visual = `0.0` / `0.0` / `0.0`.
- Correction runtime/memory vs chronological replay (synthetic T=512 CPU single thread): d=1: speedup `25.18x`, mem ratio `0.10`; d=2: speedup `25.85x`, mem ratio `0.10`; d=4: speedup `26.18x`, mem ratio `0.10`; d=8: speedup `26.27x`, mem ratio `0.10`; d=16: speedup `26.11x`, mem ratio `0.11`; d=32: speedup `24.96x`, mem ratio `0.11`; d=64: speedup `23.81x`, mem ratio `0.11`; d=128: speedup `23.06x`, mem ratio `0.13`.
- Independent PB-ASY0 verifier without production recurrence imports: `VERIFIED`, float64 max abs `1.343e-13` / float32 max abs `2.209e-07`, violations `0`/`0`.

## PB-ASY1 — WEAR feasibility

Methods: 1 inertial-only GRU; 2 synchronous multimodal privileged reference; 3 arrival-time GRU; 4 delay-conditioned GRU; 5 timestamp-correctable transport model (primary correctable); 6 same trained method-5 model without transport; 7 exact chronological replay of method 5 (verification reference). All hidden/projection dims 128; matched hidden dims; exact parameter counts recorded in private checkpoints and public results.

### Primary metric: participant-mean 19-class Macro-F1 (all arms × all delay regimes)

| Regime | Arm | Method | Macro-F1 | Δ vs method 5 | 95% CI | pos/17 | CE | Accuracy | Transition F1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| fixed0 | 1 | inertial_only_gru | 0.576527 | -0.030702 | [-0.082831, 0.017138] | 8 | 1.741887 | 0.666569 | 0.129131 |
| fixed0 | 2 | synchronous_multimodal_gru | 0.699890 | +0.092660 | [0.072915, 0.111846] | 17 | 1.146082 | 0.774324 | 0.134188 |
| fixed0 | 3 | arrival_time_gru | 0.634256 | +0.027026 | [-0.000724, 0.049650] | 13 | 1.289440 | 0.724696 | 0.127054 |
| fixed0 | 4 | delay_conditioned_gru | 0.641073 | +0.033844 | [0.006738, 0.054049] | 15 | 1.257765 | 0.729145 | 0.138260 |
| fixed0 | 5 | timestamp_correctable | 0.607229 | +0.000000 | [0.000000, 0.000000] | 0 | 2.896612 | 0.708985 | 0.104089 |
| fixed0 | 6 | correctable_no_transport | 0.607229 | -0.000000 | [-0.000000, -0.000000] | 0 | 2.896612 | 0.708985 | 0.104089 |
| fixed0 | 7 | exact_chronological_replay | 0.607229 | -0.000000 | [-0.000000, -0.000000] | 0 | 2.896612 | 0.708985 | 0.104089 |
| fixed1 | 1 | inertial_only_gru | 0.576527 | -0.037111 | [-0.083150, 0.006317] | 7 | 1.741887 | 0.666569 | 0.129131 |
| fixed1 | 2 | synchronous_multimodal_gru | 0.699890 | +0.086251 | [0.066376, 0.106109] | 17 | 1.146082 | 0.774324 | 0.134188 |
| fixed1 | 3 | arrival_time_gru | 0.636476 | +0.022838 | [0.001053, 0.042277] | 14 | 1.293899 | 0.724998 | 0.111700 |
| fixed1 | 4 | delay_conditioned_gru | 0.640188 | +0.026550 | [0.004314, 0.045239] | 15 | 1.269489 | 0.727728 | 0.112452 |
| fixed1 | 5 | timestamp_correctable | 0.613638 | +0.000000 | [0.000000, 0.000000] | 0 | 2.390809 | 0.711984 | 0.089994 |
| fixed1 | 6 | correctable_no_transport | 0.604639 | -0.008999 | [-0.001634, -0.014848] | 2 | 2.948149 | 0.706121 | 0.084595 |
| fixed1 | 7 | exact_chronological_replay | 0.613638 | -0.000000 | [-0.000000, -0.000000] | 0 | 2.390809 | 0.711984 | 0.089994 |
| fixed2 | 1 | inertial_only_gru | 0.576527 | -0.039217 | [-0.079285, -0.000891] | 7 | 1.741887 | 0.666569 | 0.129131 |
| fixed2 | 2 | synchronous_multimodal_gru | 0.699890 | +0.084146 | [0.062272, 0.106286] | 17 | 1.146082 | 0.774324 | 0.134188 |
| fixed2 | 3 | arrival_time_gru | 0.635345 | +0.019601 | [0.002304, 0.036943] | 14 | 1.300955 | 0.723199 | 0.100017 |
| fixed2 | 4 | delay_conditioned_gru | 0.639118 | +0.023374 | [0.005726, 0.041300] | 14 | 1.282729 | 0.726210 | 0.101609 |
| fixed2 | 5 | timestamp_correctable | 0.615744 | +0.000000 | [0.000000, 0.000000] | 0 | 2.043202 | 0.711299 | 0.085660 |
| fixed2 | 6 | correctable_no_transport | 0.601402 | -0.014341 | [0.001118, -0.026486] | 2 | 3.011230 | 0.702441 | 0.078332 |
| fixed2 | 7 | exact_chronological_replay | 0.615744 | -0.000000 | [-0.000000, -0.000000] | 0 | 2.043202 | 0.711299 | 0.085660 |
| fixed4 | 1 | inertial_only_gru | 0.576527 | -0.035772 | [-0.065458, -0.006353] | 4 | 1.741887 | 0.666569 | 0.129131 |
| fixed4 | 2 | synchronous_multimodal_gru | 0.699890 | +0.087590 | [0.059136, 0.117896] | 16 | 1.146082 | 0.774324 | 0.134188 |
| fixed4 | 3 | arrival_time_gru | 0.625902 | +0.013603 | [-0.005177, 0.033703] | 9 | 1.347795 | 0.714742 | 0.088517 |
| fixed4 | 4 | delay_conditioned_gru | 0.631593 | +0.019293 | [0.000164, 0.040325] | 10 | 1.329370 | 0.720055 | 0.085691 |
| fixed4 | 5 | timestamp_correctable | 0.612300 | +0.000000 | [0.000000, 0.000000] | 0 | 1.643037 | 0.704658 | 0.092054 |
| fixed4 | 6 | correctable_no_transport | 0.594608 | -0.017692 | [0.010826, -0.041044] | 5 | 3.150940 | 0.694771 | 0.064551 |
| fixed4 | 7 | exact_chronological_replay | 0.612300 | -0.000000 | [-0.000000, -0.000000] | 0 | 1.643037 | 0.704658 | 0.092054 |
| fixed8 | 1 | inertial_only_gru | 0.576527 | -0.016521 | [-0.035075, 0.002772] | 4 | 1.741887 | 0.666569 | 0.129131 |
| fixed8 | 2 | synchronous_multimodal_gru | 0.699890 | +0.106841 | [0.066768, 0.149801] | 16 | 1.146082 | 0.774324 | 0.134188 |
| fixed8 | 3 | arrival_time_gru | 0.618433 | +0.025384 | [-0.005467, 0.056842] | 8 | 1.418620 | 0.706006 | 0.078242 |
| fixed8 | 4 | delay_conditioned_gru | 0.612168 | +0.019119 | [-0.013620, 0.051914] | 10 | 1.437369 | 0.704354 | 0.074742 |
| fixed8 | 5 | timestamp_correctable | 0.593048 | +0.000000 | [0.000000, 0.000000] | 0 | 1.415633 | 0.680693 | 0.121779 |
| fixed8 | 6 | correctable_no_transport | 0.579527 | -0.013522 | [0.029053, -0.051017] | 7 | 3.456655 | 0.677949 | 0.062635 |
| fixed8 | 7 | exact_chronological_replay | 0.593048 | -0.000000 | [-0.000000, -0.000000] | 0 | 1.415633 | 0.680693 | 0.121779 |
| iid_uniform_0_8 | 1 | inertial_only_gru | 0.576527 | -0.039960 | [-0.072957, -0.007535] | 4 | 1.741887 | 0.666569 | 0.129131 |
| iid_uniform_0_8 | 2 | synchronous_multimodal_gru | 0.699890 | +0.083403 | [0.057609, 0.110499] | 16 | 1.146082 | 0.774324 | 0.134188 |
| iid_uniform_0_8 | 3 | arrival_time_gru | 0.636501 | +0.020014 | [0.001827, 0.039979] | 9 | 1.333884 | 0.722939 | 0.091631 |
| iid_uniform_0_8 | 4 | delay_conditioned_gru | 0.640450 | +0.023963 | [0.005848, 0.043756] | 12 | 1.324193 | 0.724836 | 0.089485 |
| iid_uniform_0_8 | 5 | timestamp_correctable | 0.616487 | +0.000000 | [0.000000, 0.000000] | 0 | 1.763962 | 0.709225 | 0.093831 |
| iid_uniform_0_8 | 6 | correctable_no_transport | 0.597983 | -0.018503 | [0.003698, -0.036954] | 5 | 3.074513 | 0.698761 | 0.062770 |
| iid_uniform_0_8 | 7 | exact_chronological_replay | 0.616487 | -0.000000 | [-0.000000, -0.000000] | 0 | 1.763962 | 0.709225 | 0.093831 |
| correlated_0_8 | 1 | inertial_only_gru | 0.576527 | -0.038025 | [-0.071139, -0.005807] | 5 | 1.741887 | 0.666569 | 0.129131 |
| correlated_0_8 | 2 | synchronous_multimodal_gru | 0.699890 | +0.085338 | [0.059996, 0.111772] | 16 | 1.146082 | 0.774324 | 0.134188 |
| correlated_0_8 | 3 | arrival_time_gru | 0.634012 | +0.019460 | [0.002245, 0.038175] | 9 | 1.338017 | 0.719649 | 0.088486 |
| correlated_0_8 | 4 | delay_conditioned_gru | 0.636775 | +0.022223 | [0.004332, 0.042146] | 10 | 1.330557 | 0.722598 | 0.093991 |
| correlated_0_8 | 5 | timestamp_correctable | 0.614552 | +0.000000 | [0.000000, 0.000000] | 0 | 1.816480 | 0.703671 | 0.097595 |
| correlated_0_8 | 6 | correctable_no_transport | 0.596158 | -0.018394 | [0.004078, -0.037290] | 5 | 3.133713 | 0.695479 | 0.069753 |
| correlated_0_8 | 7 | exact_chronological_replay | 0.614552 | -0.000000 | [-0.000000, -0.000000] | 0 | 1.816480 | 0.703671 | 0.097595 |

### Secondary metrics at primary delay fixed4 (all arms)

| Arm | Method | Latency mean ms | P50 | P95 | P99 | Throughput upd/s | Peak CUDA bytes | Param bytes | Cached feature bytes/update | Replay speedup vs method5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | inertial_only_gru | 0.2826 | 0.2808 | 0.2904 | 0.2927 | 3539.85 | 50886656 | 714828 | 2400 | NA |
| 2 | synchronous_multimodal_gru | 0.3908 | 0.3888 | 0.3979 | 0.4000 | 2559.27 | 51092480 | 1961548 | 10592 | NA |
| 3 | arrival_time_gru | 0.4844 | 0.4833 | 0.4914 | 0.4932 | 2065.12 | 51097600 | 1963084 | 10562 | NA |
| 4 | delay_conditioned_gru | 0.5247 | 0.5244 | 0.5318 | 0.5343 | 1906.34 | 51100672 | 1964620 | 10562 | NA |
| 5 | timestamp_correctable | 0.7753 | 0.7746 | 0.7843 | 0.7925 | 1290.29 | 52011520 | 1906768 | 10562 | 4.12 |
| 6 | correctable_no_transport | 0.7212 | 0.7207 | 0.7297 | 0.7373 | 1387.05 | 52010496 | 1906768 | 10562 | NA |
| 7 | exact_chronological_replay | 3.1927 | NA | NA | NA | NA | NA | NA | NA | 4.12 |

- Benchmark methodology: matched A6000 batch-one streaming with cached-feature host I/O, synchronization, 64 warm-up + 1024 timed updates on representative evaluation participant per rotation/seed/regime; literal exact chronological replay benchmarked on 64 deadlines (rows 64–127) vs online method 5. All arms/regimes full summaries, pairwise contrasts all unordered arm pairs and anonymous sorted paired deltas are in `PB_ASY0_PB_ASY1_RESULTS.json`, `pbasy1/CMJ_PBASY1_RESULTS.json` and `CMJ_PBASY1_COMPARISON_TABLE.csv`.

### Key descriptive observations (no research decision)
- At fixed4: Macro-F1 method1 `0.576527`, method2 privileged `0.699890`, method3 `0.625902`, method4 `0.631593`, method5 correctable `0.612300`, method6 `0.594608`, method7 replay `0.612300`.
- Method5 replay-speedup summary: `{"ci95_high": 4.125455116080372, "ci95_low": 4.116601470278216, "max": 4.133405873060491, "mean": 4.121028293179293, "median": 4.126035306971891, "min": 4.108320543287718, "n_participants": 17}`.
- Exact all-arm/all-regime paired differences/positive counts and negative/positive findings are reported without selection; synthetic delays and measured execution overhead are distinguished. Classification/CE results are descriptive only; no confirmatory significance claim.

## Independent verification

- **Status:** `VERIFIED`; checks passed **12/12**; failure_count **0**; no production recurrence/model/metric imports in checker.
- Coverage: `{'representative_trajectories': 140, 'arms': 7, 'regimes': 7, 'seeds': 5, 'rotations': 4, 'eval_metric_reconstructions': 4165, 'checkpoint_count': 100}`
- Max errors: `{"benchmark_reconstruction_max_abs": 0.0, "independent_corruption_invariance_max_abs": 0.0, "independent_m5_vs_m7_max_abs": 3.0517578125e-05, "independent_rep_logits_max_abs": 0.0, "public_aggregate_reconstruction_max_abs": 0.0, "stored_logit_metric_reconstruction_max_abs": 0.0}`
- Training differentiable precheck: `PASSED` (5 tests; arrival grads `{'False': 1.6653345369377348e-16, 'True': 2.498001805406602e-16}`, correctable gradient max abs `8.326672684688674e-17`, chunk truncation checked `True`).

## Resource accounting and deliverables

- **GPU:** `1.418333` A6000 h / `10.0`; max concurrent A6000 `2` / `2`.
- **CPU:** `5.723333` core-h / `60.0`; **private storage:** `2110019992` B / `10000000000`; **downloads:** `0` B; **public additions:** `3940623` B / `20000000`; **reference source:** `28484` B / `50000000` B.
- All attempts including failed/retried/final recorded in `acmmm/paper_b/pbasy/CMJ_PBASY_RESOURCE_LEDGER.json`, `CMJ_PBASY_JOB_MANIFEST.json`, `CMJ_PBASY_CHECKLIST.json`, `CMJ_PBASY_EXECUTION_STATE.json`, `CMJ_PBASY_PROGRESS_RECORD.md`.
- Official reference correspondence: `acmmm/paper_b/pbasy/CMJ_PBASY_SOURCE_CORRESPONDENCE.md` (S5 `3c18fdb6...`, Mamba `e9594ce1...`, MiniROAD `8307131c...`, WEAR `65cb6c4f...`; deliberate differences documented).
- Public deliverables: `PB_ASY0_PB_ASY1_RESULTS.json`, `PB_ASY0_PB_ASY1_CONSOLIDATED_FINAL_REPORT.md`, `CMJ_PBASY1_COMPARISON_TABLE.csv`, `CMJ_PBASY_FINAL_VERIFICATION_RECEIPT.json`, `CMJ_PBASY_RESOURCE_ACCOUNTING.json`; stage reports/results/receipts under `pbasy0/` and `pbasy1/`; governance under `pbasy/`.
- **STOP after PB-ASY1**; no ASY2, external acquisition, architecture search, hyperparameter tuning, test access, literature review, methodology redesign or subsequent experiments.

