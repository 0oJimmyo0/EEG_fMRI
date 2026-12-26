# ACM MM 2027 Paper B — PB-L1 Evidence Lifetime Feasibility Consolidated Final Report

**Status:** PB-L1A/L1B/L1C executor implementation and verification report (descriptive only; no research decision, recommendation, literature review or PB-L2 execution).

**Repository/branch/base:** `https://github.com/0oJimmyo0/EEG_fMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `d286488207781ac8354f17acdaf7fadfcdccd27e`.

**Frozen protocol:** `acmmm/paper_b/pbl1/CMJ_PBL1_PROTOCOL_FROZEN.json` SHA-256 `1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901` (`FROZEN_BEFORE_SCORING`, committed/pushed before scoring).

**Scope:** WEAR development participants `sbj_1..17` only; all four original rotations, 12 frozen PB-N3C GRU checkpoints (seeds 2027/2028/2029), PB-N3D optimized periodic schedules K={10 primary, 5 secondary}. No new backbone training, no test/`sbj_0` access, no external datasets/downloads, no acquisition-policy tuning, no PB-L2.

**Interpretation limits:** L1A measures the total observation intervention including historical mask/age semantics; it does **not** isolate visual content. The diagnostic dual-branch replay is not an efficient final architecture. Development-only shared-training dependence across rotations and seeds is acknowledged; all results are descriptive with no confirmatory significance claim. Provenance flags preserved: I3D internal receptive field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used; no physical sensing/energy-saving/strict end-to-end causality/publication-success claim.

## L1A — Matched counterfactual replay

Delta(s,t) = CE_nats(y_t, P-_t) - CE_nats(y_t, P+_t); positive means retaining the scheduled observation helps, negative means it harms. P+ reproduces the historical optimized periodic trajectory (verified max absolute parity 0.0 in production and independent checks; tolerance float32 atol=1e-6 rtol=1e-5).

### L1A K=10 (primary=True)
- Counts: {'n_rows': 309847, 'n_episodes': 31008, 'n_transition_episodes': 2878, 'n_nontransition_episodes': 28130, 'n_source_block_transition_episodes': 2877, 'n_source_block_nontransition_episodes': 28131}
- **all_rows**: participant-averaged mean Delta `0.112705`, harmful frequency `0.335516`, harmful magnitude `0.320587`, helpful frequency `0.664484`; pooled raw mean `0.099952`, harmful freq `0.338273`, harmful magnitude `0.326497`, n=`309847`.
- **acquisition_rows**: participant-averaged mean Delta `0.199189`, harmful frequency `0.324458`, harmful magnitude `0.657251`, helpful frequency `0.675542`; pooled raw mean `0.169982`, harmful freq `0.325690`, harmful magnitude `0.671160`, n=`31008`.
- **subsequent_rows**: participant-averaged mean Delta `0.103089`, harmful frequency `0.336746`, harmful magnitude `0.285053`, helpful frequency `0.663254`; pooled raw mean `0.092164`, harmful freq `0.339673`, harmful magnitude `0.289747`, n=`278839`.
- **transition_episodes**: participant-averaged mean Delta `0.013126`, harmful frequency `0.449122`, harmful magnitude `0.448960`, helpful frequency `0.550878`; pooled raw mean `0.000208`, harmful freq `0.450762`, harmful magnitude `0.461939`, n=`28738`.
- **nontransition_episodes**: participant-averaged mean Delta `0.123698`, harmful frequency `0.323839`, harmful magnitude `0.301358`, helpful frequency `0.676161`; pooled raw mean `0.110149`, harmful freq `0.326774`, harmful magnitude `0.307397`, n=`281109`.

| Elapsed age d | n rows (pooled) | Participant mean Delta | Harmful freq | Harmful magnitude |
|---:|---:|---:|---:|---:|
| 0 | 31008 | 0.199189 | 0.324458 | 0.657251 |
| 1 | 31004 | 0.161669 | 0.314046 | 0.442814 |
| 2 | 31004 | 0.137297 | 0.318693 | 0.363573 |
| 3 | 30996 | 0.116933 | 0.325389 | 0.321281 |
| 4 | 30983 | 0.104768 | 0.332432 | 0.288575 |
| 5 | 30979 | 0.095056 | 0.337428 | 0.267545 |
| 6 | 30975 | 0.085809 | 0.343006 | 0.250514 |
| 7 | 30971 | 0.081219 | 0.347096 | 0.232937 |
| 8 | 30966 | 0.075577 | 0.354129 | 0.218246 |
| 9 | 30961 | 0.069339 | 0.358556 | 0.208035 |

- Sign changes: adjacent-row count `17549/278839` rate `0.062936`; episodes with >=1 change `11416/31008` fraction `0.368163`; acquisition-vs-subsequent change rate `0.216953`.

Participant-level distribution quantiles (across 17 participants) for all-rows mean Delta/harmful frequency/harmful magnitude:
- `mean_delta`: mean `0.112705`, median `0.083834`, min `-0.050696`, max `0.504939`, q05 `-0.037993`, q95 `0.294047`.
- `harmful_freq`: mean `0.335516`, median `0.332044`, min `0.261450`, max `0.406028`, q05 `0.275943`, q95 `0.387337`.
- `harmful_magnitude`: mean `0.320587`, median `0.296301`, min `0.153783`, max `0.608093`, q05 `0.168306`, q95 `0.549892`.

P- age channel and source-block transition descriptive strata are included in `PB_L1_RESULTS.json`.

### L1A K=5 (primary=False)
- Counts: {'n_rows': 310088, 'n_episodes': 62037, 'n_transition_episodes': 2615, 'n_nontransition_episodes': 59422, 'n_source_block_transition_episodes': 2568, 'n_source_block_nontransition_episodes': 59469}
- **all_rows**: participant-averaged mean Delta `0.102170`, harmful frequency `0.344678`, harmful magnitude `0.357917`, helpful frequency `0.655322`; pooled raw mean `0.087844`, harmful freq `0.346731`, harmful magnitude `0.365059`, n=`310088`.
- **acquisition_rows**: participant-averaged mean Delta `0.146021`, harmful frequency `0.344489`, harmful magnitude `0.573171`, helpful frequency `0.655511`; pooled raw mean `0.120420`, harmful freq `0.345632`, harmful magnitude `0.581068`, n=`62037`.
- **subsequent_rows**: participant-averaged mean Delta `0.091201`, harmful frequency `0.344725`, harmful magnitude `0.305034`, helpful frequency `0.655275`; pooled raw mean `0.079697`, harmful freq `0.347005`, harmful magnitude `0.311250`, n=`248051`.
- **transition_episodes**: participant-averaged mean Delta `0.043772`, harmful frequency `0.438343`, harmful magnitude `0.532184`, helpful frequency `0.561657`; pooled raw mean `0.025960`, harmful freq `0.441001`, harmful magnitude `0.551964`, n=`13068`.
- **nontransition_episodes**: participant-averaged mean Delta `0.105445`, harmful frequency `0.340383`, harmful magnitude `0.347355`, helpful frequency `0.659617`; pooled raw mean `0.090567`, harmful freq `0.342583`, harmful magnitude `0.354474`, n=`297020`.

| Elapsed age d | n rows (pooled) | Participant mean Delta | Harmful freq | Harmful magnitude |
|---:|---:|---:|---:|---:|
| 0 | 62037 | 0.146021 | 0.344489 | 0.573171 |
| 1 | 62025 | 0.116729 | 0.333669 | 0.386092 |
| 2 | 62020 | 0.096503 | 0.341091 | 0.314088 |
| 3 | 62012 | 0.079840 | 0.348377 | 0.276465 |
| 4 | 61994 | 0.071714 | 0.355771 | 0.248506 |

- Sign changes: adjacent-row count `20463/248051` rate `0.082495`; episodes with >=1 change `16590/62037` fraction `0.267421`; acquisition-vs-subsequent change rate `0.180628`.

Participant-level distribution quantiles (across 17 participants) for all-rows mean Delta/harmful frequency/harmful magnitude:
- `mean_delta`: mean `0.102170`, median `0.063667`, min `-0.091857`, max `0.581463`, q05 `-0.087708`, q95 `0.318779`.
- `harmful_freq`: mean `0.344678`, median `0.348260`, min `0.265309`, max `0.408130`, q05 `0.267790`, q95 `0.404032`.
- `harmful_magnitude`: mean `0.357917`, median `0.291779`, min `0.149889`, max `0.759565`, q05 `0.170153`, q95 `0.642110`.

P- age channel and source-block transition descriptive strata are included in `PB_L1_RESULTS.json`.

## L1B — Predictability and practical retention

Fit only on original policy-fit groups; evaluate on disjoint original evaluation groups. Participant metrics average all backbone seeds (2027–2029) and stochastic fits/seeds within participant first; paired differences and descriptive 95% participant-bootstrap intervals use 10,000 draws with shared PCG64 SeedSequence([42]) indices. Primary contrast: `C_ridge - always_plus` at K=10 on participant-mean 19-class Macro-F1.

### L1B K=10 comparison table

| Arm | Macro-F1 | Δ vs always P+ | 95% CI | positive / pairs | CE | Accuracy | Transition F1 | Harmful AUROC (all) | Realized CE gain | Oracle recovery | Switch rate | Controller latency ms/row | Controller FLOPs/row | Total diagnostic FLOPs/row | Controller param bytes | Peak CUDA delta bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_plus` | 0.638558 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.356662 | 0.714827 | 0.428245 | NA | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.0 | 962253.0 | 0 | 0 |
| `always_minus_after_acquisition` | 0.617778 | -0.020780 | [-0.026286, -0.015877] | 0/17 | 1.449366 | 0.694194 | 0.412144 | NA | -0.092704 | -1.235185 | 0.111191 | 0.000001 | 1.0 | 962253.0 | 0 | 0 |
| `fixed_expiration` | 0.638558 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.356662 | 0.714827 | 0.428245 | NA | 0.000000 | 0.000000 | 0.000000 | 0.000001 | 1.0 | 962253.0 | 0 | 0 |
| `lower_entropy` | 0.630226 | -0.008331 | [-0.010504, -0.006257] | 0/17 | 1.465034 | 0.707316 | 0.420124 | NA | -0.108372 | -1.309156 | 0.107225 | 0.000003 | 418.0 | 962670.0 | 0 | 0 |
| `A_ridge` | 0.638558 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.356662 | 0.714827 | 0.428245 | 0.518094 | 0.000000 | 0.000000 | 0.000000 | 0.000006 | 7.0 | 962259.0 | 32 | 0 |
| `B_ridge` | 0.637773 | -0.000784 | [-0.001356, -0.000119] | 3/17 | 1.328188 | 0.713712 | 0.427289 | 0.366860 | 0.028474 | 0.262355 | 0.115544 | 0.000024 | 443.0 | 962695.0 | 152 | 0 |
| `C_ridge` | 0.637704 | -0.000853 | [-0.001466, -0.000120] | 3/17 | 1.330392 | 0.713760 | 0.427664 | 0.409480 | 0.026270 | 0.239190 | 0.151213 | 0.000035 | 2431.0 | 964683.0 | 272 | 0 |
| `A_mlp` | 0.638554 | -0.000003 | [-0.000010, 0.000002] | 7/17 | 1.356739 | 0.714815 | 0.428248 | 0.518371 | -0.000077 | -0.001179 | 0.001742 | 0.000017 | 4485.0 | 966737.0 | 8980 | 13398508 |
| `B_mlp` | 0.637810 | -0.000748 | [-0.001298, 0.000030] | 2/17 | 1.327990 | 0.713693 | 0.427041 | 0.346575 | 0.028672 | 0.267283 | 0.137716 | 0.000040 | 5551.0 | 967803.0 | 10340 | 13917847 |
| `C_mlp` | 0.637917 | -0.000641 | [-0.001704, 0.000780] | 2/17 | 1.332601 | 0.713769 | 0.427852 | 0.395559 | 0.024061 | 0.214861 | 0.171992 | 0.000052 | 8169.0 | 970421.0 | 11700 | 14437135 |
| `C_ridge_shuffled` | 0.638308 | -0.000249 | [-0.000452, -0.000029] | 3/17 | 1.357617 | 0.714516 | 0.428111 | 0.516799 | -0.000955 | -0.015141 | 0.007343 | 0.000033 | 2431.0 | 964683.0 | 272 | 0 |
| `pointwise_ce_oracle` | 0.654939 | +0.016381 | [0.013116, 0.020296] | 17/17 | 1.269276 | 0.728954 | 0.449696 | NA | 0.087386 | 1.000000 | 0.084463 | 0.000001 | 1.0 | 962253.0 | 0 | 0 |

- **Primary contrast entry**: `C_ridge - always_plus` on `participant-mean 19-class Macro-F1` -> {"anonymous_sorted_paired_deltas": [-0.0027101882030505786, -0.0026030596907069548, -0.0024048609410385335, -0.0019628093886936426, -0.0016834572962571848, -0.0013571807219479037, -0.0012966544736177088, -0.0012389110104906176, -0.0011712592668314814, -0.0008595652158581712, -0.0006986720446784389, -0.00045020998411016144, -0.00031075194133656225, -0.00026358673639681474, 0.0004456540151813182, 0.0008924062968507507, 0.0031638409080714247], "ci95_high": -0.00012020308374854137, "ci95_low": -0.0014661052265931714, "mean_difference": -0.0008534862173477212, "median_difference": -0.0011712592668314814, "n_pairs": 17, "negative_count": 14, "positive_count": 3, "zero_count": 0}
- All-arm CE/accuracy/transition/AUROC/CE-gain/oracle-recovery/switch/latency/FLOPs/memory paired summaries, anonymous sorted paired deltas, rotation-level aggregates and both K tables are in `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv` and `acmmm/paper_b/PB_L1_RESULTS.json`.

### L1B K=5 comparison table

| Arm | Macro-F1 | Δ vs always P+ | 95% CI | positive / pairs | CE | Accuracy | Transition F1 | Harmful AUROC (all) | Realized CE gain | Oracle recovery | Switch rate | Controller latency ms/row | Controller FLOPs/row | Total diagnostic FLOPs/row | Controller param bytes | Peak CUDA delta bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_plus` | 0.662339 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.253867 | 0.736518 | 0.372820 | NA | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.0 | 1014682.0 | 0 | 0 |
| `always_minus_after_acquisition` | 0.648796 | -0.013543 | [-0.018516, -0.008635] | 2/17 | 1.326794 | 0.721326 | 0.363377 | NA | -0.072927 | -1.040217 | 0.250052 | 0.000001 | 1.0 | 1014682.0 | 0 | 0 |
| `fixed_expiration` | 0.662339 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.253867 | 0.736518 | 0.372820 | NA | 0.000000 | 0.000000 | 0.000000 | 0.000001 | 1.0 | 1014682.0 | 0 | 0 |
| `lower_entropy` | 0.657457 | -0.004882 | [-0.006947, -0.002965] | 2/17 | 1.348570 | 0.731428 | 0.367652 | NA | -0.094704 | -1.173264 | 0.155127 | 0.000003 | 418.0 | 1015099.0 | 0 | 0 |
| `A_ridge` | 0.662339 | +0.000000 | [0.000000, 0.000000] | 0/17 | 1.253867 | 0.736518 | 0.372820 | 0.507313 | 0.000000 | 0.000000 | 0.000000 | 0.000006 | 7.0 | 1014688.0 | 32 | 0 |
| `B_ridge` | 0.661641 | -0.000698 | [-0.001528, 0.000163] | 6/17 | 1.223942 | 0.735293 | 0.373218 | 0.351337 | 0.029924 | 0.270823 | 0.189746 | 0.000024 | 443.0 | 1015124.0 | 152 | 0 |
| `C_ridge` | 0.661647 | -0.000692 | [-0.001672, 0.000424] | 4/17 | 1.226061 | 0.735254 | 0.373545 | 0.395155 | 0.027805 | 0.247608 | 0.235925 | 0.000035 | 2431.0 | 1017112.0 | 272 | 0 |
| `A_mlp` | 0.662339 | -0.000000 | [-0.000000, 0.000000] | 4/17 | 1.253867 | 0.736518 | 0.372820 | 0.506527 | -0.000000 | -0.000000 | 0.000000 | 0.000017 | 4485.0 | 1019166.0 | 8980 | 13408778 |
| `B_mlp` | 0.662022 | -0.000317 | [-0.001113, 0.000819] | 5/17 | 1.223258 | 0.735505 | 0.372528 | 0.326945 | 0.030609 | 0.284546 | 0.209770 | 0.000040 | 5551.0 | 1020232.0 | 10340 | 13928518 |
| `C_mlp` | 0.662295 | -0.000044 | [-0.001289, 0.001782] | 6/17 | 1.226485 | 0.735809 | 0.373097 | 0.376658 | 0.027382 | 0.246213 | 0.243473 | 0.000052 | 8169.0 | 1022850.0 | 11700 | 14448238 |
| `C_ridge_shuffled` | 0.662113 | -0.000226 | [-0.000695, 0.000415] | 4/17 | 1.254270 | 0.736072 | 0.373292 | 0.501500 | -0.000403 | -0.016135 | 0.013195 | 0.000033 | 2431.0 | 1017112.0 | 272 | 0 |
| `pointwise_ce_oracle` | 0.679950 | +0.017611 | [0.013843, 0.022241] | 17/17 | 1.168783 | 0.750683 | 0.395306 | NA | 0.085083 | 1.000000 | 0.133546 | 0.000001 | 1.0 | 1014682.0 | 0 | 0 |

- **Primary contrast entry**: `C_ridge - always_plus` on `participant-mean 19-class Macro-F1` -> {"anonymous_sorted_paired_deltas": [-0.005476903844229386, -0.002808597464555529, -0.0021395672915253683, -0.0015866894522261754, -0.0015797458244886098, -0.001543976164798011, -0.0009486380306791276, -0.0007345150761511876, -0.0004567472232083203, -0.0004542953342027145, -0.0004444445560275456, -0.00042477208397806443, -0.00013344766516532047, 6.308454814030195e-05, 0.0002819378392635574, 0.0006766642555964264, 0.0059414313694377], "ci95_high": 0.000424019582048134, "ci95_low": -0.0016722004495493938, "mean_difference": -0.0006923071763998455, "median_difference": -0.0004567472232083203, "n_pairs": 17, "negative_count": 13, "positive_count": 4, "zero_count": 0}
- All-arm CE/accuracy/transition/AUROC/CE-gain/oracle-recovery/switch/latency/FLOPs/memory paired summaries, anonymous sorted paired deltas, rotation-level aggregates and both K tables are in `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv` and `acmmm/paper_b/PB_L1_RESULTS.json`.

## L1C — Independent verification

- **Status:** `VERIFIED`; checks passed **369/369**; failure count **0**; no production policy/replay/metrics imports in checker.
- Coverage: {'configs_rotation_seed_K': 24, 'representative_full_trajectories': 24, 'deterministic_sampled_episodes_total': 768, 'sampled_episodes_per_config_min': 32, 'exact_action_mismatch_total': 0, 'delta_sign_mismatch_total': 0}
- Tolerances: {'float32_atol': 1e-06, 'float32_rtol': 1e-05, 'float64_metric_atol': 1e-10}
- Max errors: `{"P_plus_historical_parity_max_abs": 0.0, "action_mismatch_count_total": 0.0, "auroc_recompute_max_abs": 0.0, "delta_sign_mismatch_total": 0.0, "fit_only_standardizer_max_abs": 0.0, "float64_metric_reconstruction_max_abs": 0.0, "future_inertial_corruption_prefix_max_abs": 0.0, "historical_PB_N3D_periodic_metric_max_abs": 5.831632838848577e-07, "independent_delta_max_abs": 0.0, "independent_features_A_max_abs": 0.0, "independent_features_B_max_abs": 0.0, "independent_features_C_max_abs": 0.0, "independent_minus_logits_max_abs": 0.0, "independent_periodic_logits_max_abs": 0.0, "independent_plus_logits_max_abs": 0.0, "public_L1A_aggregate_recompute_max_abs": 4.163336342344337e-17, "public_L1B_aggregate_recompute_max_abs": 0.0, "ridge_refit_max_abs": 0.0, "sampled_delta_max_abs": 0.0, "sampled_features_A_max_abs": 0.0, "sampled_features_B_max_abs": 0.0, "sampled_features_C_max_abs": 0.0, "sampled_minus_logits_max_abs": 0.0, "sampled_plus_logits_max_abs": 0.0, "unacquired_visual_corruption_max_abs": 0.0}`

### Checker failure history (preserved; final checker VERIFIED)
- First checker attempt: `FAILED`, checks passed 296/369, failure_count 73.
- Root cause: Production CPU artifacts were produced on Slurm compute nodes with different CPU/BLAS reduction order than the login-node checker; local same-node production vs checker diagnostics were exact 0.0. This was not a methodology or implementation logic error and tolerances were not relaxed.
- Resolution: Reran complete production + A6000 benchmark + aggregation + checker in single Slurm job 15532845 on one node/environment (same thread env OMP/MKL/OPENBLAS/NUMEXPR=4, torch threads=4). Final checker VERIFIED 369/369, failure_count 0, all independent logits/Delta/features/actions/errors 0.0; historical PB-N3D metric diff 5.83e-7 within tolerance; public aggregate reconstruction 4.16e-17. No tolerance relaxation; failure record `acmmm/paper_b/pbl1c/CMJ_PBL1C_CHECKER_FAILURE_RECORD.json`.

### Key descriptive findings and negative findings
- **Primary K10 contrast is negative:** C ridge minus always P+ Macro-F1 = `-0.000853` (95% participant-bootstrap CI `[-0.001466, -0.000120]`; positive participants `3/17`). C ridge CE is lower than always P+ (realized CE gain `0.026270`; oracle recovery `0.239190`) but Macro-F1 does not improve.
- **Harmful-observation AUROC below 0.5 for learned predictors** (e.g., K10 C ridge `0.409480`, C MLP `0.395559`; score=-predicted Delta): predictors do not separate harmful rows above chance in this diagnostic.
- Always P- after acquisition and lower-entropy branch reduce Macro-F1 and worsen CE; fixed expiration selected tau=K (always P+) on policy-fit for every rotation/seed/K and therefore coincides with the periodic baseline; label-informed pointwise CE oracle improves all metrics (diagnostic only, not deployable).
- L1A shows positive mean Delta but a substantial harmful-frequency minority (about one third of rows) across both K settings, with larger harmful magnitude on acquisition rows; sign changes and transition/nontransition strata are tabulated in `PB_L1_RESULTS.json`.

## Governance, resources, and deliverables

- Private evidence root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbl1/` (not committed).
- Public deliverables: `acmmm/paper_b/PB_L1_RESULTS.json`; `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv`; `acmmm/paper_b/pbl1/CMJ_PBL1_PROTOCOL_FROZEN.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_CHECKLIST.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_EXECUTION_STATE.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_JOB_MANIFEST.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_RESOURCE_LEDGER.json`; `acmmm/paper_b/CMJ_PBL1_RESOURCE_ACCOUNTING.json`; `acmmm/paper_b/CMJ_PBL1_FINAL_VERIFICATION_RECEIPT.json`; stage reports/results/receipts under `pbl1a/`, `pbl1b/`, `pbl1c/`.
- Final resource accounting is in `CMJ_PBL1_RESOURCE_ACCOUNTING.json` and ledger; all Slurm attempts including failed/retried and local CPU are counted, with all private arrays/labels/logits/embeddings/weights/checkpoints/logs kept out of Git and public aggregate results containing no participant IDs.
- **STOP after PB-L1C**; no PB-L2, no recommendations/research decisions, no subsequent experiments.

