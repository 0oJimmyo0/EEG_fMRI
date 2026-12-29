# ICME-R16A Claim-to-Evidence Ledger

**Target:** IEEE ICME 2027 Main Track (6 pages). **Created:** `2026-12-24T20:48:35Z`.

## 245-Row Repaired Inventory Audit
- Total rows: **245** | Unique 5-tuple keys: **209** | Exact duplicates: **36** | Conceptual R10/R15B overlaps: **54**.
- Blank cells: **0** | By dataset: `{'ds007216': 234, 'ds003768': 4, 'ds002725': 4, 'NeuroBOLT': 3}`.
- Explicitly unavailable (never blank): `zero_nmse/train_mean_nmse/ci95 = 11`, `pearson_r/r2_eval/usefulness_status = 3`.
- Note: 36 exact duplicates (R10 vs R15B on A/H x 6 reps x 3 labels) plus 18 label-alias overlaps (R10 'C' vs R15B 'C_rho0.01'); NEVER count repeated records as independent experiments.

## Claims

### C1_COHORT_ROLES — Four dataset roles, budgets and participant counts
- **Value:** 68 active-design participants (78 total project cohort); never pooled
- **Denominator / Estimand:** 12 NeuroBOLT B360 LOO (+10 closed dev/test) + 23 ds007216 (10+13) + 22 ds003768 (10+12) + 11 ds002725 (6+5); synthetic R12I-V reuses ds007216 geometry (+0) | cohort design inventory
- **Uncertainty:** N/A (descriptive count)
- **Dataset / Status:** `NeuroBOLT, ds007216, ds003768, ds002725, Synthetic` | `descriptive_inventory`
- **Source:** `codex/t0-transfer@ded5743c3a5ca839b1875820fc289f2ab81c4203:pilot/transfer/icme_r15a/FOUR_DATASET_EVIDENCE_MATRIX.csv`
- **Verification:** R15A PASS 11/11; R16A Table 1 traced
- **Qualifications:** Heterogeneous targets, cohorts, LOO vs disjoint splits, overlapping B270/B180 and B360/B180 designs, no N9 on ds002725. Never pool.
- **Permitted wording:** Four distinct neuroimaging cohorts contribute 68 active-design participants (78 total including 10 closed NeuroBOLT dev/test participants), analyzed separately without pooling.

### C2_R10_REPLICATION_DIRECTION — R10/R11 directional replication failure / heterogeneity
- **Value:** ds007216 primary_F1_vs_C1 Arm A = +0.004487
- **Denominator / Estimand:** n=13 disjoint eval participants, 360 B360 allocations (120/label) | I_F1 - I_C1 = G(F1,A) - G(C1,A) on common-reference NMSE
- **Uncertainty:** 95% t-CI [+0.002819, +0.006155], p_t=7.72e-05, p_sf=2.44e-04, 13/13 positive
- **Dataset / Status:** `ds007216 (B360)` | `prospective_external_extension`
- **Source:** `codex/t0-transfer@ded5743c3a5ca839b1875820fc289f2ab81c4203:pilot/transfer/icme_r10/R10_INTERACTION_SUMMARY.csv`
- **Verification:** R16A replay PASS 54/54 NMSE (max_abs=5.56e-12 vs historical R10 CSV)
- **Qualifications:** Conditional on observed 10-participant training-core universes. Historical aggregate train_mean differs conceptually from allocation-specific R15B trainmean_nmse. Does NOT imply population generalization.
- **Permitted wording:** On ds007216 B360 (n=13 disjoint evaluation participants), the Arm A F1-minus-C1 endpoint gain difference is +0.004487 (13/13 positive, p_t=7.72e-5), demonstrating representation-dependent allocation sensitivity conditional on the training core.

### C3_R13_INTERACTIONS_AND_ZERO_REGRET_SCOPE — R13 prospective and exploratory interactions & zero-regret scope
- **Value:** ds003768 B270 D=+0.001711 (D_mean_err=+0.002368, D_centered=-0.000657); R13D max_cross_protocol_regret=0.000000
- **Denominator / Estimand:** ds003768 n=12 disjoint (B270 primary, B180 overlapping); ds002725 n=5 disjoint (B360/B180 overlapping, N3/N6 only, p_sf min=0.0625) | D = G(F1,A) - G(C1,A) decomposed into mean-error + centered; cross-protocol allocation regret
- **Uncertainty:** ds003768 B270 p_t=0.022 / p_sf=0.015; B180 p_t=0.518; ds002725 B360 p_t=0.154; B180 p_t=0.331
- **Dataset / Status:** `ds003768, ds002725 (NOT ds007216)` | `retrospective_mechanism_and_exploratory`
- **Source:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d:pilot/transfer/icme_r13d/R13D_FINAL_REPORT.md`
- **Verification:** Immutable git-object read-only (external private caches out of scope for R16A)
- **Qualifications:** Zero cross-protocol regret applies ONLY to ds003768 and ds002725; ds007216 has nonzero A/C preference disagreement (F1 N9 vs N3). B270/B180 and B360/B180 share participants.
- **Permitted wording:** Across the four R13D designs (ds003768 B270/B180, ds002725 B360/B180), mean-error dominates the significant ds003768 B270 interaction (+0.002368 of +0.001711), while cross-protocol regret is 0.000000 within those four designs only.

### C4_R14_CURVATURE_AND_ERRATUM — R14 controlled offset intervention, curvature specificity and R14B2 erratum
- **Value:** ds003768 B270 c_D=+0.002322 (12/12 pos, Holm-4=1.19e-5; 69% from negative I_c_C=-0.001601); R1_mean captures 79–82% of F1-C1 curvature
- **Denominator / Estimand:** ds003768 n=12 (B270/B180); ds002725 n=5 (B360/B180) | c_D = I_c_A - I_c_C; 3-way full-refit attribution A-B (fixed penalty refit) vs B-C (penalty reselection)
- **Uncertainty:** Holm-4: B270=1.19e-5, B180=0.00823, ds002725 B360=0.0913, B180=0.152
- **Dataset / Status:** `ds003768, ds002725` | `retrospective_intervention_with_erratum`
- **Source:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d:pilot/transfer/icme_r14b3/R14B3_FINAL_REPORT.md`
- **Verification:** Immutable git-object read-only; R14B3 6/6 PASS reported upstream
- **Qualifications:** Not specific to pretrained F1 (random R1_mean captures 79–82% on ds003768). R14B2 attribution corrected by R14B3: on B270, 94% of D(2)-D(1) comes from fixed-penalty refit (A-B), whereas on B180 penalty reselection (B-C) dominates D(1)-D(0).
- **Permitted wording:** Controlled offset curvature on ds003768 B270 is consistent in direction (12/12 positive) and primarily driven by negative I_c_C, but is not specific to pretrained F1 (random CBraMod captures 79–82%).

### C5_R15BV_F1_DISAGREEMENT_AND_SHRINKAGE — R15B-V F1 disagreement, stability, excess-risk G_excess and CV_1SE upper-grid saturation
- **Value:** orig F1 prefs: A=N9 (G=+0.002185, G_exc=+0.003905, df_N3=2.907), C=N3 (G=-0.002146, G_exc=-0.000427, df_N3=3.600), CV_1SE=N6 (G=-0.001718, G_exc=+0.000001, df_N3=0.007998, frac_1e5=1.000)
- **Denominator / Estimand:** n=13 disjoint eval participants; 25,200 alpha_records & effective-df entries (14 reps x 5 arms x 3 labels x 120 allocs) | G = NMSE_N3 - NMSE_N9; G_excess = G_model - G_alloc_trainmean; df = sum(s^2/(s^2+n*alpha_norm))
- **Uncertainty:** F1 A vs C_rho0.01: orig diff=+0.004332 (p_t=5.80e-05, Holm-6=3.48e-04); P_offset diff=+0.002997 (p_t=7.16e-04); CV_1SE G_excess p_t=0.481
- **Dataset / Status:** `ds007216 (B360)` | `retrospective_real_data_audit`
- **Source:** `codex/t0-transfer@ded5743c3a5ca839b1875820fc289f2ab81c4203:pilot/transfer/icme_r15b_v/R15BV_F1_READOUT_TABLE.csv`
- **Verification:** R16A exhaustive replay PASS (693/693 rows); R16A df independent linalg PASS (54/54, max_rel=9.13e-16); R15B-V penalty selection sampled 12/12 PASS (NOT exhaustive 25,200-entry CV refit)
- **Qualifications:** CV_1SE hits upper grid 1e5 in 100.0% of allocations across all 14 reps x 3 labels (max df across all entries reported in JSON) — NOT exactly intercept-only, and nonsignificance of G_excess does NOT prove equivalence. G_alloc_trainmean cancels identically (max_diff=0.00e+00) across readouts.
- **Permitted wording:** On ds007216 F1, competing readouts select different point-estimate allocations (A=N9, C_rho0.01=N3, CV_1SE=N6), with CV_1SE saturating the upper penalty bound (alpha_norm=1e5) in 100.0% of allocations across all 14 representations and yielding near-zero effective df and G_excess=+0.000001 (p=0.481); allocation-specific training-mean baseline cancels identically in readout-pair gain differences.

### C6_METRIC_SENSITIVITY_AND_USEFULNESS — Metric sensitivity and absolute predictive usefulness (real ds007216)
- **Value:** useful=0/90 (orig), 0/90 (P_offset), 0/90 (P_c); metric agreement (orig, 30 cells): all3=6/30, NMSE vs r=20/30 disagree, NMSE vs R2=4/30 disagree
- **Denominator / Estimand:** 90 cells per mode (6 reps x 5 arms x 3 labels); 30 rep x arm cells per mode for metric sensitivity | usefulness: impr_zero_ci_low>0 AND impr_tm_ci_low>0 AND r_mean>0 AND R2_mean>0; preferred label under NMSE vs Pearson r vs eval R2
- **Uncertainty:** All 90 cells/mode fail frozen usefulness criterion; R2 mean <= 0 in all 90 orig and P_offset cells
- **Dataset / Status:** `ds007216 (B360)` | `retrospective_real_data_negative_finding`
- **Source:** `codex/t0-transfer@ded5743c3a5ca839b1875820fc289f2ab81c4203:pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv`
- **Verification:** R16A replay PASS 270/270 usefulness rows & 90/90 metric sensitivity rows (max_abs=0.00e+00)
- **Qualifications:** Real-data ds007216 models do NOT achieve useful absolute prediction. Never recommend real-world data acquisition from relative allocation gains alone.
- **Permitted wording:** Zero of 90 ds007216 cells satisfy the frozen predictive-usefulness criterion under original, offset-removed, or prediction-centered scoring, and allocation preferences under NMSE disagree with temporal Pearson r in 20/30 rep x arm cells.

### C7_SYNTHETIC_STRINGENT_REVERSALS — R12I-V stringent synthetic reversals, distinct settings, intervention survival and regret
- **Value:** orig: 9 stringent pairs / 6 reversals / 6 disagreements (3 distinct teacher x rep x SNR settings); P_offset: 20/11/11; P_c: 27/16/17
- **Denominator / Estimand:** 120 primary reference pair cells on synthetic D=500 test / D=200 ref draws reusing ds007216 geometry | stringent usefulness (both readouts useful at N3, N6, and N9 individually), expected-risk sign reversal, 3-label disagreement, regret
- **Uncertainty:** Paired MC SE and shared-index bootstrap (0 flips vs historical) in R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv
- **Dataset / Status:** `Synthetic (ds007216 geometry only; NO real fMRI targets)` | `synthetic_controlled_simulation`
- **Source:** `codex/t0-transfer@ded5743c3a5ca839b1875820fc289f2ab81c4203:pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json`
- **Verification:** R12I-V standalone PASS 16/16; 120-cell replay 0 mismatches (max_diff=0.00e+00)
- **Qualifications:** The 6 original stringent reversals arise from only 3 distinct teacher x rep x SNR settings (2 feature_offset_dependent, 4 temporal_persistence) and are NOT independent replications. Conditional synthetic simulation only.
- **Permitted wording:** Under controlled synthetic targets (ds007216 feature geometry, zero real fMRI outcomes), 6 original stringent expected-risk reversals arise across 3 distinct teacher x representation x SNR settings (2 feature-offset-dependent, 4 temporally persistent), expanding to 11 under P_offset and 16 under P_c.
