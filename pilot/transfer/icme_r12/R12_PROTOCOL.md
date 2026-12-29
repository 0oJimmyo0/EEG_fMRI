# ICME-R12 Frozen Protocol — Prediction-Energy Theory and Methodological Validation

**Stage:** ICME-R12 (R12A–R12E). **Starting verified HEAD:** `3d1088a704a80b3541849a98db60aa3e4d6af1e6` on `codex/t0-transfer` (PR #3).
**Authorization:** explicit researcher prompt 2026-12-23; STOP after R12; no manuscript drafting; no third-dataset worktree/outcomes access.
**Data scope:** R12A/B use public literature/repositories and synthetic fixtures only. R12C/D use no participant data. R12E uses only frozen ds007216 v1.2.0 caches/allocations and R11 synthetic-null/known-signal private outputs read-only, plus public NeuroBOLT historical aggregates only. No new participant data, datasets, downloads, checkpoints, neural training, architecture changes, GPU jobs planned (CPU-only), or ACM MM/third-dataset access.
**Freeze rule:** This protocol, `R12_FROZEN_CONFIG.json`, and the frozen code files are frozen by `R12_PROTOCOL_FREEZE_MANIFEST.json` **before** executing R12C synthetic Monte Carlo or R12E retrospective diagnostics. Pre-freeze synthetic implementation tests (`R12_PRE_FREEZE_SYNTHETIC_TESTS.json`, deterministic fixtures/parity only) do not execute the full experiment. Post-freeze activation code (aggregation, decision, figures, reports, independent verifier) is additive and may not alter frozen diagnostic/readout/control definitions; any post-freeze debug attempt is preserved and disclosed.

## 1. Frozen readout and analytical definitions (from R12B)

Production readout: training-only StandardScaler (ddof=0, zero-variance scale=1), centered-design SVD, intercept-inclusive Ridge with `alpha_actual = alpha_normalized * n_fit`; evaluation features transformed with training statistics and centered by training design mean. Metrics: common-reference NMSE over 64 ROIs with `V_r` from training-universe targets (read-only frozen R10 definition), exact decomposition `NMSE = ZeroNMSE + energy_nmse + alignment_nmse`.

Prediction energy per unit target variance for fixed design/penalty (i.i.d. null proxy):
`K_exact = 1/n + (1/m) sum_i ||T_eval[:,i]||^2 s_i^2/(s_i^2+alpha_actual)^2`, where `T_eval = Z_eval_centered @ V` (implementation `analytic_energy_iid_from_Q`).
Train-only diagnostic uses inner participant-disjoint folds only:
`K_train(alpha_norm) = 1/n_outer + mean_f [ (1/n_val_f) sum_i ||T_val_f[:,i]||^2 s_f_i^2/(s_f_i^2 + alpha_norm*n_fit_f)^2 ]`.
No evaluation features or evaluation targets enter `K_train`, its calibration, or the control.

**Frozen complexity arms (synthetic and retrospective):**
- `A_tuned_ridge`: production Arm A: extended alpha grid (13 points `1e-7..1e5`), 3-fold participant-grouped inner CV on fit-fold target variance, lowest-alpha tie, outer refit.
- `fixed_df_0.01` and `fixed_df_0.05`: matched effective df `rho*n` via 200-step bisection on outer singular values (rho primary 0.01 matches R10 Arm C; rho 0.05 matches nominal control).
- `fixed_norm_100`: fixed normalized penalty `alpha_norm = 100.0` (target-independent; approximate isotropic df ~ 1/rho-1 ~ 0.01 when p≈n structure; NOT matched df in heterogeneous spectra).
- `NEC_0.01`, `NEC_0.05` (primary), `NEC_0.10`, `NEC_0.25`: null-energy-calibrated Ridge solving `G_train(alpha_norm) = rho0^2 * n_outer/(n_outer-1)` on the train-only inner-fold feature cache; strictly positive energy target; no trivial zero predictor by construction. Primary control predeclared `NEC_0.05`; sensitivity grid `{0.01,0.10,0.25}`.

## 2. R12C synthetic mechanism validation

**Seeds/units:** reps are independent Monte Carlo repetitions; target seeds are shared across scenarios in the same target group so representation interactions are paired; feature seeds scenario-specific and independent; deterministic SHA-256-derived seed labels frozen. Null: `SYNTH_NULL_REPS=600` per scenario. Known signal: `SYNTH_KNOWN_REPS=200` per scenario×SNR. q=64 ROIs; 9-participant training pool + 13 evaluation participants ×120 frames; allocations N3 = 3 participants ×120 frames (offset 0; random subset), N9 = 9 participants ×40 frames (random contiguous offsets); common-reference V from the 9-participant training universe full 120 frames.

**Frozen null scenarios (8):**
1. `iso_p800_iid`: p=800 isotropic, no feature temporal correlation, no participant shift, iid target group.
2. `pl_p380_iid`: p=380, feature-index AR(1) rho_feat=0.9 (power-law/Toeplitz spectrum), iid targets.
3. `pl_p800_iid`: p=800, powerlaw, iid targets.
4. `pl_p1140_iid`: p=1140, powerlaw, iid targets.
5. `spike_p800_iid`: p=800, rank-8 spiked factors strengths 8·0.5^k plus isotropic noise, iid targets.
6. `shift_p800_iid`: p=800, powerlaw, participant-level Gaussian shift tau=0.7, iid targets.
7. `ar_iso_p800`: p=800, isotropic, feature temporal AR(1) phi_x=0.7, target AR(1) phi_y=0.7 (correlated target group).
8. `ar_shift_pl_p800`: p=800, powerlaw + phi_x=0.7 + participant shift tau=0.7, target AR(1) phi_y=0.7.

**Primary paired representation interaction contrasts (5):** `(pl_p800_iid, iso_p800_iid)`, `(pl_p800_iid, spike_p800_iid)`, `(shift_p800_iid, pl_p800_iid)`, `(pl_p380_iid, pl_p1140_iid)`, `(ar_shift_pl_p800, ar_iso_p800)`. For each rep and arm: participant-level energy/alignment/NMSE; `G_r` = N3−N9 participant mean; `I_pair = G_r - G_ref`; participant-level 95% t CI computed across 13 eval participants per rep for uncertainty-coverage/false-positive reporting.

**Frozen known-signal scenarios (3):** `known_iso_p800`, `known_pl_p800`, `known_shift_ar_pl_p800`; SNR (signal variance / noise variance) `{0.1, 0.5, 2.0, 8.0}`; rank-4 signal from 4 random feature columns (R11-like planted positive control), target noise phi_y as scenario; 200 independent reps per scenario×SNR; features/caches reused across SNR within a rep; independent noise per SNR; all 8 arms evaluated. Predictive improvement `Imp = ZeroNMSE − NMSE = -(energy+alignment)`; positive means better than zero predictor.

**Estimands reported with Monte Carlo uncertainty:** prediction energy (N3,N9 and difference), target alignment, allocation interactions G and I, signed/absolute bias, null false-positive rate (per-rep 95% t CI excludes 0), reversal frequency (sign disagreement between arms across repetitions/pairs), analytic-vs-MC differences, participant-level t-CI coverage in a dedicated fixed-design coverage fixture (analytic truth known: i.i.d. and AR(1) targets; 600 independent target draws; fixed features; arms fixed_df .01/.05, fixed_norm100, NEC_0.05; 95% t CI across 13 eval participants vs known conditional expected energy), and absolute predictive validity (known-signal improvement/NMSE<zero; null NMSE vs zero predictor). MC uncertainty uses sample mean, sample SD, SE, normal 95% CI over independent reps; paired bootstrap (10,000 resamples over rep index, seed 20261222) for arm-difference/ratio CIs.

**R12C/D predeclared success criteria:**
- Diagnostic analytic formula validation: R12B exact fixtures PASS required; synthetic i.i.d.-scenario fixed-arm mean realized energy agrees with analytic `K_exact` within 5% relative (or 3 MC SE whichever larger); correlated-target ratio reported and must be >1 (temporal inflation) if target autocorrelation positive.
- Train-only diagnostic rank/calibration: across fixed-arm null cells (scenarios×allocations), Spearman correlation between `K_train` and realized mean energy ≥0.80 and calibration slope/median ratio reported; `NEC` calibration such that mean realized energy across scenarios/allocs ratio max/min ≤1.25 (or substantially reduced vs Arm A). (Calibration failure is reported, not hidden.)
- Null mitigation success (`NEC_0.05` vs `A_tuned_ridge`, `fixed_df_0.01`, `fixed_df_0.05`): let `H_arm` = mean across the 5 primary pairs of `|mean_reps I_pair|` (and secondary `G` bias across 8 scenarios). Require `H_NEC <= 0.5 * H_comp` for each comparator with paired-bootstrap 95% CI upper of `H_NEC - H_comp < 0`; and per-rep null significant rate (t-CI excludes 0 for I) reduced by ≥50%; and `|mean G|` averaged across scenarios reduced relative to each comparator. (If comparator H is near 0, require absolute H_NEC ≤ 0.001; all values reported regardless.)
- Known-signal preservation success: at SNR=8.0, `Imp(NEC_0.05)>0` with 95% MC CI excluding 0 in every known scenario; at SNRs {0.5,2.0}, pooled across scenarios retention `Imp(NEC)/Imp(A) >= 0.75`; at SNR=0.1 report only (no power gate); energy_NEC >1e-6 (no trivial zero predictor); and no scenario at any SNR has mean `Imp(NEC)` significantly negative (95% CI upper<0) while Arm A is positive. Tradeoff/sensitivity budgets reported.
- Classification: `MITIGATION_SUPPORTED` iff null mitigation success AND known-signal preservation success; `NULL_CONTROL_TRADEOFF` iff null reduction succeeds but preservation fails; `DIAGNOSTIC_VALID_BUT_CONTROL_INSUFFICIENT` iff analytic/diagnostic validation succeeds but null reduction fails; `NOT_SUPPORTED` otherwise. No post-outcome tuning of rho0/scenarios/thresholds.

## 3. R12E retrospective diagnostics on frozen ds007216 caches

**Scope:** 14 frozen representations (`C1,C2,F1,F2,R1_seed{11,23,47,89,137},R2_seed{...}`) × 10 training universes × 36 B360 allocations (12 draws×N3/N6/N9) = 5,040 allocation fits; all read-only R10/R11 private caches; no new data. For each allocation/rep, fit/evaluate the frozen 8 arms (exact same production math) on real targets and compute frozen diagnostics `K_exact` and `K_train`; additionally validate frozen diagnostics against R11 frozen synthetic-null control arrays (10 phase-surrogate draws × arms A, C_rho0.01) for every rep/universe/allocation.

**Predeclared retrospective estimands:**
- `K_exact` / `K_train` vs R11 synthetic-null observed `energy_nmse` across all rep×universe×allocation×draw cells and arm strata; Spearman correlation, Pearson, calibration slope/ratio, mean absolute log ratio; separate fixed-df C and adaptive A.
- Predicted vs observed N3−N9 energy gaps and F1−C1 / C1 reference interactions in R11 synthetic-null; sign/match rates.
- Real ds007216 metrics for all arms; primary F1−C1 interaction (Arm A vs fixed_df_0.01 vs fixed_norm_100 vs NEC_0.05), C1/F1 absolute NMSE/zero-predictor comparisons, participant-level paired inference n=13 (mean, 95% t CI, paired-t p, bootstrap 10,000 seed 20261222 corrected indexing, exact sign-flip p) and decomposition into energy/alignment; no confirmatory claim; no rewriting R10/R11 artifacts.
- Numerical closure: every metric satisfies `|NMSE-(Zero+energy+alignment)|≤1e-8`; replay parity of Arm A and fixed_df_0.01 participant metrics against frozen R10/R11 private metrics (tolerance 1e-6 absolute/relative scale-aware) reported.

**Predeclared retrospective classification rules:**
- `RETRO_DIAGNOSTIC_SUPPORTED`: Spearman(K_exact, observed R11 synthetic-null energy) ≥0.90 for both fixed-df C and adaptive A strata, AND Spearman(K_train, observed energy) ≥0.80 for at least one train-only stratum, AND R11 null energy gap N3−N9 prediction-vs-observation Pearson correlation ≥0.80 across rep/universe/allocation cells.
- `RETRO_DIAGNOSTIC_PARTIAL`: at least one of those thresholds met; else `RETRO_DIAGNOSTIC_NOT_SUPPORTED`.
- Retrospective control effect on real ds007216 is descriptive: report `I_F1−C1` for each arm and decomposition; label `REAL_INTERACTION_ATTENUATED` if `|I_NEC|≤0.5|I_A|`, `REAL_INTERACTION_SIMILAR` if `0.5<|I_NEC|/|I_A|<1.5`, `REAL_INTERACTION_STRENGTHENED` if ratio≥1.5 (sign reversal separately reported); no claim that attenuation is true signal or artifact in the absence of signal truth.

## 4. Independent verification, resources, preservation

- **Independent verifier:** re-derive formulas independently (small explicit fixtures), regenerate and replay synthetic MC shards independently for selected scenarios/reps (exact seed reproduction), directly refit selected synthetic/real readouts with independent production path (`p6b1_fitting`/direct solve), verify frozen hashes, public-safety/privacy scan, summary statistics/CI bootstrap recomputation, decision labels, numerical closure, and public-vs-private segregation. Final receipt PASS required before completion claims/commit.
- **Resource caps:** CPU ≤180 core-hours, ≤8 workers, RAM ≤48 GB, GPU ≤4 A6000-hours if justified (CPU-only planned; GPU 0), incremental private storage ≤20 GB. All attempts/logs preserved; failures counted.
- **Privacy:** public artifacts contain only aggregate summaries/figures/receipts; no participant identifiers, private paths, caches, predictions, credentials, or private hashes; private arrays remain outside Git.
- **Stop:** explicit STOP after ICME-R12; no manuscript drafting, no third-dataset execution, no R13/exploratory expansion.
