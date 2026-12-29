# ICME-R12I Final Report — Feature-Offset Intervention Fidelity Correction and Allocation-Specific Consequences

**Stage:** ICME-R12I (Tasks 0–4 complete; STOP after R12I).  
**Starting verified HEAD:** `54dacd8d6acb7d308dfb12ebdca4a4ccb2a6be51` on `codex/t0-transfer` (PR #3).  
**0B + Task 0 correction commit:** `2c295f7d053ef45922c193e4fca9425987c618ae`.  
**Historical preservation:** All R10–R12H-R artifacts, frozen protocols, negative classifications, and 0B audit outputs (`pilot/transfer/icme_r12i_audit/`) are preserved unmodified. An additive erratum (`R12I_0B_INTERVENTION_ERRATUM.md`) explicitly distinguishes 0B prediction centering ($P_c = P - \bar{P}$) from the approved intercept-preserving feature-offset intervention ($P_{\text{offset}} = P - \bar{P} + \bar{Y}_{\text{train}}$).

## 0. Intervention Correction & Direct Feature-Space Verification

- **Approved intervention:** $P_{\text{offset}} = P - \operatorname{mean}_t(P) + \bar{Y}_{\text{train}}$ (allocation-specific fitted training-target mean per ROI; not universe-core mean, not evaluation mean).
- **Separate diagnostics preserved:** original $P$, prediction centering $P_c = P - \bar{P}$, and double-centered $(Y - \bar{Y}_{\text{eval}},\, P - \bar{P})$.
- **Standalone `sklearn` verification (`R12I_STANDALONE_VERIFICATION_RECEIPT.json`, `r12i_coverage_manifest.json`):** **PASS 15/15** (`planned=15`, `executed=15`, `independently_compared=15`, `skipped=0`, `failed=0`):
  - Direct feature-space $\gamma=0$ ($X_{\text{eval}} - \bar{X}_{\text{eval},p} + \bar{X}_{\text{train}}$) vs $P_{\text{offset}}$: `max abs diff = 3.55e-15`.
  - Direct feature-space $\gamma=1$ vs original $P$: exact parity (`0.00e+00`).
  - Analytical shift identity $\operatorname{NMSE}(P_{\text{offset}}) - \operatorname{NMSE}(P_c) = \operatorname{mean}_{\text{roi}}[(\bar{Y}_{\text{train}}^2 - 2\,\bar{Y}_{\text{train}}\,\bar{Y}_{\text{eval}})/V]$: `max diff = 3.16e-16`.
  - Cross-arm and cross-representation shift cancellation: `0.00e+00` (`R12I_T2_CLOSURE_SUMMARY.json`).
  - Mean-energy sub-decomposition closure: `6.94e-18`; mean-alignment sub-decomposition closure: `2.71e-19`.
  - Coverage spans `common_balanced` strong `F1` (`A`, `C_rho0.01`), `N3`/`N6`/`N9`, `test`/`reference` namespaces, all 5 arms (`A`, `H`, `C_rho0.01`, `fixed_norm100`, `CV_1SE`), planted & null controls, repaired correlated participant-varying (`C1`, `F1`), `C2`, and `iid`.

## 1. Task 1 — Allocation-Specific Usefulness (Primary Test Draws, `D=500`)

Frozen R12H thresholds and original baselines (`zero_nmse`, `trainmean_nmse`) preserved (`R12I_T1_USEFULNESS_BY_ALLOC.csv`):

| Mode | `N3` | `N6` | `N9` | Pooled | Both Endpoints (`N3&N9`) | All Three | Useful Pairs (Pooled / Both EP / All 3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original `P` | 17 | 21 | 19 | 21 | 15 | 15 | 16 / 9 / 9 |
| `P_offset` (approved) | 29 | 29 | 27 | 29 | 27 | 27 | 25 / 20 / 20 |
| `P_c` (diagnostic) | 31 | 32 | 32 | 32 | 31 | 31 | 30 / 27 / 27 |

- **Audit of all 14 newly useful `P_c` readout pairs (`R12I_T1_NEWLY_USEFUL_14_AUDIT.csv`):** **14/14** transitioned exclusively via **`r2_pass: 0 -> 1`** (improvement over zero/train-mean CIs and Pearson `r` were already passing). Of these 14, **9** are also jointly useful under `P_offset` (and **4** across all three allocations).

## 2. Task 2 — Exact Mechanism Decomposition

Completed for `C1`/`F1`, all 5 arms, 10 primary conditions, and both `primary` (`D=500` test) and `reference` (`D=200` reference) draws (`R12I_T2_MECHANISM_DECOMP.csv`, `R12I_T2_D_INTERACTION.csv`, `R12I_T2_CLOSURE_SUMMARY.json`):
- Zero-relative NMSE decomposed into signed `mean_energy`, `temp_energy`, `mean_align`, `temp_align`.
- Mean prediction energy further decomposed into `ybar_train_sq`, `feat_offset_sq`, and `ybar_feat_offset_cross` (closure `6.94e-18`); mean alignment into `mean_align_ybar` and `mean_align_feat_offset` (closure `2.71e-19`).
- Total closures across `G`, `I`, and original `D_interaction`: `<= 9.24e-10` (floor inherited from legacy `repaired_v2` float32 `per_draw` base).
- All attributions are signed descriptive decompositions with paired uncertainty; no causal percentage claims are made.

## 3. Task 3 — Consequences Across All 120 Primary Reference Pair Cells

Independent reference draws (`D=200`, 2,000-resample paired bootstrap, seed `20261225`) for expected-risk decisions; primary test draws (`D=500`) for usefulness and finite-draw reversal rates (`R12I_T3_ALL_120_COMPARISON.csv`, `R12I_T3_ORIGINAL_11_RECONCILIATION.csv`, `R12I_T3_SUMMARY.json`):

| Metric (of 120 reference pair cells) | Original `P` | `P_offset` (approved) | `P_c` (diagnostic) |
|---|---:|---:|---:|
| Expected endpoint reversal | 46 | 24 | 38 |
| 3-label preferred-label disagreement | 51 | 28 | 43 |
| Jointly useful expected endpoint reversals (pooled) | 11 | 13 | 18 |

- **Transitions across all 120 cells (`orig -> P_offset`):**
  - Expected endpoint reversal: `persists=20`, `disappears=26`, `emerges=4`, `absent=70`.
  - 3-label preferred-label disagreement: `persists=24`, `disappears=27`, `emerges=4`, `absent=65`.
  - Joint usefulness (pooled): `persists=16`, `emerges=9`, `disappears=0`, `absent=95`.
- **Reconciliation & mechanism classification of the original 11 useful expected-risk reversals:**
  - **`feature_offset_dependent` (2/11):** `F1 | F1_planted|shared|correlated|strong` for `A vs C_rho0.01` and `A vs fixed_norm100`. Under `P_offset`, `A` shifts from `N6` to `N3`, matching `C_rho0.01` and `fixed_norm100`; **both** endpoint reversal (`G_a: +0.01344 -> -0.00594`) and 3-label disagreement disappear (finite reversal rate `1.000 -> 0.076`). Note that under `P_c`, endpoint reversal disappeared while `N6 vs N3` lingered — showing why retaining $\bar{Y}_{\text{train}}$ in $P_{\text{offset}}$ matters.
  - **`survives_offset_and_prediction_centering` (9/11):** both `F1 | common_balanced|shared|correlated|strong` cells (`A vs C_rho0.01`, `A vs fixed_norm100`; `pref = N9 vs N3`, finite reversal rate `1.000` under `P_offset`), both `C1 | C1_planted strong`, both `F1 | C1_planted strong`, `F1 | F1_planted moderate A vs fixed_norm100`, and both `F1 | F1_planted strong` `C_rho0.01/fixed_norm100 vs CV_1SE`.
- **Test-only sensitivity grids (`R12I_T3_SENSITIVITY_DESCRIPTIVE.csv`):** 456 rows (`sensitivity_rep`, `sensitivity_mechanism`, `D=100` test draws) reported descriptively only; explicitly tagged `TEST_ONLY_NO_INDEPENDENT_REFERENCE_CLAIM`.

## 4. Limitations, Resources, and STOP

- **Limitations:** Conditional Monte Carlo uncertainty given frozen R10 feature geometry, B360 manifests, and fixed evaluation participants with synthetic targets; no generalization claim to new participants or real fMRI targets.
- **Resources (cumulative including 0B, well within caps):** CPU **0.946 / 60 core-hours** (0B `0.322` + R12I 36-metric pass `0.624` + <0.05 analysis/verify), max workers **2 / 8**, RAM **<2 GB / 48 GB**, GPU **0**, incremental private storage **~0.11 GB / 8 GB**, downloads **0 B**.
- **STOP after ICME-R12I.** No real fMRI outcomes, NeuroBOLT, R13/R14 branch access, new teachers, datasets, mitigation search, architectures, or manuscript drafting.
