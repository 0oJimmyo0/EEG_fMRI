# ICME-R12I 0B Pre-Implementation Fidelity Audit Report

**Status:** **PASS** (all sections A–E and 120-cell offset-removal classification completed; historical R12H/R12H-R outputs and decisions preserved untouched).  
**Scope:** Additive read-only audit of committed R12H-R code (`54dacd8`), frozen protocol (`R12H_PROTOCOL.md`), and private artifacts (`repaired_v2`). No generator modification, no mutation of historical R12H files.

## Section A — Allocation Decision Semantics
- Verified in `r12h_analyze.py` that `preferred_label_margin_N3_N9` equals endpoint gain `G = NMSE_N3 - NMSE_N9` identically (`max abs diff = 0.00e+00`).
- Preserved `G = NMSE_N3 - NMSE_N9` and separately computed best-vs-second-best NMSE margin across `{N3, N6, N9}`, paired contrasts (`N3-N9`, `N3-N6`, `N6-N9`) with 95% CIs, preferred-label disagreement, cross-protocol regret (absolute and relative), and 2,000-resample reference-draw bootstrap preference stability in `R12I_0BA_ALLOCATION_SEMANTICS.csv` and `R12I_0BA_PAIR_SEMANTICS.csv`.
- **Endpoint sign reversal vs three-label decision disagreement (120 primary reference pair cells):** `both=44`, `endpoint_only=2`, `label_only=7`, `neither=67` (46 total endpoint expected reversals; 51 total 3-label disagreements).
- **N6-winning cases (11 reference cells total):** verified explicitly, including `F1_planted|shared|correlated|strong`:
  - Arm `A`: prefers `N6` (`0.809994` vs `N9=0.811706` vs `N3=0.825148`), bootstrap stability `1.0000` (`N6`), endpoint `G=+0.013441`, best-vs-second margin `+0.001713`.
  - Arm `CV_1SE`: prefers `N6` (`0.815812` vs `N9=0.816659` vs `N3=0.862711`), bootstrap stability `0.9985` (`N6`, `0.0015` `N9`), endpoint `G=+0.046052`, best-vs-second margin `+0.000847`.

## Section B — Test/Reference Provenance
- Reconstructed joins independently on explicit composite keys across all published CSVs: **0 duplicates**, exact completeness and identical condition/arm/metric ordering (`580` expected-risk/usefulness/gain rows, `696` reversal rows).
- **Reconciliation of the 6 test vs reference discrepancies** (both grids have 46/120 expected-reversal flags, with **3 `test_only` and 3 `ref_only`**):
  - All 6 occur in the **non-useful** `common_balanced|shared|correlated|weak` condition (near-zero `|G|` crossings, `~1e-5` to `2e-4`):
    - `C1`: `A vs C_rho0.01` (`test_only`), `A vs fixed_norm100` (`test_only`), `A vs CV_1SE` (`ref_only`).
    - `F1`: `A vs C_rho0.01` (`ref_only`), `C_rho0.01 vs fixed_norm100` (`test_only`), `C_rho0.01 vs CV_1SE` (`ref_only`).
  - None of the 6 are useful, and none are classified as independently reference-confirmed. Primary test draws (`D=500`) are used exclusively for usefulness and finite-draw reversal rates; independent reference draws (`D=200`) exclusively for expected-risk reversals, preferences, and regret. Full table: `R12I_0BB_TEST_REF_DISCREPANCIES.csv`.

## Section C — Sufficient Statistics and Numerical Fidelity
- Confirmed `repaired_v2` / `r12h_engine_fast.py` did not save mean vs temporal components separately (`P1, P2, Y1, YP`), and confirmed historical `r12h_sim_repair_v2.py` checked checkpoint existence only (`is_file()`) without hash/schema validation.
- Quantified legacy float32 truncation across all **1,440** `repaired_v2/tasks` files (`per_draw` float32 vs `sums` float64): `max mean abs diff = 1.78e-8`, `max closure in f32 per_draw = 1.79e-7`.
- Extended sufficient-statistics calculation additively in float64 using the exact `L_mean (13×360)` identity across all **720** `C1`/`F1` allocations (`D=500` test + `D=200` reference, `0.322` CPU core-hours, SHA-256 + schema provenance sidecars).
- **Float64 vs legacy float32 decision parity (`R12I_0BC_F64_VS_F32_PARITY.json`):** `0` usefulness flips, `0` preferred-label flips, `0` expected-reversal flips.
- **Regression tests (`R12I_0BC_REGRESSION_TESTS.json`):** **PASS 6/6** (distinct source/destination indices, condition-tagged sentinel routing, null conditions, all allocation labels and 360-frame budget, disjoint deterministic draw namespaces, fail-closed checkpoint provenance guard).

## Section D — Synthetic-Generation and Estimand Fidelity
- Verified exact match to frozen protocol (no generator modification):
  - Shared feature-latent standardization across all 23 participants × 120 frames (`ddof=0`); global RMS=1 normalization of teachers and residuals across 23 × 120 × 64. Disclosed as shared normalization and conditional simulation interpretation.
  - Realized pooled ranks (`1e-10` tolerance): `C1_planted|shared = 4`, `F1_planted|shared = 4`, `common_balanced|shared = 16`, all three `participant_varying = 64`.
  - Training-only fitting, participant-disjoint evaluation (`13` eval participants disjoint from `10` train-core), 120 manifests per label (`N3/N6/N9`), 360 total frames, common-reference `V`, and preserved frozen thresholds/pairs/alpha grids/rules.

## Section E — Verification Coverage & Independent `sklearn` Replay
- Pre-frozen coverage manifest (`0b_coverage_manifest.json`): **13 planned, 13 executed, 13 independently compared, 0 skipped, 0 failed — PASS** (`R12I_0BE_INDEPENDENT_REPLAY.json`).
- Independent `sklearn.preprocessing.StandardScaler` + `sklearn.linear_model.Ridge` fitting and independently constructed scoring/offset-removal paths (zero shared transformation helpers):
  - `max pred_diff = 3.55e-15`
  - `max f64_met_diff = 4.40e-15`
  - `max df_diff = 7.11e-15`
  - `max stored f32_met_diff = 5.85e-8`
- Covers `common_balanced` strong `F1` (`A`, `C_rho0.01`), `N3`/`N6`/`N9`, `test`/`reference` namespaces, all 5 arms (`A`, `H`, `C_rho0.01`, `fixed_norm100`, `CV_1SE`), planted & null cells, repaired correlated participant-varying conditions (`C1` and `F1`), `C2`, and `iid`.

## Offset-Removal (`P_c = P - P1`) Classification Across All 120 Primary Reference Pair Cells
Full per-cell metrics and exact component attributions: `R12I_OFFSET_REMOVAL_ALL_120_CELLS.csv` and `R12I_OFFSET_REMOVAL_SUMMARY.json`.
- **All 120 cells:**
  - Expected-risk endpoint reversal rule: `persists=25`, `disappears=21`, `emerges=13`, `absent=61` (46 before → 38 after).
  - Raw endpoint sign reversal: `persists=26`, `disappears=20`, `emerges=18`, `absent=56`.
  - 3-label preferred-label disagreement: `persists=27`, `disappears=24`, `emerges=16`, `absent=53`.
  - Joint usefulness (primary test draws only): `persists=16`, `emerges=14`, `disappears=0`, `absent=90`.
- **Original 11 useful expected-risk reversals:**
  - Endpoint `G` expected-risk reversal: **9 persist** (including both `F1 common_balanced strong` cells), **2 disappear** (`F1 | F1_planted strong` `A vs C_rho0.01` and `A vs fixed_norm100`).
  - 3-label preferred-label disagreement: **11/11 persist** (even where endpoint sign reversal disappeared in the two `F1_planted strong` cells, `N6 vs N3` persists!).
  - Joint usefulness (primary test draws): **11/11 persist**.
  - Opposing mean vs temporal contributions in `G_a - G_b`: **5/11 cells** (`F1 common_balanced strong` `A vs C`, `A vs fixed_norm100`; `F1 C1_planted strong` `A vs C`, `A vs fixed_norm100`; `F1 F1_planted moderate` `A vs fixed_norm100`).
- **Notable newly emerging reversals (13 total):**
  - `C1 | C1_planted strong | A vs CV_1SE` (jointly useful after centering: `use_orig=0 → use_ctr=1`, `pref_ctr=N9/N3`).
  - `F1 | F1_planted strong | A vs CV_1SE` (useful both before and after; endpoint reversal emerges, yet both arms prefer `N6`).
- **Target-only cancellation verified:** double-centering `(Y - Y1, P - P1)` matches `P`-only centering `(Y, P - P1)` in `G` (`max diff = 2.66e-15`) and regret (`max diff = 4.44e-16`).
- **Interpretation caveat:** `mean_energy`, `temp_energy`, `mean_align`, and `temp_align` attributions are exact descriptive algebraic decompositions of risk differences, NOT causal mechanism claims.
