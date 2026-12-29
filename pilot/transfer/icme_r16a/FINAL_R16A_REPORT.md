# ICME-R16A Final Report — Reproducibility Closeout & Manuscript Evidence Freeze

**Classification:** **`MANUSCRIPT_EVIDENCE_READY_WITH_EXCLUSIONS`**  
**Target:** IEEE ICME 2027 Main Track (6 pages).  
**Branch / Starting HEAD:** `codex/t0-transfer` @ `ded5743c3a5ca839b1875820fc289f2ab81c4203` (PR #3).  
**Read-only external ref:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d` (immutable `git show`/`git ls-tree` only).  
**Status:** Complete; **STOP after ICME-R16A** (no R16B, manuscript drafting, new experiments, or expansion).

---

## 1. Verification Results

- **Task 0 — Frozen Contract:** [R16A_VERIFICATION_CONTRACT.json](R16A_VERIFICATION_CONTRACT.json) (local SHA-256s, `participant_metrics_r15b.npz` SHA-256 match = `True`, external git blob SHAs, RNG `seed=20261225`, `10,000` shared-index resamples, tolerances, resource caps).
- **Task 1 — Independent Decision-Level Replay:** [R16A_REPLAY_RECEIPT.json](R16A_REPLAY_RECEIPT.json) — **PASS `9/9`, `693/693` rows compared, `0` mismatches**, `wall=2.13s`.
  - `R15B_ABSOLUTE_AND_USEFULNESS`: `270/270`, `max_abs=0.00e+00` (`useful=0/90` in `orig`/`offset`/`pc`).
  - `R15B_ALLOCATION_DECISIONS`: `90/90`, `max_abs=1.11e-16`.
  - `R15B_PAIRWISE_READOUT_COMPARISON`: `108/108`, `max_abs=3.05e-16`.
  - `R15B_HOLM_MULTIPLICITY_6REPS`: `12/12`, `max_abs=6.11e-16` (exact standalone Holm step-down; `statsmodels` not installed).
  - `R15B_OFFSET_DECOMPOSITION`: `36/36`, `max_abs=0.00e+00`.
  - `R15B_METRIC_SENSITIVITY`: `90/90`, `max_abs=0.00e+00` (`orig`: `all3=6/30`, `NMSE vs r=20/30` disagree, `NMSE vs R2=4/30` disagree).
  - `R15BV_INTERCEPT_SHRINKAGE_DIAGNOSTIC`: `30/30`, `max_abs=3.05e-16`.
  - `R15BV_F1_READOUT_TABLE`: `3/3`, `max_abs=0.00e+00`.
  - `R10_ABSOLUTE_PERFORMANCE_54_NMSE`: `54/54`, `max_abs=5.56e-12` (within `1e-10` vs historical R10 CSV).
  - Preserved sampled penalty-selection verification from R15B-V: `12/12 PASS` (`max_rel_diff=6.28e-16`) — explicitly NOT claimed as exhaustive `25,200`-entry CV refit.
- **Task 2 — Complete Shrinkage & Effective `df` Diagnostics:** [R16A_SHRINKAGE_DF_SUMMARY.json](R16A_SHRINKAGE_DF_SUMMARY.json), [R16A_PENALTY_AND_DF_BY_REP14.csv](R16A_PENALTY_AND_DF_BY_REP14.csv), [R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv](R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv) — **PASS**, `wall=455.5s`.
  - `25,200` total `alpha_records` & effective `df` entries (`14 reps × 5 arms × 3 labels × 120 allocs`).
  - Independent direct linear-algebra `trace(X (X^T X + n*alpha*I)^{-1} X^T)` check: **`54/54 PASS`, `max_rel=9.13e-16`**.
  - Participant-level allocation-specific intercept equality across all 5 readouts × 6 reps: `max_abs=2.22e-16`.
  - Common-baseline cancellation across all `10` unordered readout pairs × `6` reps (`60/60`): `max_abs=0.00e+00`.
  - **`CV_1SE` upper-grid saturation:** `min_frac_eq_1e5 = 1.0000` across **ALL 14 representations × 3 labels**; `max_df = 0.011394`.
  - `F1` mean `df`: `A = {N3: 2.907, N6: 2.830, N9: 2.348}`, `C_rho0.01 = {N3: 3.600, N6: 3.600, N9: 3.600}`, `CV_1SE = {N3: 0.00800, N6: 0.00800, N9: 0.00800}`.
  - `F1` `N6 vs N3` (absolute): `alloc_trainmean N3-N6 = +0.000115 (p=0.871)`, `CV_1SE N3-N6 = +0.000114 (p=0.871)`, `A N3-N6 = +0.001286 (p=0.207)`, `C N3-N6 = -0.000627 (p=0.546)`.
  - `F1` `CV_1SE` `G_excess`: `N3-N9 = +9.95e-7 (p=0.481)`, `N3-N6 = -2.05e-7 (p=0.926)`, `N6-N9 = +1.20e-6 (p=0.325)`. (Not claimed equivalent; not claimed exactly intercept-only.)

## 2. Registry & Publication-Ready Numerical Inputs

- **Task 3 — Claim-to-Evidence Ledger:** [R16A_CLAIM_TO_EVIDENCE_LEDGER.json](R16A_CLAIM_TO_EVIDENCE_LEDGER.json) & [.md](R16A_CLAIM_TO_EVIDENCE_LEDGER.md) (`7` claim areas + `7` explicit methodological distinctions + `245`-row inventory audit: `209` unique 5-tuple keys, `36` exact duplicates, `54` conceptual R10/R15B overlaps, `0` blanks, explicit unavailable markers `11` null/CI & `3` r/R2/usefulness).
- **Task 4 — Tidy Public-Safe Aggregate CSVs:**
  - [FIG1_F1_ALLOC_CURVES.csv](FIG1_F1_ALLOC_CURVES.csv)
  - [FIG2_OFFSET_AND_SHRINKAGE.csv](FIG2_OFFSET_AND_SHRINKAGE.csv) & [FIG2B_F1_4TERM_DECOMP.csv](FIG2B_F1_4TERM_DECOMP.csv)
  - [FIG3_SYNTHETIC_REVERSALS_REGRET.csv](FIG3_SYNTHETIC_REVERSALS_REGRET.csv)
  - [TABLE1_COHORT_DESIGN.csv](TABLE1_COHORT_DESIGN.csv)
  - [TABLE2_CROSS_DATASET_FINDINGS.csv](TABLE2_CROSS_DATASET_FINDINGS.csv)
  - [R16A_FIGURE_SPEC_AND_EXCLUSIONS.md](R16A_FIGURE_SPEC_AND_EXCLUSIONS.md)

## 3. Exclusions & Resource Usage

- **Key Exclusions:** no real-world acquisition recommendation (`0/90` useful on `ds007216`); no pooling across `68` active-design participants; `R13D` zero regret scoped strictly to `ds003768`/`ds002725`; sampled `12/12` vs exhaustive `25,200` sklearn inner-CV refit; `6` synthetic stringent reversals arise from `3` distinct settings; `CV_1SE` nonsignificance ≠ equivalence; random `R1_mean` captures `79–82%` of `ds003768` curvature; external private arrays out of scope.
- **Resources ([R16A_RESOURCE_LEDGER.json](R16A_RESOURCE_LEDGER.json)):** CPU `0.13 / 15.0` core-h, workers `1/4`, RAM `~0.5 / 8.0 GB`, GPU `0`, incremental private storage `0.0 / 2.0 GB`, downloads `0`, installs `0`.
