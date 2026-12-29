# FINAL REPORT — ICME-R18X-V (Synthetic Parity Resolution & Extension Verification)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `742288f5cf19bf03081941f0e37201dada489b46`
- **Scope:** Additive verification and matched-protocol repairs strictly under `pilot/transfer/icme_r18xv/`. **Zero** manuscript edits, **zero** historical overwrites, **zero** GPU hours, **zero** downloads.
- **Overall verification status:** `PASS_WITH_DISCLOSED_C1_BUDGET_CAP` (`R18XV_INDEPENDENT_VERIFICATION_RECEIPT.json`).

## 1. Root Causes Resolved (`R18XV_SYNTHETIC_PARITY_LEDGER.json`)
1. **Exp 1 draw-namespace mismatch (`7.945e-04` → `0.000e+00`):** `r18x_exp1_p3_full500.py` compared `500` primary `test` draws against `R12I-V`'s `200` disjoint `reference` draws. Against `R12I primary`, it was already `3.656e-10` NMSE / `1.303e-10` `r`. Reissued matched-protocol table (`500` test useful `Z95` + `200` ref + `BOOT_REPS=2000`) matches `R12I-V` bit-for-bit (**`0.000e+00`** on `ga/gb` and bootstrap CIs).
2. **Exp 2 global inner-CV denominator bug (`2.022e-03 / 1.048e-02` → `2.488e-10 / 2.230e-10`):** `r18x_exp2_p2_full200.py` divided inner-CV ROI MSE by outer universe-core variance `V_ch` instead of fitting-fold variance `yvar_fit` (`r12h_engine.py:231`). Fixed (`yvar_fit`, exact `<=` 1-SE, exact `float64` SVD): smoke parity vs. `r12h_engine` is **`4.441e-16`**, and `F1` `ref200` parity drops **8×10⁶×** (`A_global`) and **4.7×10⁷×** (`CV_1SE_global`) to the exact `float32` floor of `repaired_v2`.
3. **Top-`k` `beats_zero` ambiguity (`183/768` point-est vs. `0/768` 95% CI):** Full `N3/N6/N9` export matches `R18X` to **`4.441e-16`** and confirms **`183/768`** point-estimate `nmse < zero_nmse` vs. **`0/768`** 95% paired-$t$ CI `beats_zero` and **`0/768`** `complete_useful` (`max R² = -0.001760`). Eval isolation is strict (`0/5,760` leaks), **with disclosed 9-participant universe-level ROI ranking** before masking `N3`/`N6`/`N9`.

## 2. Verified Key Findings
- **Matched Exp 1 (NMSE vs. Pearson `r`, `F1`):** `NMSE`: `11/18` strict reversals (`6/9` `R12I-V` boot). **Pearson `r`:** **`6/18` strict reversals**, **`4/8` stringent-useful pairs pass `exp_rev_boot`** (**`3/6`** original `R12I-V` pairs; **`2/6`** also have `pref_a != pref_b`: `A` vs. `F100` mod `N6/N3`, `F100` vs. `CV-1SE` str `N3/N6`, max regret `1.95%`).
- **Matched Exp 2 (`F1` per-ROI $\alpha_r$, `500` test + `200` ref + `BOOT_REPS=2000`; `roi_only=True` exact `0.0` vs. `all6`):**
  - `orig`: `13` total useful reversals (**`7` involving ROI-$\alpha$, `7/7` boot**, max regret **`4.52%`**).
  - `offset`: `13` total useful reversals (**`8` involving ROI-$\alpha$, `8/8` boot**, max regret **`2.40%`**).
  - `pc`: `18` total useful reversals (**`12` involving ROI-$\alpha$, `12/12` boot**, max regret **`2.74%`**).
- **Real-data audits (`R18XV_REAL_DATA_AUDIT.json`):** `41/120` (`NMSE vs. r`), `41/120` (`NMSE vs. R²`), `82/120` (`r vs. R²`), **`0` `N9` preferences** (`0.000e+00` vs. `R16CR`); Pearson `|D^(r)|` restricted-shift expectation across `k=9..111` collapses **`0.004668 → 0.000050`** (`98.94%`); per-ROI `ds007216` `F1 A_ROI` prefers `N3` `4/4` (`0/48` beats zero, `zero_nmse_N3 = 0.973361` on `16/16`, `D_ROI` rises `4/4`).

## 3. Resource Accounting (`R18XV_RESOURCE_LEDGER.json`)
- **Total cumulative CPU:** **`94.79 / 100.00` core-hours** (`0` GPU hours, `0` downloads, `2.8 MB` private checkpoints).
  - `slurm_15532190` (`TIMEOUT`, `04:00:28`): `58.544` core-h (preserved failed attempt).
  - `slurm_15534242` (`CANCELLED_AT_BUDGET_STOP`, `02:27:35`): `35.088` core-h (saved verified `F1` `ref200` + `test500` checkpoints; stopped cleanly before exceeding `100.0` core-h).
  - Local `r18xv_topk_full_export.py` (`26m47s`), `roi2_vs_all6` check (`9m59s`), smoke/audit: `1.159` core-h.
- **Unresolved / Budget-Capped:** `C1` matched-protocol per-ROI synthetic check (`C1` has only `1/12` stringent-useful global arms, `0` global pairs) — excluded from promotion (`P-11`).

## 4. Promotion Matrix (`R18XV_PROMOTION_MATRIX.csv`)
- **MAIN (`P-1..P-3`):** core `R16C-R/R16D` findings; real-data `NMSE vs. r` shift collapse (`0.004668 → 0.000050`); metric sensitivity (`41/41/82`, `0` `N9` prefs).
- **SUPPLEMENT (`P-4..P-7`):** matched synthetic Pearson-`r` reversals, matched `F1` per-ROI reversals, real `ds007216` per-ROI check, full `N3/N6/N9` top-`k` export (with 9-participant ranking budget caveat).
- **EXCLUDE (`P-8..P-11`):** superseded `R18X-R` mismatched runs, ambiguous point-estimate `beats_zero`, and budget-capped `C1` per-ROI run.

**Explicit STOP after ICME-R18X-V.** No manuscript edits or experimental expansion.
