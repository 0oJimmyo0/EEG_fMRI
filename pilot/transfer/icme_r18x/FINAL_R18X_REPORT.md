# FINAL REPORT — ICME-R18X (Reviewer-Driven Diagnostic Ablations)

- **Branch:** `codex/t0-transfer` (starting HEAD `0539dcd70e17e57aa86c3df5f692a0ae32a20078`)
- **Scope:** CPU-only diagnostic ablations on cached `ds007216` features/checkpoints + public-safe inventories. **Zero** GPU/Slurm, **zero** downloads, **zero** edits to `paper/icme2027/main.tex` or historical `pilot/transfer/icme_r10..r16d` artifacts.
- **Standalone verification (`R18X_INDEPENDENT_VERIFICATION_RECEIPT.json`):** `sklearn` per-ROI Ridge parity `1.38e-14` (`64/64` ROIs, PASS); `δD_ROI` algebraic identity `2.17e-19` (`4/4` designs, PASS); Exp 3 leakage audit **`5,760` allocs, `0` violations** (PASS); public-safety scan **`0` hits** (PASS). Exp 1 Part 3 diff vs 500-draw `R12I-V` is `0.0116` (`WARN_DIFF`, expected from the disclosed 25-draw subset).

## Headline Findings (All Three Reviewer Critiques Answered)

### 1. Metric Sensitivity (`NMSE` vs. Temporal Pearson `r` vs. `R²`)
- **3-seed nested `ds007216` (`R18X_NESTED_METRIC_SENSITIVITY.csv`, `R18X_NESTED_SHIFT_R_CHECK.csv`, 120 rows):**
  - Preferred allocation disagreements: `NMSE vs. r = 41/120`, `NMSE vs. R² = 41/120`, `r vs. R² = 82/120`.
  - Restricted circular shifts (`k=9..111`) **collapse Pearson-`r` interaction $D^{(r)}$ by 98.9%** (`mean |D^(r)|`: `0.004668 → 0.000050`, `max = 0.000084`), directly contrasting with NMSE's `6/6` rise in $D$.
- **Useful synthetic regimes (`R18X_SYNTHETIC_PEARSON_R_CHECK.csv`, 25 exact `R12H` test draws, 18 pairs on `F1`):**
  - Under NMSE: `10/18` strict reversals (`6/6` original `R12I-V` subset).
  - Under Pearson `r`: **`4/18` strict reversals persist** (`1/6` original `R12I-V`: `F1_planted/moderate` `A` vs. `F100`, `N6` vs. `N3`, regret `0.85%–1.54%`). Switching to Pearson `r` eliminates the real-data shift artifact **but does not eliminate useful readout-induced allocation reversals**.

### 2. Per-ROI Regularization ($\alpha_r$) Control
- **Real `ds007216` (`R18X_PER_ROI_DS007216.csv`, `R18X_PER_ROI_DS007216_INTERACTION.csv`, all 4 designs):**
  - `F1 A_ROI` prefers **`N3` in `4/4` designs** (even on the historical seed); `0/48` cells beat zero or pass complete usefulness. *(Note: `zero_nmse_N3` prints `0.0` in `C1` rows due to an `if rep == "F1":` fill guard; `beats_zero_of_3` was evaluated against the valid target-only denominator.)*
  - Under restricted circular shifts (`k=9..111`), **`D_ROI` still rises in `4/4` designs**: historical `+0.00223 → +0.00340` (`δD=+0.00116`, `δF1=-0.00025`, `δC1=-0.00142`), `s42` `+0.00243 → +0.00480` (`δD=+0.00236`), `s1024` `-0.00170 → -0.00044` (`δD=+0.00126`), `s3407` `-0.00160 → -0.00082` (`δD=+0.00078`). `δC1_ROI < 0` in `4/4` and `δF1_ROI < 0` in `3/4`.
- **Synthetic useful regimes (`R18X_PER_ROI_SYNTHETIC.csv`, 25 disjoint `R12H` reference draws):**
  - **`orig`:** `13` useful reversals, **`7` involving `A_ROI`/`CV-1SE_ROI`** (`max_regret_ROI = 4.58%` for `F1_planted/strong` `A_ROI` vs. `C_df` and `A_ROI` vs. `F100`).
  - **`offset`:** `11` useful reversals (`7` involving ROI-$\alpha$, max `2.17%`).
  - **`pc`:** `33` useful reversals (`19` involving ROI-$\alpha$, max `2.45%`).

### 3. Leakage-Free Top-$k$ Predictable ROI Subset (`k = 7, 16`)
- **`R18X_TOPK_ROI_USEFULNESS.csv` (`768` cells, `5,760` allocs, `0` leakage violations):**
  - `beats_zero`: `183/768` (`top-7`: `111/384`, `top-16`: `72/384`; `C1`: `93/192`, `C2`: `49/192`, `F1`: `27/192`, `F2`: `14/192`).
  - **`complete_useful`: `0/768`** (every single `R²` remains negative: best `R²` is `-0.0018` in `C2`, `-0.0044` in `C1`, `-0.0075` in `F2`, `-0.0076` in `F1`). Whole-brain averaging is **not** what prevents complete usefulness on `ds007216`.

## Recommendation for Manuscript Promotion (Awaiting Researcher Approval)
- **Promote to `main.tex` (1 compact paragraph in Sec. 5 / Discussion):**
  1. `D^(r)` collapses by **98.9%** under restricted circular shifts (`0.004668 → 0.000050`), while synthetic useful reversals still persist under Pearson `r` (`4/18` pairs).
  2. Per-ROI $\alpha_r$ still exhibits `4/4` rising `D_ROI` under shift (`δC1_ROI < 0` in `4/4`), `0/48` useful real cells, and `7` useful synthetic reversals (max `4.58%` regret).
  3. Leakage-free top-7/top-16 ROIs yield `0/768` complete useful cells (`183/768` point-estimate beats-zero).
- **Promote to `supplement.tex` (new Section S7):** Full CSV tables for `R18X_CROSS_COHORT_AND_REP_SUMMARY.csv`, `R18X_NESTED_SHIFT_R_CHECK.csv`, `R18X_PER_ROI_DS007216_INTERACTION.csv`, `R18X_PER_ROI_SYNTHETIC.csv`, and `R18X_TOPK_ROI_USEFULNESS.csv`.

## Stop Condition
**Explicit STOP after ICME-R18X.** Do not edit `paper/icme2027/main.tex` until researcher approves which findings to promote.
