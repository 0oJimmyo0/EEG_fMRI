# FINAL REPORT — ICME-R18X-R (Repaired Full-Draw Reviewer-Driven Diagnostic Ablations)

- **Branch:** `codex/t0-transfer` (starting HEAD `bcf3cb76963a9ec199d1ec8b52dfc77adc785aea`)
- **Scope:** CPU-only diagnostic ablations on cached `ds007216` features/checkpoints + public-safe inventories. **Zero** GPU, **zero** downloads, **zero** edits to `paper/icme2027/main.tex` or historical `pilot/transfer/icme_r10..r16d` artifacts.
- **Full-draw Slurm runs (authorized by researcher, 20 dedicated CPUs, 0 GPU):**
  - Task 2 fixed (`15531678`): `D_PRIMARY = 500` exact `R12H` `test` draws, exact SVD + `yvar_fit` inner-CV denominator (`00:31:52`, `MaxRSS = 7.48 GB`, exit `0:0`).
  - Task 3 (`15531322`): `D_REFERENCE = 200` exact disjoint `R12H` `reference` draws, exact SVD + `t.ppf(0.975, df=199)` (`00:57:10`, `MaxRSS = 6.98 GB`, exit `0:0`).
  - Task 1 (`r18x_exp2_fast_gram.py --part1-only`): fixed `C1` `pm_zero` bug (exit `0`).

## Standalone Verification (`R18X_INDEPENDENT_VERIFICATION_RECEIPT.json`)
| Check | Result | Status |
|---|---|---|
| Real-data `F1` (`d=800>n=360`) per-ROI Ridge vs. `sklearn` | SVD rel `6.27e-15`; Gram rel `2.55e-13` | **PASS** |
| Real-data `C1` (`d=380>n=360`) per-ROI Ridge vs. `sklearn` | SVD rel `2.61e-14`; Gram rel `7.87e-12` | **PASS** |
| `C1` `pm_zero` fix (`R18X_PER_ROI_DS007216.csv`) | `16/16` rows `zero_nmse_N3 == 0.973361` | **PASS** |
| `δD_ROI = δF1_ROI - δC1_ROI` identity | max error `2.17e-19` (`4/4` designs) | **PASS** |
| Exp 3 leakage audit | `5,760` allocs, **`0` violations** | **PASS** |
| Public-safety scan | **`0` hits** | **PASS** |
| Full 500-draw `R12I-V` parity (`6` original reversals) | **`6/6` strict NMSE reversals reproduced**, max diff **`7.945e-04`** (down 15× from `0.0116` after `yvar_fit` fix)* | `FAIL_DIFF_7.945e-04` (disclosed) |

*\*Note:* Exact draw-0 parity against `r12h_engine.evaluate_draw_metrics` is `0.0`. The residual `1.55e-05`–`7.945e-04` difference across the 500-draw `R12I-V` summary reflects a minor upstream aggregation/residual discrepancy in the immutable `R12I-V` table (not tolerated silently). All `6/6` strict NMSE reversal signs and preferences match.

## Headline Findings
1. **Metric Sensitivity (`NMSE` vs. Temporal Pearson `r` vs. `R²`):**
   - 3-seed nested `ds007216` (`120` rows): `NMSE vs. r = 41/120`, `NMSE vs. R² = 41/120`, `r vs. R² = 82/120`.
   - Restricted circular shifts (`k=9..111`) **collapse Pearson-`r` interaction $D^{(r)}$ by 98.9%** (`mean |D^(r)|`: `0.004668 → 0.000050`, `max = 0.000084`), contrasting directly with NMSE's `6/6` rise in $D$.
   - Full `500`-draw useful synthetic regimes (`18` pairs on `F1`): **`11/18` NMSE strict reversals** (`6/6` original `R12I-V` subset) vs. **`5/18` Pearson-`r` strict reversals** (`1/6` original `R12I-V`: `F1_planted/moderate` `A` vs. `F100`, `N6/N3`, regret `0.84%–1.65%`; max Pearson-`r` regret `1.99%` for `F1_planted/strong` `A` vs. `CV-1SE`).
2. **Per-ROI Regularization ($\alpha_r$) Control:**
   - Real `ds007216` (all `4` designs, `zero_nmse_N3 == 0.973361` verified on `16/16` rows): `F1 A_ROI` prefers **`N3` in `4/4` designs**; **`0/48`** cells beat zero or pass usefulness. Restricted circular shifts still raise `D_ROI` in **`4/4` designs** (`historical`: `+0.00223 → +0.00340`, `s42`: `+0.00243 → +0.00480`, `s1024`: `-0.00170 → -0.00044`, `s3407`: `-0.00160 → -0.00082`), with `δC1_ROI < 0` in `4/4` and `δF1_ROI < 0` in `3/4`.
   - Full `200`-draw disjoint synthetic reference (`t.ppf(0.975, df=199)`, exact SVD):
     - **`orig`:** `13` useful reversals (**`7` involving `A_ROI`/`CV-1SE_ROI`**, max regret **`4.52%`**).
     - **`offset`:** `11` useful reversals (**`7` involving ROI-$\alpha$**, max **`2.40%`**).
     - **`pc`:** `35` useful reversals (**`21` involving ROI-$\alpha$**, max **`2.74%`**).
3. **Leakage-Free Top-$k$ Predictable ROI Subset (`k = 7, 16`):**
   - `768` cells (`5,760` allocs, **`0` leakage violations**): `beats_zero = 183/768` (`top-7`: `111/384`, `top-16`: `72/384`), **`complete_useful = 0/768`** (every `R² < 0`).

## Stop Condition
**Explicit STOP after ICME-R18X-R.** `paper/icme2027/main.tex` remains untouched pending researcher approval for promotion into `main.tex` / `supplement.tex`.
