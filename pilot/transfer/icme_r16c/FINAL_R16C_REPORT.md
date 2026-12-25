# ICME-R16C Final Report — Temporal-Specificity Audit (Gate B)

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` | **Parent Gate A Commit:** `a8253024c7ba56efe4f0abfe57248ec6c9391124`  
**Gate B Verdict:** **`PASS`** (methodological and numerical verification PASS; readout-dependent allocation reversal persists and **strengthens** under complete removal of EEG–fMRI temporal covariance).

## 1. Numerical & Methodological Verification (`R16C_TEMPORAL_SUMMARY.json`)

- **Support contiguity:** All 13/13 evaluation participants have a single contiguous 120-frame run (`0` gaps), so participant-global and segment-conditional uniform circular-shift expectations are **identical** on `ds007216 B360`.
- **No penalty reselection:** Uses exact saved `alpha_records` from `participant_metrics_r15b.npz` (Gate A verified).
- **Exact identities (all ≤ `5.8e-15`):**
  - Synthetic FFT vs direct `np.roll`: `8.88e-16`
  - Real-data FFT vs direct `np.roll`: `2.22e-15`
  - `k=0` identity vs R15B NMSE: `5.77e-15`
  - Analytical uniform expectation vs FFT mean: `1.78e-15`
  - Energy/intercept preservation `(E_shift[NMSE] - NMSE_orig) == -temp_align`: `2.14e-15`
- **Historical exploratory arithmetic check (exact match):**
  - `31/36` G differences preserve direction
  - `23/36` absolute differences increase
  - `6/6` Adaptive (`A`) vs matched-df (`C_rho0.01`) magnitudes increase

## 2. Primary `F1` Decisions & Interaction `D` Across Temporal Conditions

| Condition | `F1 A` Pref (`G`) | `F1 C_rho0.01` Pref (`G`) | `F1 CV_1SE` Pref (`G`) | `D(F1 vs C1, A vs C)` (95% CI, `p_t`) |
|---|---|---|---|---|
| Original (`k=0`) | `N9` (`+0.002185`) | `N3` (`-0.002146`) | `N6` (`-0.001718`) | **`+0.008403`** (`[+0.005530, +0.011275]`, `3.54e-5`) |
| Full circular expectation (`k=0..119`) | `N9` (`+0.003196`) | `N3` (`-0.001900`) | `N6` (`-0.001718`) | **`+0.009971`** (`[+0.006990, +0.012952]`, `9.63e-6`) |
| Restricted nontrivial (`k=9..111`, `±16 s` excluded) | `N9` (`+0.003282`) | `N3` (`-0.001856`) | `N6` (`-0.001718`) | **`+0.010049`** (`[+0.007000, +0.013097]`, `1.11e-5`) |

Temporal Pearson `r` collapses from `+0.011–0.019` at `k=0` to `~0.000` (`|r| < 1e-18` full circular; `0.0003–0.0012` nontrivial), confirming temporal alignment is destroyed while **prediction energy, intercept terms, readout disagreement, and `D` all persist or increase**.

## 3. Joint Randomized Nontrivial Shifts (`10,000` draws × 3 master seeds)

| Master Seed | `P(A=N9)` | `P(C=N3)` | `P(CV_1SE=N6)` | `P(A!=C)` | `P(A=N9 & C=N3 & CV_1SE=N6)` | `P(D>0)` | `P(A-C G>0)` |
|---|---|---|---|---|---|---|---|
| `42` | `0.9685` | `0.5785` | `1.0000` | `0.9685` | `0.5785` | `1.0000` | `1.0000` |
| `1024` | `0.9702` | `0.5871` | `1.0000` | `0.9702` | `0.5871` | `1.0000` | `1.0000` |
| `3407` | `0.9673` | `0.5926` | `1.0000` | `0.9673` | `0.5926` | `1.0000` | `1.0000` |

Note: Randomized shifts across the 13 participants represent conditional Monte Carlo variation over fixed predictions, **not** independent population replications. Cross-seed convergence is tight (`±0.007`).

## 4. Scientific Interpretation & External Context

These results demonstrate on `ds007216 B360` that the readout-dependent allocation reversal (`A=N9`, `C=N3`, `CV_1SE=N6`) and `D` are **not** driven by genuine EEG–fMRI temporal covariance; they arise from preserved non-temporal prediction-energy and participant-offset terms. This is directly consistent with immutable external evidence on `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d` (`R13B/R13C/R14B–R14B3-V`). Evaluation-only circular shifts preserve energy by construction and do **not** establish causal neurological alignment or equivalence.
