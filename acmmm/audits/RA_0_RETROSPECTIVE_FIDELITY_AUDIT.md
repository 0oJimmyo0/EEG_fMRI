# RA-0: Retrospective Implementation Fidelity Audit

- **Date:** 2026-12-16
- **Branch / Reference HEAD:** `codex/acmmm-mm11` (`799db9b49ebb8932f9ebfc781eb3c2a9d79fcaaa`)
- **Scope:** Bounded CPU-only source inspection and synthetic defect qualification across `MM-3A` (`40a636b`), `MM-4A/B/C` (`03a5dae`..`e4387e1`), `MM-5B-O/5C` (`1a7e52e`..`e416469`), `EV-1S..Step 4B` (`9179f30` + ACCRE scripts), and `NC-0/0R` (`7133ec1`..`799db9b`). Zero new real-data scoring, downloads, or GPU allocation.

---

## 1. Prioritized Defect Ledger (Tasks B–C)

| ID | Classification | Severity | Historical Location | Intended vs Actual Implementation | Synthetic Qualification / Evidence |
|---|---|---|---|---|---|
| **D1** | **CONFIRMED DEFECT** | **CRITICAL** | `mm2f_roi.py:79`, `mm3a_readouts.py:64`, `prepare_mm5bo_cpu.py:88`, `prepare_mm5c_cpu.py:120`, `run_mm5c_eval.py:166-206` | Intended functional BOLD fluctuations; actually averaged **raw unnormalized, un-detrended fMRIPrep/FSL BOLD intensities** (`between-subject SD = 31.77` vs `within-run temporal SD = 0.63–1.34`). | Synthetic LOSO ROI prediction (`SD=31.77` offset vs `0.85` signal): `raw_unnorm R² = -0.0204` vs `demeaned_clean R² = +0.5509`. |
| **D2** | **CONFIRMED DEFECT** | **HIGH** | `mm3a_alignment.py:85-107`, `mm4a_diagnostics.py:101-122`, `run_mm5c_eval.py:120` | Intended Reduced-Rank Regression (`RRR-4`); actually truncated SVD of **coefficient matrix** `B_ridge` (`_truncate_rank(B_ridge, 4)`) rather than projecting $\hat{Y} = X B_{\text{ridge}}$ onto top-4 right singular vectors (`B_ridge @ V_4 @ V_4^T`). | Synthetic anisotropic rank-4 test: `hist_MRR = 0.3580` vs `true_RRR_MRR = 0.4782` (`+0.1202` MRR loss). |
| **D3** | **CONFIRMED DEFECT** | **CRITICAL** | `nc0_complementarity.py` (`7133ec1`, repaired in `c3f97f6`/`799db9b`) | Historical `NC-0` `<150 ms` RT heuristic + `n_train=1` inner-CV tie (`sub-007` `M2 MSE = 434.06 -> 62.02`). | `r = -0.333..+0.226` vs official `[560, 320]` VTC. **Already repaired and re-evaluated in `NC-0R` (`799db9b`).** |
| **D4** | **DESIGN LIMITATION** | **MODERATE** | `mm5a_token_contract.py:44-48,65-67`, `run_mm5c_eval.py:254,265` | Applied canonical HRF weighting to **fMRI SwiFT tokens** (already hemodynamically delayed) and a linear ramp to **EEG CBraMod tokens**, instead of HRF-delaying EEG to match fMRI. | Verified by source inspection; not a coding crash, but scientifically inverted temporal alignment. |
| **D5** | **DESIGN LIMITATION** | **MODERATE** | `mm3a_alignment.py:74-79` | Fixed `alpha = 1.0` across `d = 25..3,200` and `N_fit = 8..252` (`C4` calibration curves). | Synthetic test (`d=25..1152`, `N=36..252`): `alpha=1.0` vs `alpha=d` shifted MRR by `+0.01..+0.11` (modest under cosine normalization). |
| **D6** | **DESIGN LIMITATION** | **LOW–MOD** | `run_mm5c_eval.py:141-143,216` | Applied `PCA-16` only to `bins16` (`600`/`1152`-D -> `16`-D) while leaving `global` (`200`/`288`-D) uncompressed. | Synthetic test showed `PCA-16` can either denoise (`0.6494` vs `0.3477`) or drop low-variance temporal subspaces; creates capacity asymmetry. |
| **D7** | **INSUFFICIENT VERIFICATION** | **MODERATE** | `mm5c_independent_verify.py` (`16` checks) | Replayed `C1` (5 reps) and `6` `C2/C3/C4` cells, but **did not replay** `c2_roi_pred`, `bins16`, `hrf`, `hamming`, or `rrr4`; shared `alpha=1.0` assumptions. | Verified by source inspection. |
| **D8** | **PASS** | **NONE** | `ev1s_core.py`, `ev2_core.py`, `step4_core.py`, `step4b_core.py`, `nc0r_runner.py` | Synthetic EV-1S..Step 4B and `NC-0R` implementations match frozen protocols, with full independent replay (`max_diff = 2.005e-15` in `NC-0R`). | Verified by source inspection & `133` passing tests. |

---

## 2. Retrospective Decision-Impact Matrix (Task D)

| Direction & Historical Decision | Key Defect(s) | Plausible Bias / False-Negative Risk | Historical Decision Supported? | Recommendation | Minimal Corrective Experiment (if reopened) |
|---|---|---|---|---|---|
| **MM-3A** (`NATVIEW`, `PARTIAL / STOP`, `40a636b`) | D1 (raw ROI), D2 (`_truncate_rank`), D5 (`alpha=1`) | **Moderate** on LOSO ROI, but `K=13`/`K=8` & unresolved `C0/C5` scanner timing are fatal cohort limits. | **YES** (cohort inadequacy stands). | **KEEP NO-GO** | None (`2` reserved NATVIEW subjects remain sealed). |
| **MM-4A/B/C** (`ds002725`, `Decision T`, `03a5dae`..`e4387e1`) | D1 (raw ROI), D2 (`_truncate_rank`), D5 (`alpha=1`) | **Moderate** on ROI, but `MM-4C` motor-cursor/timing shortcuts & `N=3` passive listening remain limiting. | **YES** (superseded by active-task `ds006040`). | **KEEP NO-GO** | None (`18` `ds002725` subjects remain untouched). |
| **MM-5B-O / MM-5C** (`ds006040` `N=8`, `NO-GO`, `D-071`, `e416469`) | **D1 (raw BOLD `SD=31.77` vs `0.85`)**, **D2 (broken RRR-4)**, **D4 (fMRI HRF instead of EEG HRF)**, D5, D6, D7 | **HIGH FALSE-NEGATIVE RISK** on `C2` continuous ROI prediction (`delta_r=-0.0512`), `ROI_common` retrieval, and `SwiFT`/`CBraMod` HRF temporal alignment. | **PARTIALLY CHALLENGED** (D1 directly invalidates `C2` continuous ROI prediction & `ROI_common` LOSO retrieval). | **REOPEN FOR CONTROLLED VERIFICATION** | CPU-only re-evaluation on **existing `N=8` `ds006040` caches** (`nc0r_roi_psc_detrended_v1_private.npz` + `mm5c_gpu_native_tokens_private.npz`) testing: (1) `%SC`+DCT+motion ROI in `C2` & `ROI_common` retrieval, (2) true RRR (`B_ridge @ V_r @ V_r^T`), (3) EEG-side HRF weighting (`0` new downloads, `0` GPUh). |
| **EV-1S..Step 4B** (`NO-GO`, `D-072`, `9179f30`) | None (D8: **PASS**) | None (genuine statistical failure of bilateral shared-Z adjustment & 6-group AR(1) resampler). | **YES** | **KEEP NO-GO** | None (`Step 5` / `RAVDESS` stays `NOT RUN`). |
| **NC-0 / NC-0R** (`NEGATIVE`, `D-074`/`D-076`, `799db9b`) | D3 repaired in `NC-0R` (D8: **PASS**) | Low (`NC-0R` already corrected RT parsing, causal history, `%SC`+DCT+motion ROI, inner CV, and 12 baselines). | **YES** | **KEEP NO-GO** | None unless `N` is expanded beyond `8` subjects in a separate future stage. |
