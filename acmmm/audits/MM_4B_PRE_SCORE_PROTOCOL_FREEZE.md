# MM-4B Pre-Score Protocol Freeze

**Date:** 2026-12-15  
**Status:** FROZEN BEFORE DIAGNOSTIC EXECUTION (EXPLORATORY ROOT-CAUSE STAGE)  
**Scope:** Zero-download, CPU-only diagnostics on already cached `ds002725` v1.0.0 development features (`sub-01`, `sub-02`, `sub-04`, `K = 44` windows/subject; 18 remaining `ds002725` participants, reserved NATVIEW, and locked NeuroBOLT unopened).

---

## 1. Preserved MM-4A Baseline & Timing Disclosure
- Historical `dummy_offset` (`sub-01: 0`, `sub-02: 4`, `sub-04: 4`), `starts = (20, 40, ..., 880)` (`K = 44`), and `lag0` / `lag4s` definitions are preserved unchanged.
- Explicit caveat: a T1-saturation transient alone does not conclusively prove first-TTL alignment against the dataset paper; MM-4B keeps synchronization fixed and evaluates downstream modeling/readout causes.

## 2. Task B — Nuisance Decomposition & Incremental Prediction
- **Nuisance sets** (all derived on the `K = 44` windows):
  - `N0`: No residualization.
  - `N1` (Technical & physiological, `25-D`): `Motion` (`18-D`) + `ECG` (`7-D`).
  - `N2` (Stimulus & behavioral, `15-D`): `TrialTiming` (`3-D`) + `FEELTRACE` (`12-D`).
  - `N3` (`AllNuisance`, `40-D`): `N1 + N2`.
- **Cross-validated residualization modes** (fit strictly on training fold before feature standardizing/PCA):
  - `y_only`: regress nuisance out of `Y` only (MM-4A style).
  - *Protocol amendment (2026-12-15, pre-report sanity audit):* `xy_both` (regressing nuisance out of both `X` and `Y` on the evaluation fold) was tested against a pure-independent-noise + real-`N3` sanity check and rejected because subtracting `- Z_ev @ coef_x` and `- Z_ev @ coef_y` injects a shared `Z_ev`-indexed deterministic term (`0.6558` LOSO / `0.9558` within-subject MRR on pure Gaussian noise). All reported Tasks B–E nuisance-controlled retrieval comparisons therefore use **`y_only`**, which keeps pure-noise MRR at chance (`0.1139` LOSO / `0.1635` within-subject).
- **Incremental ROI prediction (`ROI-450`):** Compare `Nuisance-only` vs `EEG-only` (`Conv_bp_cov` `285-D`) vs `Nuisance + EEG` using fixed ridge `alpha = 100.0` (capacity-controlled high-dim regression) and `alpha = 1.0` (MM-4A parity). Report held-out `mean_roi_r`, `mean_roi_r2`, and incremental `delta_r` / `delta_r2`.

## 3. Task C — Within-Participant Blocked CV vs LOSO
- **Within-participant contiguous 2-block CV with 2-window (`80-s`) purging:**
  - Fold A: Train `0..19` (`20` windows), purge `20..21`, Eval `22..43` (`K_eval = 22`).
  - Fold B: Eval `0..21` (`K_eval = 22`), purge `22..23`, Train `24..43` (`20` windows).
  - Exact uniform gallery chance MRR: `H_22 / 22 = 0.1678`; `21` nonzero cyclic shifts per eval block.
- **Matched-budget & natural-budget LOSO on the exact same `K_eval = 22` half-galleries:**
  - `LOSO_matched_N20`: `10` evenly spaced windows from each of the 2 other subjects (`N_train = 20`), evaluated on each `K_eval = 22` half-gallery.
  - `LOSO_natural_N88`: all `88` windows from the 2 other subjects, evaluated on the exact same `K_eval = 22` half-galleries.
- Fixed alignment: `Ridge (alpha=1.0)` and `RRR-4 (alpha=1.0)` under `N0`, `N3 (y_only)`, and `N3 (xy_both)`.

## 4. Task D — Temporal Readout Diagnostic (Available Caches Only)
- **Unavailable native tokens:** `mm4a_gpu_frozen_features_private.npz` contains only globally pooled `(44, 200)` CBraMod and `(44, 288)` SwiFT vectors; unpooled `(44, 19, 30, 200)` CBraMod and `(44, 288, 2, 2, 2, 20)` SwiFT token arrays are absent and not regenerated (CPU-only stage).
- **Available ROI-450 (`(450, 930)`) 20-frame (`40-s`) readouts** (vs `Conv_bp_cov` `285-D`, `lag0`, `N0` & `N3_xy`):
  1. `roi_global_mean` (`450-D`): historical 20-frame mean.
  2. `roi_4bins_pca` (`4 x 5`-frame = `1800-D` -> train-only PCA to `32-D` or `min(450, n_train-1)`).
  3. `roi_hrf_weighted` (`450-D`): fixed canonical double-gamma HRF weights over `0..38 s` (sum = 1).
  4. `roi_hamming_control` (`450-D`): symmetric Hamming-windowed 20-frame smoothing control (sum = 1).
- **Available EEG (`cbramod_centered_scaled` `(44, 19, 30, 200)` * `100.0` µV) readouts** (vs `roi_global_mean`, `N0` & `N3_xy`):
  1. `eeg_30s_bp` (`95-D`): global 30-s Welch log band power.
  2. `eeg_3x10s_bp_pca` (`3 x 10-s` = `285-D` -> train-only PCA to `min(95, n_train-1)` or `32-D`).
  3. `eeg_10s_center_vs_roi_10s_lag4s`: center 10-s EEG band power (`95-D`) vs `+4 s` lagged 10-s ROI mean (`450-D`).

## 5. Task E — Low-Sample Estimation Diagnostic
- Train-only PCA dimensions **`d in (8, 16, 32)`** plus **`uncompressed`** reference (`Ridge alpha=1.0`, `RRR-4`, `CCA-4`) on:
  - `Conv_bp_cov -> ROI-450` (`lag0` & `lag4s`, `N0` & `N3_xy`)
  - `CB_pretrained_enc_centered -> SwiFT_pretrained` (`lag0`, `N0`)
- Evaluated across LOSO (`N_train=88, K=44`) and within-subject blocked CV (`N_train=20, K=22`, capped at `min(d, 19)` for `N_train=20`).
- Fixed seed: `20261215`.
