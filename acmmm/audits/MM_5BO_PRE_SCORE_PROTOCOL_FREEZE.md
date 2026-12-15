# MM-5B-O Pre-Score Protocol Freeze (`ds006040` Technical Pilot)

**Date:** 2026-12-15  
**Status:** FROZEN BEFORE MODEL SCORING  
**Dataset:** OpenNeuro `ds006040` v1.0.2 (`CC0`, `sub-001`, `sub-002`; 26 subjects preserved untouched)  
**Runs:** `GRAD` (`GRADON`) `run-1`, `run-2` and `IMGRAD` (`IMGRADON`) `run-1`, `run-2` (8 paired runs total)

---

## 1. Synchronization & Derivative Contracts
- **EEG (`desc-anc0qrsrm_eeg`):** `5000 Hz`, `64` channels (`63` EEG + `ECG` ch 32, `FCz` ref, `60 Hz` mains, `ANC = 0` FASTR GA + median-PAS QRS removal). Convert Volts -> µV (`* 1e6`) once, `0.3–75 Hz` zero-phase FIR + `60 Hz` notch + `resample_poly(1, 25)` (`5000 -> 200 Hz`), `/ 100.0` scaling for CBraMod.
- **fMRI (`space-MNI152NLin2009cAsym_desc-preproc_bold`):** fMRIPrep v23.0.1 `(56, 67, 56, 190)`, `3.5 mm` isotropic, `TR = 2.0 s`, `SliceTimingCorrected = True`, `StartTime = 0.965 s`. Exact `190` `TR` markers match `190` BOLD volumes on all 8 runs (`boundary = 0.0 s` only).
- **Spatial & Atlas Contract:** Resample `3.5 mm` `MNI152NLin2009cAsym` BOLD & brain mask via identity-affine linear/B-spline resampling onto pinned `MM_2F` `MNI152NLin2009cAsym 2 mm` (`A4`/`A5`) grid; extract **Tian-S3 (1..50) + Schaefer-400 (1..400)** with observed-support masking (zero-fill excluded); prepare `96x96x96` `float16` SwiFT inputs (`mm2g_swift.py`).

## 2. Candidate Construction & Endpoints
- **Frozen disjoint 20-frame (`40-s`) starts per run:** `starts = (5, 25, 45, 65, 85, 105, 125, 145, 165)` -> **`9` disjoint windows per run** (`18` `GRAD` + `18` `IMGRAD` = `36` windows/subject; excludes `non_steady_state_outlier00` at frame 0).
- **Aligned physical time per window `k`:** SwiFT 20 frames `[k, k+20)` (`40 s` centered at `TR[k] + 20.0 + 0.965 s`); CBraMod 30 s centered at `[TR[k] + 5.965, TR[k] + 35.965]` (`6000` samples at `200 Hz`).
- **Primary functional observability endpoint:** `GRAD` vs `IMGRAD` classification (`balanced_accuracy`, chance `0.50`), evaluated **leave-one-run-pair-out (within-subject, run-disjoint)** and **leave-one-subject-out (LOSO)**, compared against `Motion` (18-D from `trans_x/y/z`, `rot_x/y/z`), `ECG` (7-D), and `RunTiming` controls.
- **Cross-modal correspondence endpoints:**
  1. Pooled run-disjoint `loso_36` (`K = 36` gallery, chance `0.1160`) and `within_run_9` (`K = 9`, chance `0.3143`).
  2. Within-condition (`GRAD`-only `K = 18` and `IMGRAD`-only `K = 18`, chance `0.1942`) to measure correspondence beyond task identity (`N0` and `N1_tech y_only`).

## 3. Native Foundation-Token & Readout Contract
- Preserve native unpooled **CBraMod `[N, 19, 30, 200]`** (`enc` & `proj`, pretrained & random) and **SwiFT `[N, 288, 2, 2, 2, 20]`** (batch-one, pretrained & random, seed `20261215`) via `acmmm/qa/mm5a_token_contract.py`.
- Compare `global_avg`, `ordered_bins` (train-only PCA `d = 16`), `hrf_or_task_weighted`, and `hamming_control`.
