# MM-4A Pre-Score Protocol Freeze

**Date:** 2026-12-15  
**Status:** FROZEN BEFORE DIAGNOSTICS A–C EXECUTION  
**Dataset:** OpenNeuro `ds002725` v1.0.0 (`sub-01`, `sub-02`, `sub-04` `classicalMusic` runs; 18 subjects preserved untouched)  

---

## 1. Synchronization & Steady-State Contract (Gate 1)
- Direct scanner trigger: `trial_type == "10"` (`TTL`, `n = 930`, exact `2.000 s` TR spacing; `trial_type == "47"` `TTL-relay` excluded).
- Physical steady-state reconciliation:
  - `sub-01`: `930` stored BOLD volumes, `dummy_offset = 0` (`vol[j] <-> ttl10[j]`).
  - `sub-02`: `934` stored BOLD volumes with verified 4-volume initial T1-saturation transient (`vols 0..3`), `dummy_offset = 4` (`vol[4 + j] <-> ttl10[j]`).
  - `sub-04`: `934` stored BOLD volumes with verified 4-volume initial T1-saturation transient (`vols 0..3`), `dummy_offset = 4` (`vol[4 + j] <-> ttl10[j]`).

## 2. EEG Preprocessing Contract (Gate 2)
- Canonical 19-channel 10-20 ordering (`FP1..PZ`, `T7/T8/P7/P8 -> T3/T4/T5/T6`) extracted strictly over the scanner-triggered interval `[ttl10[0], ttl10[-1] + 2.0 s]` (`1,860 s`).
- Units: Volts -> µV (`* 1e6`), zero-phase FIR bandpass `0.3–75 Hz` + `50 Hz` notch (matching CBraMod TUEG bandpass + UK mains), polyphase anti-aliased resampling `1000 Hz -> 200 Hz` (`up=1, down=5`).
- Conventional EEG features (`40 s`, `[19, 8000]` µV): Welch log band power (`95-D`), `0.9/0.1` trace-shrinkage log-Euclidean covariance (`190-D`), and combined (`285-D`).
- CBraMod input scaling: `patches_uv / 100.0` per official `pretrain_trainer.py` and downstream dataset loaders (`[19, 30, 200]` float32).

## 3. fMRI Spatial & Atlas Contract (Gates 3–4)
- Preprocessing (`fsl/6.0.7.20`): drop verified pre-TTL dummy scans (`fslroi`), 6-DOF `mcflirt` (`-spline_final`, saving `bold_mc.par` & RMS motion), `bet`, `epi_reg` BBR, `flirt` + `fnirt` (`T1_2_MNI152_2mm`), single-step 4-way parallel `applywarp --interp=spline`, plus pinned `A3` transform to `MNI152NLin2009cAsym 2 mm` (`A4`/`A5`).
- Historical 450-ROI resolution: ACM MM uses exclusively **Tian-S3 (1..50) + Schaefer-400 (1..400)** from `MM_2F_spatial_assets.json` (not DiFuMo-450). Observed-support masking without zero-filling; require non-empty finite non-constant ROIs.
- SwiFT input (`mm2g_swift.py`): whole-recording nonzero brain z-normalization inside `A5`, background fill at normalized brain minimum, coverage-preserving `96x96x96` crop/pad (`float16`), batch-one frozen inference (`output [1,288,2,2,2,20]` pooled to `288-D`).

## 4. Candidate Gallery & Evaluation Freeze (Gate 5)
- **Frozen candidate starts (steady-state BOLD index):** `starts = (20, 40, 60, ..., 880)` -> **`K = 44` disjoint 40-s interior windows per participant** (spanning `40–1800 s` of the `1860 s` scan, leaving `40 s` leading and `60 s` trailing margin inside the AAS-cleaned interval).
- **Primary alignment & retrieval protocol:** Leave-one-subject-out (2 training subjects = `88` pairs, 1 evaluation subject = `44` pairs). Training-only standardizers (`fit_standardizer`), frozen `Ridge (alpha=1.0)`, `RRR (rank=4)`, and `CCA-4` (`mm3a_alignment.py`), evaluated via **participant-macro bidirectional same-run MRR** (exact uniform chance `H_44 / 44 = 0.0994`) + **linear CKA** (`mm3a_evaluation.py`).
- **Null & nuisance controls:** All `43` nonzero cyclic shifts + `21` even-block (`80-s`) shifts; matched `ECG` (7-D), `mcflirt` motion (18-D), `FEELTRACE` (12-D), and trial-timing controls; synthetic planted correspondence.
- **Diagnostic C (CBraMod extraction point):** Compare (A) encoder embeddings (`proj_out = nn.Identity()`) vs (B) pretraining reconstruction projection (`proj_out`) extracted from the same forward pass on identical `uV / 100.0` inputs, plus matched random-backbone controls (seed `20261215`).
- **Prespecified physiological lag diagnostic (Diagnostic A / conditional):** Compare simultaneous BOLD `[k, k+20)` (`0 s`) vs prespecified `+4 s` lagged BOLD `[k+2, k+22)` (`+2 TR`) on the exact same `K = 44` gallery.
