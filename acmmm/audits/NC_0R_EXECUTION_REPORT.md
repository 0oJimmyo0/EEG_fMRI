# NC-0R Execution Report: Corrected NeuroComplement Feasibility Evaluation

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Protocol Freeze:** [NC0R_PRE_SCORE_PROTOCOL_FREEZE.md](NC0R_PRE_SCORE_PROTOCOL_FREEZE.md)
- **Implementation:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/nc0r_preprocessing.py`, `acmmm/qa/nc0r_runner.py`
- **Tests:** `acmmm/tests/test_nc0_complementarity.py` (`133` total tests in `acmmm/tests` passing before scoring)
- **Status:** **EXECUTED & VERIFIED — NEGATIVE** (insufficient evidence of EEG+fMRI behavioral complementarity under `N=7`/`N=8` LOSO; Task D NOT executed per protocol).

## 1. Pre-Score Verification & Cache Provenance

- **Behavioral Cache (`nc0r_beh_targets_v2_private.npz`, `51 KB`):** Built from `16` `GRADON` runs using source-faithful `CPT_withinSubject1_v2.m` RT assignment (`comment_320` primary, `literal_1120` sensitivity, `FWHM=9` smoothed sensitivity) and strictly causal 8-D behavioral history (`S245 < t0`). `sub-008 run-2` (`449` `S245` triggers) flagged `s245_interp_flag=1` at index `200`.
- **Offline ROI Cache (`nc0r_roi_psc_detrended_v1_private.npz`, `445 KB`):** Extracted `445`-ROI timeseries from `desc-preproc_bold.nii.gz`, verified raw window parity against `mm5c_cpu_features_private.npz` (`raw_parity_max_diff = 1.160e-04` across all `8` subjects), then applied per-run `% signal change` and `[intercept, 6 DCT cosines (0.008 Hz), 6-DOF motion]` OLS regression before `[k, k+20)` windowing. Explicitly offline contemporaneous estimation.
- **Pre-Score Gate:** `133` tests in `acmmm/tests` passed (`49.859s`) before real-data scoring.

## 2. Primary Analysis (`vtc_c320`, `primary_7`, LOSO, `111` Windows)

| Model | Semantic Blocks | Macro MSE | Macro `R²` | Macro `r` | Per-Subject MSE (`001, 002, 004, 005, 007, 008, 009`) |
|---|---|---:|---:|---:|---|
| `B0` | Constant | `0.02226` | `+0.0000` | `nan` | `0.01690, 0.02066, 0.03589, 0.01571, 0.01606, 0.01847, 0.03212` |
| `B1_beh` | `beh` (`8`-D) | `0.02515` | `-0.1301` | `+0.1376` | `0.01638, 0.02057, 0.03313, 0.04519, 0.01456, 0.01738, 0.02887` |
| `B2_nuis` | `beh+nuis` (`33`-D) | `0.02419` | `-0.0869` | `+0.2026` | `0.01721, 0.01998, 0.03255, 0.04457, 0.00930, 0.01693, 0.02881` |
| `N1_eeg` | `eeg` (`285`-D) | `0.02166` | `+0.0270` | `-0.0047` | `0.01674, 0.02060, 0.03484, 0.01602, 0.01430, 0.01857, 0.03055` |
| `N2_fmri` | `fmri` (`445`-D) | `0.02284` | `-0.0263` | `+0.0227` | `0.01650, 0.02020, 0.03620, 0.01663, 0.02011, 0.01788, 0.03238` |
| `N3_fusion` | `eeg+fmri` (`730`-D) | `0.02204` | `+0.0098` | `+0.0263` | `0.01632, 0.02012, 0.03519, 0.01706, 0.01746, 0.01741, 0.03073` |
| `C1_beh_eeg` | `beh+eeg` | `0.02502` | `-0.1242` | `+0.0937` | `0.01625, 0.02053, 0.03291, 0.04550, 0.01356, 0.01816, 0.02826` |
| `C2_beh_fmri` | `beh+fmri` | `0.02340` | `-0.0512` | `+0.1168` | `0.01594, 0.02004, 0.03371, 0.02856, 0.01981, 0.01682, 0.02890` |
| `C3_beh_fusion` | `beh+eeg+fmri` | `0.02308` | `-0.0369` | `+0.0939` | `0.01580, 0.01998, 0.03345, 0.02836, 0.01809, 0.01764, 0.02823` |
| `F1_nuis_eeg` | `beh+nuis+eeg` | `0.02028` | `+0.0889` | `+0.2080` | `0.01733, 0.02012, 0.03087, 0.01623, 0.00944, 0.01719, 0.03076` |
| `F2_nuis_fmri` | `beh+nuis+fmri` | `0.02497` | `-0.1216` | `+0.1260` | `0.01673, 0.01943, 0.03307, 0.04548, 0.01483, 0.01638, 0.02884` |
| `F3_nuis_fusion` | `beh+nuis+eeg+fmri` | `0.02099` | `+0.0569` | `+0.1340` | `0.01682, 0.01957, 0.03136, 0.01612, 0.01452, 0.01666, 0.03190` |

- **Paired Differences (LOSO):**
  - `N3_fusion - N1_eeg`: mean `+0.00038`, SD `0.00141`, SE `0.00053`, wins `3/7` (worse than `N1_eeg`).
  - `F3_nuis_fusion - F1_nuis_eeg`: mean `+0.00071`, SD `0.00202`, SE `0.00077`, wins `4/7` (worse than `F1_nuis_eeg`).
- **Scientific Decision Gate:**
  - Criterion 1 (`N3_fusion` vs `N1_eeg`): `r2_gain = -0.01716`, `wins = 3/7` -> **FAIL**.
  - Criterion 2 (`F3_nuis_fusion` vs `F1_nuis_eeg`): `r2_gain = -0.03204`, `wins = 4/7` -> **FAIL**.
  - **Outcome: `NEGATIVE`**.
- **Independent Replay:** Primal `(X^T X + diag(lam))^{-1} X^T y` replay of all `12` models matched dual predictions to `max_abs_diff = 2.005e-15`.

## 3. Sensitivity & Within-Subject Results

- **`vtc_c320__sensitivity_8` (LOSO, `127` windows):** `B0=0.02333`, `B1_beh=0.02216 (+0.050)`, `N1_eeg=0.02284 (+0.021)`, `N2_fmri=0.02343 (-0.005)`, `N3_fusion=0.02291 (+0.018)`, `F1_nuis_eeg=0.02244 (+0.038)`, `F3_nuis_fusion=0.02242 (+0.039)` (`+0.001` R² over `F1_nuis_eeg`, insufficient).
- **`vtc_c320_fwhm9__primary_7` (LOSO):** `B0=0.02095`, `N1_eeg=0.02017 (+0.037)`, `N2_fmri=0.02134 (-0.019)`, `N3_fusion=0.02061 (+0.016)`, `F1_nuis_eeg=0.01902 (+0.092)`, `F3_nuis_fusion=0.01968 (+0.061)`.
- **`vtc_c1120__primary_7` (LOSO):** `B0=0.02236`, `B2_nuis=0.02014 (+0.099)`, `N1_eeg=0.02308 (-0.032)`, `N2_fmri=0.02236 (-0.000)`, `N3_fusion=0.02305 (-0.031)`, `F1_nuis_eeg=0.02029 (+0.093)`, `F3_nuis_fusion=0.02034 (+0.090)`.
- **Within-Subject Run-Disjoint (`vtc_c320__primary_7`, `6` eligible subjects; `sub-007` excluded for `run0=2, run1=4 < 5`):** `B0=0.02387` outperformed all neural and nuisance models (`B1_beh=0.02433`, `N2_fmri=0.02516`, `N1_eeg=0.03801`, `N3_fusion=0.05905`, `F3_nuis_fusion=0.06557`), with no `M2` numerical explosion.

## 4. Scientific Interpretation & Resource Usage

- Fixing the behavioral target (`comment_320`) and ROI preprocessing (`%SC` + DCT/motion regression) revealed modest unimodal EEG signal (`N1_eeg` `R²=+0.0270`, `F1_nuis_eeg` `R²=+0.0889` on `primary_7` LOSO), whereas `445`-ROI fMRI (`N2_fmri` `R²=-0.0263`, `F2_nuis_fmri` `R²=-0.1216`) did not generalize across subjects and degraded EEG-only prediction when fused.
- Because `N=7` (`111` windows) provides limited statistical power, this outcome reflects **insufficient evidence of EEG+fMRI complementarity** on this cohort/protocol rather than a universal impossibility proof.
- **Resources:** `0` B new transfer, `0` GPUh, `618 KB` new derived caches (`nc0r_beh_targets_v2_private.npz` `51 KB`, `nc0r_roi_psc_detrended_v1_private.npz` `445 KB`, `nc0r_results_private.json` `122 KB`), `~13.5` min single-core CPU (`9m46s` prep + `3m39s` eval).
