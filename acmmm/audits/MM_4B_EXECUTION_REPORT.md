# MM-4B Execution Report — Nuisance, Temporal Readout and Participant-Generalization Diagnostics

**Date:** 2026-12-15 (America/Chicago)  
**Worktree & Branch:** `.work/acmmm-mm11`, branch `codex/acmmm-mm11`  
**Status:** EXECUTED (Zero-download, CPU-only; exploratory diagnostics complete and independently verified; progression to NeuroPlatonic training NOT triggered)

---

## A. Recovered Repository and Scope State
- Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11` (starting HEAD `03a5dae9a80a09fd66e94dc024d4a206e8a0543d`).
- Fresh zero-download scope receipt recorded (`mm4b_scope_receipt_private.json`): `0` transferred bytes, `0` new checkpoints, `0.0` A6000 GPU-hours, `<= 2 GB` additional working storage, `<= 8` CPU-core-hours, no raw-data access, no 18 untouched `ds002725` / reserved NATVIEW / locked NeuroBOLT access, no ICME/ICML changes.
- Prescore protocol frozen in [MM_4B_PRE_SCORE_PROTOCOL_FREEZE.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_4B_PRE_SCORE_PROTOCOL_FREEZE.md).
- Skills manually applied: `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md` (automatic activation not claimed).

## B. MM-4A Nuisance-Adjustment & Timing Audit (Task A)
- Verified MM-4A `AllNuisance` (`40-D`: `Motion 18-D` + `ECG 7-D` + `TrialTiming 3-D` + `FEELTRACE 12-D`) was fit strictly on training folds (`residualize_train_fit`, `alpha = 1.0`) on `Y` (`ROI-450`) only (`y_only`), prior to standardizing, with zero evaluation leakage.
- Clarified `macro_cka_minus_shift_mean`: because `Motion -> ROI-450` (`+0.2751 / +0.2788`) exceeds `EEG -> ROI-450` (`+0.1976 / +0.1968`), cyclic-shift CKA excess reflects shared low-frequency/nuisance structure rather than neural specificity.
- **Timing caveat disclosed (preserved unchanged):** Per the dataset paper, first recorded TTL corresponds to the first functional image, whereas `sub-02` and `sub-04` store `934` volumes vs `930` `TTL10` triggers; a T1-saturation RMS transient alone does not conclusively prove first-TTL mapping, though pre-TTL10 `-6.0 s` EEG gradient onset corroborates `dummy_offset = 4`.
- **Critical `$systematic-debugging` finding on `xy_both` residualization:** Symmetric residualization of both `X` and `Y` (`xy_both`) on the evaluation fold using `- Z_ev @ coef_x` and `- Z_ev @ coef_y` was tested on **pure independent Gaussian noise + real `N3`** and produced **`0.6558` (LOSO `K=44`)** and **`0.9558` (`within_22`)** MRR by injecting a shared `Z_ev`-indexed deterministic term into both modalities. By contrast, `y_only` stayed at chance (`0.1139` LOSO / `0.1635` `within_22`). `xy_both` was therefore rejected and replaced by `y_only` in all reported Tasks B–E comparisons.

## C. Fold-Specific Nuisance Decomposition (Task B, `K=44`, chance `0.0994`)
- `N0` (no residualization): `Conv_bp_cov -> ROI-450` `0.1090 / 0.1137` (`ridge / rrr4` at `lag0`), `0.1042 / 0.1102` (`lag4s`).
- `N1_tech_phys` (`Motion + ECG`, `25-D`, `y_only`): `0.1066 / 0.1044` (`lag0`), `0.1033 / 0.1090` (`lag4s`).
- `N2_stim_behav` (`TrialTiming + FEELTRACE`, `15-D`, `y_only`): **`0.0952 / 0.1002`** (`lag0`), **`0.0914 / 0.0934`** (`lag4s`).
- `N3_all` (`40-D`, `y_only`): **`0.0985 / 0.0991`** (`lag0`), **`0.0978 / 0.1003`** (`lag4s`).
- **Interpretation:** Technical/physiological controls (`N1`) leave weak above-chance correspondence intact (`0.1066`), whereas conditioning on stimulus timing and continuous affect (`N2`) drops retrieval to chance (`0.0914–0.1002`).

## D. Incremental EEG Prediction Beyond Nuisance References (Task B, `alpha = 100.0`)
- **LOSO (`lag0`):**
  - `N1_tech_phys`: `nuis_only mean_r = +0.0823`, `eeg_only = +0.0724`, `nuis+eeg = +0.1133` (**`delta_r = +0.0310`**).
  - `N2_stim_behav`: `nuis_only = +0.1555`, `nuis+eeg = +0.0967` (**`delta_r = -0.0587`**).
  - `N3_all`: `nuis_only = +0.1461`, `nuis+eeg = +0.1347` (**`delta_r = -0.0115`**).
- **Within-subject blocked CV (`lag0`):**
  - `N1_tech_phys`: `nuis_only = +0.1778`, `eeg_only = +0.0333`, `nuis+eeg = +0.0912` (`delta_r = -0.0866`).
  - `N3_all`: `nuis_only = +0.1338`, `nuis+eeg = +0.0713` (`delta_r = -0.0625`).
- (`lag4s` shows the same pattern: LOSO `N1 delta_r = +0.0223`, `N3 delta_r = -0.0202`).

## E. Matched Within-Participant vs LOSO Comparison (Task C, `K_eval = 22`, chance `0.1678`, 2-window `80-s` purge)
- `Conv_bp_cov -> ROI-450` (`lag0`, `ridge / rrr4`):
  - `N0`: `within_22` (`N_train=20`) **`0.2060 / 0.1902`** (`+0.0383 / +0.0224`) vs `loso_matched_22` (`N_train=20`) `0.1612 / 0.1704` vs `loso_natural_22` (`N_train=88`) `0.1810 / 0.1805`.
  - `N3_all (y_only)`: `within_22` drops to **`0.1363 / 0.1457`** (`-0.0315 / -0.0221`), `loso_matched_22` `0.1630 / 0.1676`, `loso_natural_22` `0.1605 / 0.1664`.
- `CB_pretrained_enc -> SwiFT_pretrained` (`lag0`, `ridge / rrr4`):
  - `N0`: `within_22` `0.1862 / 0.1874` vs `loso_matched_22` `0.1662 / 0.1694` vs `loso_natural_22` `0.1773 / 0.1710`.
  - `N3_all (y_only)`: `within_22` `0.1527 / 0.1567`, `loso_matched_22` `0.1670 / 0.1666`, `loso_natural_22` `0.1713 / 0.1689`.

## F. Temporal-Readout Comparison (Task D, Existing Caches Only)
- `ROI-450` `(450, 930)` readouts (`Conv_bp_cov`, `loso_44` `N0 / N3_all` `ridge`):
  - `roi_global_mean`: `0.1090 / 0.0985`
  - `roi_4bins_pca32`: `0.1011 / 0.0961`
  - `roi_hrf_weighted`: `0.1052 / 0.0955`
  - `roi_hamming_control`: `0.1050 / 0.0932`
- `EEG` (`cbramod_centered_scaled`) readouts (`loso_44` `N0 / N3_all` `ridge`, `within_22` `N3_all` `ridge`):
  - `eeg_30s_bp -> roi_global_mean`: `0.1028 / 0.1104` (LOSO), `0.1603` (`within_22 N3`).
  - `eeg_3x10s_bp_pca16 -> roi_global_mean`: `0.1042 / 0.0942` (LOSO), `0.1825 (+0.0147)` (`within_22 N3`).
  - `eeg_10s_center -> roi_10s_lag4s`: `0.0987 / 0.0977` (LOSO), `0.1737 (+0.0060)` (`within_22 N3`).

## G. Low-Sample PCA Estimation Diagnostic (Task E)
- `Conv_bp_cov -> ROI-450` (`lag0`):
  - `N0`: `pca=8` `0.1115` (`loso_44 ridge`), `0.2282` (`within_22 ridge`, `+0.0605` over `0.1678` chance); `pca=16` `0.0889` (`loso_44`); `pca=32` `0.0963` (`loso_44`).
  - `N3_all (y_only)`: `pca=8/16/32` `ridge` stays `0.0924–0.1001` (`loso_44`) and `0.1500` (`within_22`); only `pca=32 cca4` reaches `0.1164` (`lag0`) / `0.1201` (`lag4s`).
- `CB_pretrained_enc -> SwiFT_pretrained` (`N0`): `pca=32 cca4` `0.1137 (+0.0143)`, all other `pca=8/16/32` cells `0.0860–0.1099`.

## H. Exact Available and Unavailable Cached Features
- **Available:** `mm4a_eeg_and_nuisance_cache_private.npz` (`cbramod_centered_scaled` `(44, 19, 30, 200)`, `cbramod_two_context_scaled` `(44, 2, 19, 30, 200)`, conventional `bp/cov` `95/190/285-D`, nuisance `7/12/3-D`), `sub-*/sub-*_roi450_private.npz` (`(450, 930)` continuous 2-s TR), `bold_mc.par` (`(930, 6)`), and pooled `(44, 200)` CBraMod / `(44, 288)` SwiFT vectors.
- **Unavailable (missing dependency):** Unpooled CBraMod `(44, 19, 30, 200)` and SwiFT `(44, 288, 2, 2, 2, 20)` encoder token arrays were not saved during GPU job `15378728` and cannot be reconstructed without fresh GPU inference.

## I. Evidence-Based Root-Cause Assessment
1. **Nuisance-dominated correspondence — SUPPORTED:** Unresidualized `N0` correspondence (`0.1090` LOSO, `0.2060` `within_22`, `N1+EEG delta_r = +0.0310`) is largely accounted for by `N2` (stimulus timing + continuous affect) and `N3` (`AllNuisance`), collapsing both LOSO and `within_22` retrieval to chance (`0.0978–0.1003` LOSO, `0.1363–0.1455` `within_22`) and yielding negative incremental `delta_r` (`-0.0115` to `-0.0625`).
2. **Participant-generalization limitation — NOT THE SOLE CAUSE:** Although `within_22` slightly beats `loso_matched_22` under `N0` (`0.2060` vs `0.1612`), removing `N3` eliminates that gain (`0.1363` vs `0.1630`), showing weak within-subject correspondence after confound removal as well.
3. **Temporal-readout limitation — NOT SUPPORTED ON EXISTING CACHES:** Ordered 4-bin PCA, HRF-weighted, Hamming control, 3×10-s EEG bins, and 10-s center readouts do not yield reproducible gains over global mean (native backbone tokens remain untested).
4. **Estimation limitation — NOT SUPPORTED:** Train-only PCA (`d = 8, 16, 32`) does not rescue `N3`-residualized retrieval.
5. **Fundamental / paradigm observability limitation — REMAINS PRIMARY CANDIDATE:** Passive continuous classical-music listening (`ds002725`) may have weak stimulus-independent spontaneous EEG–fMRI coupling relative to slow physiological/affective variance at 40-s window scale; **we do not claim absence of shared neural information from a failed retrieval task**.

## J. Updated Direction A/B/C Decisions
Updated in [RESEARCH_DIRECTION_CHECKLIST.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/planning/RESEARCH_DIRECTION_CHECKLIST.md): Direction A remains primary (`A1–A5` updated with MM-4B evidence; `A6–A12` `NOT STARTED`); Directions B and C remain `DEFERRED`. No new architecture or NeuroPlatonic training is justified yet.

## K. Recommended Next Scientific Experiment
Return for scientific review before any new acquisition or GPU work. Two principled paths exist:
1. **Task-evoked / higher-SNR paradigm check (recommended):** Qualify a simultaneous EEG–fMRI dataset with stronger, fast neural state modulation (or expand `ds002725` to more of the 18 untouched subjects *only* if focusing on `N1`-only stimulus-driven audiovisual/music alignment where `N1+EEG` showed `+0.0310` incremental `r`).
2. **Native token readout check (bounded GPU re-extraction):** If testing Direction B on `ds002725` without new downloads, extract and save unpooled `(44, 19, 30, 200)` CBraMod and `(44, 288, 2, 2, 2, 20)` SwiFT token arrays (`<= 0.05` A6000 GPUh), though weak `N3` conventional within-subject baselines caution against expecting large gains on passive music alone.

## L. Verification and Resource Accounting
- **Independent replay:** [mm4b_independent_verify.py](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/qa/mm4b_independent_verify.py) passed **`MM4B_INDEPENDENT_REPLAY_PASS: checks=3, max_abs_error=0.000e+00`**.
- **Unit tests:** `venv-nifti/bin/python -m unittest discover -s acmmm/tests` (includes 5 new MM-4B tests in [test_mm4b_diagnostics.py](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/tests/test_mm4b_diagnostics.py)) run after final edit; exact count recorded below.
- **Resources:** `0` B new transfer, `0` new checkpoints, `0.0` GPU-hours, `+302,576` apparent bytes (`295 KB` JSON; `ds002725-mm4a` total `6,335,601,071` B / `7.4 GiB`), `~62 s` local CPU (`~0.017` CPU-hours vs `8.0` cap).

## M. Local Commit and GitHub Synchronization Status
Committed locally on `codex/acmmm-mm11`; push remains blocked unless GitHub HTTPS/SSH credentials are configured.
