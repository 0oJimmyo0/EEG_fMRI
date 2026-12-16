# MM-5C Pre-Score Protocol Freeze (`ds006040` v1.0.2, `N=8` Development Cohort)

**Date:** 2026-12-15 (America/Chicago)  
**Branch / Worktree:** `codex/acmmm-mm11` (`.work/acmmm-mm11`)  
**Status:** **FROZEN BEFORE NEW SCIENTIFIC SCORING**

---

## 1. Cohort & Run Identities
- **Development participants (`8` total, `20` untouched):** `sub-001`, `sub-002` (existing MM-5B-O), plus `sub-004`, `sub-005`, `sub-006`, `sub-007`, `sub-008`, `sub-009` (MM-5C expansion). `sub-010`..`sub-029` (`20` participants) remain untouched.
- **Runs per participant (`4` runs, `32` total):** `GRAD_run-1`, `GRAD_run-2`, `IMGRAD_run-1`, `IMGRAD_run-2` (paired with EEG `GRADON` / `IMGRADON` `desc-anc0qrsrm_eeg`).
- **Counterbalanced session order (`AcquisitionTime`):** `sub-001, sub-005, sub-007, sub-009` run `GRAD_1, GRAD_2, IMGRAD_1, IMGRAD_2`; `sub-002, sub-004, sub-006, sub-008` run `GRAD_1, IMGRAD_1, IMGRAD_2, GRAD_2`.

## 2. Physical-Time Support & ROI Contract
- **Candidate windows:** `starts = (5, 25, 45, 65, 85, 105, 125, 145, 165)` TRs (`20` TRs = `40 s` BOLD / SwiFT; `30 s` centered CBraMod `[+5.965 s, +35.965 s]`; `42 s` conventional EEG `[-1.035 s, +40.965 s]`). `9` disjoint windows/run -> `K = 36`/subject (`18 GRAD + 18 IMGRAD`; `288` total windows).
- **ROI common-support contract:** Computed across all `8` subjects × `32` runs (`all_cov_fracs > 0.0`) without zero-filling. Excluded parcels are logged before scoring.

## 3. Representation Families & Readouts
- **EEG:** `EEG_log_bp` (`95-D`), `EEG_bp_cov` (`285-D`), `CB_pre_enc`, `CB_pre_proj`, `CB_rand_enc` (`[36,19,30,200]`).
- **fMRI:** `ROI_common`, `SwiFT_pre`, `SwiFT_rand` (`[36,288,2,2,2,20]`).
- **Readouts (`mm5a_token_contract.py`):** `R0=global_avg`, `R1=ordered_bins` (`train-only PCA d=16`), `R2=hrf_or_task_weighted`, `R3=hamming_control`.
- **Nuisance & Shortcut References:** `Motion_18D`, `ECG_7D`, `N1_tech_25D`, `RunOrder_1D` (`AcquisitionTime` rank `0..3`), `WithinRunPos_1D` (`0..8`).

## 4. Protocols, Metrics & Thresholds
- **P1 (Complete-run-disjoint within-participant):** `run-1` (`{GRAD_1, IMGRAD_1}`) vs `run-2` (`{GRAD_2, IMGRAD_2}`), Ridge binary classifier (`alpha=100.0`, train-only standardizer & PCA), reporting participant-macro and per-subject balanced accuracy (`bAcc`, chance `0.5000`; provisional target `0.65`, requiring superiority over `N1_tech_25D`, `RunOrder_1D`, `WithinRunPos_1D`).
- **P2 (Participant-held-out LOSO):** 8-fold LOSO (`7` train subjects = `252` windows, `1` eval subject = `36` windows). Reports `loso_bacc`, `pooled_36` (`K=36`, single-positive chance MRR `0.1160`), and `loso_task_map` / `loso_task_p5` (compared against uniform random-ranking `mAP/P@5`, NOT `chance_mrr`).
- **P3 (Within-condition correspondence):** `GRAD_only_18` & `IMGRAD_only_18` (`K=18`, chance MRR `0.1942`) under `N0` and `N1_y_only` (`alpha=1.0`, `y_only` per `ALIGNMENT_EVALUATION_VALIDITY.md`).
- **C2 Continuous ROI prediction:** `N1_only` vs `EEG_bp_cov_only` vs `N1+EEG_bp_cov` (`alpha=100.0`) reporting held-out `mean_roi_r` and `mean_roi_mse`.
- **C4 Paired-calibration-budget diagnostic:** Nested budgets `B in {1, 2, 4, 7}` training subjects across 2 deterministic cyclic orders per held-out fold, using identical held-out galleries (`K=36` / `K=18`) and fixed hyperparameters.
- **Full-pipeline null check:** Pure independent Gaussian noise + real `N1_tech_25D` (`y_only`) must remain near chance (`~0.1160` at `K=36`).
