# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **RA-0 (`Retrospective Implementation Fidelity Audit`) COMPLETE.** Awaiting researcher approval on recommendation.
- **Preserved Decisions:** `D-071` (`MM-5C` `NO-GO`), `D-072` (`EV Step 4B` `NO-GO`, `Step 5` `NOT RUN`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-075` (`NC-0A` repairs), `D-077` (`RA-0` retrospective audit).

## 2. Key RA-0 Findings & Recommendations
- **Confirmed Critical/High Defects in Historical `MM-3A`/`MM-4A`/`MM-5C`:**
  1. **D1 (`CRITICAL`):** `mm2f_roi.py`, `mm3a_readouts.py`, `prepare_mm5bo_cpu.py`, `prepare_mm5c_cpu.py`, `run_mm5c_eval.py` averaged **raw unnormalized fMRIPrep/FSL BOLD intensities** (`between-subject SD=31.77` vs `within-run SD=0.63–1.34`). Synthetic LOSO ROI test: `raw_unnorm R² = -0.0204` vs `demeaned_clean R² = +0.5509`. Directly invalidates `MM-5C` `C2` continuous ROI prediction (`delta_r = -0.0512`) and `ROI_common` LOSO retrieval.
  2. **D2 (`HIGH`):** `mm3a_alignment.py` (`_truncate_rank`) truncated SVD of `B_ridge` instead of projecting $\hat{Y} = X B_{\text{ridge}}$ onto top-4 right singular vectors (`B_ridge @ V_4 @ V_4^T`). Synthetic rank-4 test: `hist_MRR = 0.3580` vs `true_RRR_MRR = 0.4782` (`+0.1202` loss).
  3. **D4–D7 (`DESIGN LIMITATIONS / INSUFFICIENT VERIFICATION`):** `mm5a_token_contract.py` applied HRF weighting to fMRI SwiFT tokens instead of EEG; fixed `alpha=1.0` across `d=25..3,200`; `PCA-16` only on `bins16`; `mm5c_independent_verify.py` (`16` checks) omitted `c2_roi_pred`, `bins16`, `hrf`, `rrr4`.
- **Clean Directions (`PASS`):** `EV-1S..Step 4B` and `NC-0R` have no coding defects.
- **Recommendations:**
  - **KEEP NO-GO:** `MM-3A` (`NATVIEW`), `MM-4A/B/C` (`ds002725`), `EV-1S..Step 4B`, `NC-0/0R`.
  - **REOPEN FOR CONTROLLED VERIFICATION:** **`MM-5C` (`ds006040` `N=8`)** — bounded CPU-only re-evaluation on existing `N=8` caches using `%SC`+DCT+motion ROI (`nc0r_roi_psc_detrended_v1_private.npz`), true RRR (`B_ridge @ V_r @ V_r^T`), and EEG-side HRF delay (`0` new downloads, `0` GPUh).

## 3. Artifact & Storage Locations
- **RA-0 Audit:** `acmmm/audits/RA_0_RETROSPECTIVE_FIDELITY_AUDIT.md`.
- **All `NC-0R` / `NC-0A` / `MM-5C` / `EV` artifacts** remain intact and untouched (`133` tests pass).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop and await researcher decision on whether to authorize the bounded CPU-only `MM-5C` controlled re-evaluation (`MM-5C-R`).
- **Prohibited:** Do not run real-data scoring, open untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, `ds002725`, or NeuroBOLT, or modify ICME/ICML/main/other worktrees.
