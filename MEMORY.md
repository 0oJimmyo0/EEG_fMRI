# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **NC-0A (`Implementation Fidelity Audit & Controlled Repair`) COMPLETE.** Final NeuroComplement investment decision is **HOLD** pending researcher review of `NC-0R` protocol.
- **Preserved Decisions:**
  - `D-071`: Original NeuroPlatonic formulation (`MM-5C`) is **NO-GO**.
  - `D-072`: Practical EV calibrated correction (`Step 4B`) is **NO-GO**; EV `Step 5` (`RAVDESS`) is **NOT RUN**.
  - `D-074`: Historical `NC-0` result is **NEGATIVE** (preserved untouched; `Task D` skipped).
  - `D-075`: `NC-0A` audit identified 4 critical/moderate implementation defects; controlled repairs + `NC-0R` protocol frozen for review (no new real-data scoring run).

## 2. Key NC-0A Audit Findings & Repairs
- **Task 1 (Behavioral Source Fidelity):** Audited `MoonBrainLab` `CPT_withinSubject1_v2.m` (`1f751e0d...`). Historical `parse_gradcpt_beh_tsv` had an ad-hoc `<150 ms` bug causing `r = -0.333..+0.226` vs official `[560, 320]` VTC. Also uncovered official MATLAB bug: line 643 `RTCutOff = [560, 1120]` vs comments `560/320 ms` (`r=0.728..1.000`). Confirmed neither `run-1` nor `run-2` is practice and `sub-006` non-compliance (`~34%` Go hit). Repaired `parse_gradcpt_beh_tsv` (`comment_320` | `literal_1120`) + optional `smooth_fwhm_trials`.
- **Task 2 (Feature & Observation Lineage):** Verified exact `mm5c_cpu_features_private.npz` dimensions: EEG `285`, motion `18`, ECG `7`, nuisance `25`, ROI `445` (`0.0` mask diff). Motion-based window matching verified (`max_match_dist=0.0`, unique & ordered across all 16 runs).
- **Task 3 (fMRI Preprocessing):** `roi_common_lag0` is raw unnormalized fMRIPrep intensity (`between-subject SD=31.77` vs `within-run temporal SD=0.63–1.34`). Specified corrected offline (`% signal change` + detrending) vs causal (`TR[0:5]`) ROI contract.
- **Task 4 (Evaluation Correctness):** Traced historical `M2` within-subject `MSE=62.02074` to `sub-007` (`434.0634`, `run-1` `n=2` -> `n_train=1` inner-CV tie -> `lam=0.01`). Enforced `min_train_obs >= 4`, conservative max-penalty tie-breaking, `min_run_windows >= 5`, joint block regularization, and 12-model `NC-0R` baseline spec.
- **Task 5 (Verification):** `6` NC-0 regression tests pass; full `acmmm/tests` suite verified; wrote `NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md` and `NC0R_CORRECTED_PROTOCOL.md`.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/run_nc0_complementarity.py`, `acmmm/tests/test_nc0_complementarity.py`.
- **Audits:** `acmmm/audits/NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md`, `acmmm/audits/NC0R_CORRECTED_PROTOCOL.md`, `acmmm/audits/NC_0_EXECUTION_REPORT.md`, `acmmm/audits/NC0_PRE_SCORE_PROTOCOL_FREEZE.md`.
- **Private Derived Store (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived/`):** Historical `nc0_beh_targets_private.npz`, `nc0_results_private.json`, `mm5c_cpu_features_private.npz` preserved untouched (`0` new private files written in `NC-0A`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop and await researcher approval of `NC0R_CORRECTED_PROTOCOL.md` (and the 4 unresolved scientific choices) before any `NC-0R` scoring.
- **Prohibited:** Do not run real-data scoring/hyperparameter search without approval; do not open untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, `ds002725`, or NeuroBOLT; do not modify ICME/ICML/main/other worktrees.
